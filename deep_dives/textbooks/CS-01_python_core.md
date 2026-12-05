# CS-01: Python Core Architecture

> **Domain:** Programming & Computer Science Foundations  
> **Phase:** Phase 1: CS Foundations  
> **Topic ID:** CS-01  
> **Target Audience:** Graduate Students, Quantitative Engineers, Senior Software Engineers, Systems Architects  
> **Estimated Reading Time:** 45 minutes  
> **Companion Notebook:** `../notebooks/CS-01_python_core.ipynb`  

---

## Executive Summary & High-Level Architecture

Python's execution model and language runtime operate on principles that diverge fundamentally from compiled, statically typed languages. At the core of the standard CPython implementation is an elegant, unified design: **everything in Python is an object**, and every variable is an unbound pointer tag referencing a heap-allocated structure. 

To an engineer moving from C++ or Rust, Python’s memory architecture initially appears deceptively simple. However, under the hood, CPython orchestrates a multi-layered execution engine consisting of a tokenizer, an Abstract Syntax Tree (AST) generator, a bytecode compiler, and a register-less, stack-based evaluation loop (`_PyEval_EvalFrameDefault` in `ceval.c`).

```mermaid
flowchart TD
    subgraph CompilationPhase ["Compilation Pipeline (Source to Bytecode)"]
        A[Source Code: .py] -->|Tokenizer / Lexer| B[Token Stream]
        B -->|Parser| C[Concrete Parse Tree]
        C -->|AST Generator| D[Abstract Syntax Tree AST]
        D -->|Symbol Table & Optimizer| E[Control Flow Graph CFG]
        E -->|Bytecode Compiler| F[PyCodeObject / .pyc]
    end

    subgraph EvaluationPhase ["Runtime Execution Engine (CEval Loop)"]
        F --> G[PyFrameObject Stack Frame]
        G --> H["Evaluation Loop: _PyEval_EvalFrameDefault()"]
        H <-->|Opcode Dispatch| I[Value Stack / Local Fast Array]
        H <-->|Object Allocation| J[PyMalloc Small Object Allocator]
        H <-->|Heap Management| K[Reference Counting & Generational GC]
    end

    subgraph ObjectModel ["CPython Heap Memory Topology"]
        J --> L[Arenas: 256 KB]
        L --> M[Pools: 4 KB]
        M --> N[Blocks: 8 to 512 Bytes]
        N --> O["PyObject (Header: ob_refcnt + ob_type)"]
    end
```

### The ELI5 Mental Model

Imagine a vast post office where every letter and package is stored in specialized numbered locker compartments on the warehouse floor. Instead of holding items directly in your hands or pockets, your pockets contain only paper slips with locker numbers written on them. When you write `x = [1, 2, 3]`, you do not create a list in your pocket; you tell the warehouse manager to build a list container in locker `#4021`, and you write `#4021` on a paper label named `x`. 

If you subsequently assign `y = x`, you do not copy the list; you simply write `#4021` onto a second label named `y`. Both labels now point to the exact same locker. Furthermore, every item in the locker is itself another slip pointing to a different locker. This pointer-indirection model gives Python its extraordinary dynamic flexibility, while simultaneously introducing distinct memory footprints and cache-miss characteristics that every high-performance engineer must master.

---

## Motivation & First-Principles Intuition

High-level dynamic languages face a fundamental trade-off: **developer velocity versus execution efficiency**. Early languages forced programmers to manually track raw byte addresses, manage stack-versus-heap allocations, and handle hardware pointer arithmetic. This manual control maximized bare-metal throughput but introduced rampant segmentation faults, buffer overflows, and memory leaks.

Python's architectural thesis is that human engineering time is substantially more expensive than raw CPU cycles. By wrapping every primitive value inside a uniform `PyObject` structure and providing automated garbage collection via reference counting, Python eliminates entire categories of memory corruption bugs.

| Architectural Dimension | Low-Level Systems (C / C++) | Naive Interpreted Languages | CPython Core Architecture |
|:---|:---|:---|:---|
| **Variable Semantics** | Named memory address with fixed byte width | Abstract variable map evaluated via string lookups | Pointer to heap-allocated `PyObject` with fast array slotting (`FAST_LOCALS`) |
| **Type Binding** | Static (Compile-time type checking and zero runtime overhead) | Dynamic (Ad-hoc runtime interpretation) | Strongly Typed Dynamic (Strict types enforced at runtime via method tables) |
| **Memory Reclamation** | Manual (`malloc` / `free`, RAII constructors) | Mark-and-sweep stop-the-world pauses | Deterministic reference counting augmented with cyclic generational GC |
| **Array Resizing** | Fixed buffers or manual buffer geometric reallocations | Linked lists with high traversal latency | Amortized geometric array over-allocation (`$S + (S \gg 3) + 6$`) |
| **Lookup Engine** | Hardcoded struct byte offsets | Linear associative arrays | High-density open-addressed hash tables with perturb-based probing |

To write production-grade, latency-critical machine learning systems and algorithmic trading services, one cannot treat Python as a black box. Understanding its memory allocation mechanics, hash collision resolution, dynamic array growth invariants, and sorting guarantees is the prerequisite for designing systems that avoid latency spikes and out-of-memory crashes.

---

## First-Principles Mathematical Formulation

### 1. The CPython Object Memory Overhead Model

Every Python object, from an integer to a deep neural network layer, is wrapped in a C structure containing at least an initial header defined by `PyObject_HEAD`:

$$
\text{sizeof}(\text{PyObject}) = \text{sizeof}(\text{ssize\_t}) + \text{sizeof}(\text{PyTypeObject*}) = 8 + 8 = 16 \text{ bytes (on 64-bit platforms)}
$$

For variable-length containers (such as `str`, `list`, `tuple`, `dict`), the header expands to `PyVarObject`, adding an 8-byte length field:

$$
\text{sizeof}(\text{PyVarObject}) = \text{sizeof}(\text{PyObject}) + \text{sizeof}(\text{ssize\_t}) = 16 + 8 = 24 \text{ bytes}
$$

When an object is tracked by the cyclic Garbage Collector (GC), an additional `PyGC_Head` struct (16 bytes) is prepended before the object header in memory:

$$
\text{Total Memory}(O_{\text{GC}}) = \text{sizeof}(\text{PyGC\_Head}) + \text{sizeof}(\text{PyVarObject}) + \text{Payload} + \text{Alignment Padding}
$$

For example, a single 64-bit integer in Python is not 8 bytes; it requires 28 bytes (16 bytes `PyObject_HEAD` + 8 bytes digit pointer/size + 4 bytes unsigned int payload). A list of $N$ integers does not store integers contiguously; it stores an array of $N$ 8-byte pointers pointing to $N$ independent 28-byte integer objects, consuming:

$$
\text{Memory}(\text{list of } N \text{ distinct ints}) \approx 56 + 8N + 28N = 56 + 36N \text{ bytes}
$$

This represents a **$4.5\times$ memory expansion** over a packed 8-byte C array, illustrating the physical cost of object boxing.

---

### 2. Open-Addressing Hash Probing Mechanics

Python dictionaries and sets achieve average $O(1)$ search, insertion, and deletion through open-addressed hash tables. When two distinct keys $k_1, k_2$ produce identical initial hash indices $i_0 = \text{hash}(k) \pmod{2^p}$, linear probing $i_{k+1} = (i_k + 1) \pmod{2^p}$ would suffer from catastrophic primary clustering.

CPython employs a non-linear, deterministic pseudo-random probing sequence driven by a 64-bit perturbation value:

$$
i_{k+1} = \left( 5 i_k + 1 + \text{perturb}_k \right) \pmod{2^p}
$$

where the perturbation state updates at each step by bit-shifting:

$$
\text{perturb}_{k+1} = \text{perturb}_k \gg 5
$$

Because $\gcd(5, 2^p) = 1$, the transformation $x \mapsto (5x + 1) \pmod{2^p}$ forms a full-period linear congruential generator ensuring that every slot in the table is visited before any slot is repeated. The perturbation term $\text{perturb}_k$ ensures that higher-order bits of the original 64-bit hash code progressively alter the search trajectory, dismantling collision clusters.

---

### 3. Dynamic Array Geometric Growth & Amortized Complexity

Python lists are dynamic pointer arrays (`PyListObject`). To achieve $O(1)$ amortized append operations, CPython pre-allocates spare capacity whenever the array outgrows its allocated buffer. The reallocation formula in `listobject.c` is:

$$
S_{\text{new}} = S + (S \gg 3) + (3 \text{ if } S < 9 \text{ else } 6)
$$

where $S$ is the current element count and $\gg 3$ represents integer division by 8.

The growth factor $\gamma = \lim_{S \to \infty} \frac{S_{\text{new}}}{S} = 1 + \frac{1}{8} = 1.125$.

To prove that `append` has amortized $O(1)$ complexity, we define a potential function $\Phi$:

$$
\Phi(S) = 2 \cdot S - C
$$

where $S$ is the number of elements and $C$ is the allocated capacity.
- Immediately after reallocation, $C \approx 1.125 S$, so $\Phi(S) \approx 2S - 1.125S = 0.875S \ge 0$.
- Before reallocation, $S = C$, so $\Phi(S) = S$.
- For an append without reallocation, actual cost $c_i = 1$. The change in potential is:

$$
\Delta \Phi = \Phi(S + 1) - \Phi(S) = [2(S + 1) - C] - [2S - C] = 2
$$

Thus, the amortized cost is:

$$
\hat{c}_i = c_i + \Delta \Phi = 1 + 2 = 3 = O(1)
$$

- For an append triggering reallocation of size $S$, actual cost is $c_i = S + 1$ (copying $S$ pointers plus 1 insert). The new capacity is $C_{\text{new}} \approx \frac{9}{8}S$:

$$
\Delta \Phi = \Phi(S + 1) - \Phi(S) = \left[2(S + 1) - \frac{9}{8}S\right] - [2S - S] = 2 + \frac{7}{8}S - S = 2 - \frac{1}{8}S
$$

$$
\hat{c}_i = (S + 1) + \left(2 - \frac{1}{8}S\right) = 3 + \frac{7}{8}S \approx O(1) \text{ amortized over the preceding } \frac{1}{8}S \text{ appends.}
$$

---

### 4. Timsort Stability & Run-Merge Invariants

Python's default sorting algorithm, **Timsort** (devised by Tim Peters), is an adaptive, stable natural merge sort with worst-case complexity $O(N \log N)$ and best-case complexity $O(N)$ on partially sorted data.

Timsort decomposes an array into contiguous strictly ascending ($x_0 \le x_1 \le x_2$) or strictly descending ($x_0 > x_1 > x_2$) subsequences called **runs**. Descending runs are reversed in place in $O(M)$ time. If a run has length $|R| < \text{minrun}$, binary insertion sort extends it to $\text{minrun} \in [32, 64]$.

Runs are pushed onto a stack. To maintain balanced merge trees without unbounded stack depth, Timsort enforces two structural invariants across the top three runs on the stack (labeled $A, B, C$ from top to bottom):

$$
\begin{aligned}
1. \quad & |C| > |B| + |A| \\
2. \quad & |B| > |A|
\end{aligned}
$$

If either condition is violated, run $B$ is merged with the smaller of $A$ or $C$. This guarantees that run lengths grow exponentially (analogous to the Fibonacci sequence), bounding the maximum stack depth to:

$$
\text{Depth}_{\max} \le \log_{\phi}\left(\frac{N}{\text{minrun}}\right) \approx O(\log N)
$$

where $\phi = \frac{1 + \sqrt{5}}{2} \approx 1.618$.

---

## Algorithmic Mechanics & Step-by-Step Computational Workflow

Understanding Python at a staff level requires tracing the exact dataflow of runtime mechanisms. Let us examine the lifecycle of dynamic hash table lookups and sequence unpacking.

```mermaid
flowchart LR
    subgraph HashLookupWorkflow ["Dictionary Key Resolution Workflow (lookdict)"]
        K[Key Object k] --> H["Compute hash(k)"]
        H --> M["Initial Slot: i0 = hash(k) & mask"]
        M --> D{"slot[i0] == Empty?"}
        D -- Yes --> NF[Key Not Found / Return -1]
        D -- No --> EQ{"slot[i0].hash == hash(k)<br>AND (slot.key == k OR eq(slot.key, k))"}
        EQ -- Match --> RET[Return Stored Value Pointer]
        EQ -- Mismatch / Collision --> P["perturb >>= 5<br>i = (5*i + 1 + perturb) & mask"]
        P --> D
    end
```

### Reference Implementation: Hash Table Probe Sequence Trace

Below is a pure, self-contained algorithmic simulation illustrating CPython’s exact open-addressing perturbation trajectory:

```python
def cpython_probe_sequence(key_hash: int, table_size: int):
    """
    Simulates the exact slot probe sequence executed by CPython dicts.
    table_size must be a power of 2.
    """
    assert (table_size & (table_size - 1)) == 0, "Table size must be a power of 2"
    mask = table_size - 1
    i = key_hash & mask
    perturb = key_hash & 0xFFFFFFFFFFFFFFFF  # Unsigned 64-bit
    
    trajectory = [i]
    while len(trajectory) < table_size:
        i = (5 * i + 1 + perturb) & mask
        perturb >>= 5
        trajectory.append(i)
        if len(set(trajectory)) == table_size:
            break
            
    return trajectory

# Example: Inspecting collision resolution for hash 0x7F2A in an 8-slot table
probe_path = cpython_probe_sequence(0x7F2A, 8)
# probe_path visits every slot: [2, 7, 6, 1, 4, 3, 0, 5]
```

### Tensor and Memory Shape Transformations

When handling multidimensional data structures in pure Python versus contiguous memory engines, pointer indirection alters cache locality fundamentally:

```
Pure Python 2D List [[1, 2], [3, 4]]:
List Object (24B) -> [Ptr Row 0, Ptr Row 1]
                      |           |
                      v           v
               List (24B)      List (24B)
               |-> [Ptr, Ptr]  |-> [Ptr, Ptr]
                    |     |         |     |
                    v     v         v     v
                  Int(28B)Int(28B) Int(28B)Int(28B)

Non-contiguous memory: 7 separate heap allocations, 7 cache lines.
Cache Miss Probability per access: ~85-95%.
```

---

## Real-World Architecture & Engineering Implementation

### 1. CPython Small Object Allocator (PyMalloc)

Because standard operating system memory allocators (`glibc malloc`) incur substantial bookkeeping overhead for micro-allocations (allocating 16 bytes might require 16 bytes of malloc metadata), CPython implements a hierarchical sub-allocator: **PyMalloc**.

- **Arenas (256 KB):** Continuous blocks requested directly from the OS kernel via `mmap` or `malloc`. Arenas track pools and are the only units ever freed back to the OS.
- **Pools (4 KB):** Each arena is carved into 64 pools of 4 KB (matching the CPU virtual memory page size). A pool contains blocks of a single uniform size class.
- **Blocks (8 to 512 Bytes):** Carved in increments of 8 bytes (size class 0 = 8 bytes, size class 1 = 16 bytes, ..., size class 63 = 512 bytes). Requests greater than 512 bytes bypass PyMalloc and fall back to the system `malloc`.

```
Arena Memory Map (256 KB):
+--------------------+--------------------+ ... +--------------------+
| Pool 0 (Size: 16B) | Pool 1 (Size: 32B) |     | Pool 63(Size: 512B)|
+--------------------+--------------------+ ... +--------------------+
       |
       v (Pool Layout - 4 KB Page)
+---------------+---------------+---------------+ ... +---------------+
| Block 0 (16B) | Block 1 (16B) | Block 2 (16B) |     | Block N (16B) |
+---------------+---------------+---------------+ ... +---------------+
```

### 2. The Global Interpreter Lock (GIL) & Bytecode Evaluation Loop

The Global Interpreter Lock is a mutual exclusion lock that prevents multiple native threads from executing CPython bytecode simultaneously. The GIL is necessary because CPython’s reference counting engine is **not thread-safe**. Making every reference count increment/decrement atomic (using atomic CPU instructions like `LOCK XADD` on x86) would introduce a 30% to 50% performance penalty on single-threaded execution due to CPU cache-line bouncing.

In Python 3.12+, sub-interpreters with per-interpreter GILs have emerged, and Python 3.13 introduces experimental free-threaded builds (PEP 703: No-GIL) using mimalloc and deferred reference counting.

```c
/* Simplified conceptual view of CPython's ceval.c dispatch loop */
for (;;) {
    if (_Py_atomic_load_relaxed(&eval_breaker)) {
        if (drop_and_take_gil_if_requested()) {
            /* Yield execution to competing OS threads */
        }
    }
    opcode = *next_instr++;
    switch (opcode) {
        case TARGET(LOAD_FAST): {
            PyObject *value = GETLOCAL(oparg);
            Py_INCREF(value);
            PUSH(value);
            DISPATCH();
        }
        case TARGET(BINARY_OP_ADD_INT): {
            PyObject *right = POP();
            PyObject *left = TOP();
            PyObject *sum = PyLong_FromLong(PyLong_AsLong(left) + PyLong_AsLong(right));
            SET_TOP(sum);
            Py_DECREF(left);
            Py_DECREF(right);
            DISPATCH();
        }
    }
}
```

---

## Comparative Decision Matrix & Trade-Off Analysis

Selecting the proper collection or structural idiom dictates the throughput and latency envelope of high-scale Python applications.

| Container / Idiom | Random Access | Prepend ($O$) | Append ($O$) | Memory Overhead per Item | Cache Locality | Primary Use Case | Antipattern Context |
|:---|:---|:---|:---|:---|:---|:---|:---|
| **Python `list`** | $O(1)$ | $O(N)$ | $O(1)$ amortized | 8 bytes (pointer) + boxed object | Poor (Pointer chasing) | General-purpose dynamic arrays, stacks | FIFO queues with frequent `pop(0)` |
| **`collections.deque`** | $O(N)$ ($O(1)$ at ends) | $O(1)$ | $O(1)$ | Low (~64 items per 512B block) | Moderate (Block-contiguous) | Sliding windows, FIFO queues, ring buffers | High-frequency middle slicing / indexing |
| **`array.array`** | $O(1)$ | $O(N)$ | $O(1)$ amortized | Packed primitives (1, 2, 4, or 8 bytes) | High (Packed contiguous C-buffer) | Monolithic primitive I/O, low-RAM numerical buffers | Heterogeneous object storage |
| **`set`** | N/A ($O(1)$ lookup) | N/A | $O(1)$ avg | 8 bytes table slot + hash table sparseness | Poor (Sparse table) | Membership testing, deduplication, set algebra | Ordered sequences, indexed slicing |
| **Generator Expression** | $O(N)$ single pass | N/A | N/A | $O(1)$ constant frame (~128 bytes total) | N/A (Pipelined stream) | Multi-gigabyte file ETL, infinite streams | Multi-pass re-traversal, random access |

### Prescriptive Architecture Rules
1. **Never use `list.pop(0)` in a pipeline:** Popping from index 0 triggers an $O(N)$ memory move (`memmove` in C) shifting all remaining pointers left by 8 bytes. Replace immediately with `collections.deque.popleft()`.
2. **Favor Generator Pipelines over Eager Comprehensions for Large Data:** A list comprehension `[transform(x) for x in range(10_000_000)]` allocates hundreds of megabytes eagerly. A generator `(transform(x) for x in range(10_000_000))` consumes fixed memory regardless of sequence length.
3. **Use `__slots__` for High-Volume Instantiation:** Bypassing `__dict__` saves 100+ bytes per instance, critical when storing $10^6$ objects in memory.

---

## Failure Modes, Edge Cases & Antipatterns

Production systems written in Python frequently suffer from subtle, silent bugs originating in the object model and dynamic scope resolution.

```python
# ANTIPATTERN 1: Default Mutable Argument
def append_tick(tick: dict, buffer: list = []):
    buffer.append(tick)
    return buffer

# The list [] is allocated ONCE at function definition time (bytecode compile),
# NOT at execution time! All callers without an explicit argument share ONE buffer.

# REMEDIATION:
def append_tick_clean(tick: dict, buffer: list | None = None):
    if buffer is None:
        buffer = []
    buffer.append(tick)
    return buffer
```

```python
# ANTIPATTERN 2: Late-Binding Closures in Loop Generation
handlers = []
for i in range(4):
    handlers.append(lambda: i * 2)

# When executed: [h() for h in handlers] yields [6, 6, 6, 6]!
# Variable 'i' is looked up in the enclosing scope at CALL time, when i=3.

# REMEDIATION (Default Argument Binding):
handlers_clean = [lambda i=i: i * 2 for i in range(4)]
# Yields [0, 2, 4, 6] correctly.
```

### Diagnostic and Remediation Matrix

| Failure Mode | Root Cause | Observable Symptom | Detection Method | Mitigation Strategy |
|:---|:---|:---|:---|:---|
| **Default Mutable Leak** | Function default arguments evaluate once at module load time into `__defaults__` tuple. | Data from previous requests appears in new user sessions. | Static linting with `ruff` / `flake8-bugbear` (rule `B006`). | Use `None` as sentinel default and initialize inside function body. |
| **Late-Binding Closure** | Closures bind variables by name in the scope frame, not by value at creation. | All generated lambdas or callbacks execute using the loop's terminal value. | Unit tests asserting output variance across callback arrays. | Bind loop variables into default parameter values: `lambda x=x: ...`. |
| **In-Place Mutation During Iteration** | Modifying a `dict` or `list` while actively iterating over its internal cursor. | `RuntimeError: dictionary changed size during iteration` or skipped elements in list. | Exception logs, data corruption where every second item is dropped. | Iterate over a shallow copy (`for k in list(d.keys()):`) or use dict comprehension. |
| **Unintended Shallow Copying** | `copy.copy()`, slicing `[:]`, or `.copy()` clones the outer container but shares inner object pointers. | Modifying a nested child element in a copied record corrupts the original record. | Assertion failures during parallel pipeline transformations. | Use `copy.deepcopy()` for nested structures or freeze inner objects via immutability. |
| **Memory Growth via Circular Reference** | Objects reference each other (`A.child = B; B.parent = A`), defeating immediate reference counting. | Memory RSS monotonically increases until OOM; GC Gen 2 collections cause latency spikes. | Run `gc.set_debug(gc.DEBUG_UNCOLLECTABLE)` and inspect `gc.garbage`. | Break cycles with `weakref.ref` or explicitly break links in teardown methods. |

---

## Senior-Level System Design & Staff Interview Questions

### Scenario 1: High-Throughput Streaming Event Aggregator with Zero-Copy Buffers

**Question:** You are tasked with designing an in-memory event aggregator that receives 100,000 financial tick dictionaries per second over a socket in pure Python. The system must maintain a rolling 5-minute volume-weighted average price (VWAP) per stock ticker while keeping memory bounded under 256 MB. How do you design the container topology, avoid GIL bottlenecks, and eliminate GC pause spikes?

#### Solution & Architecture
1. **Container Topology:** Banish individual Python `dict` and `float` allocations per tick. 100,000 ticks/sec with boxed floats would produce $100,000 \times 36 \approx 3.6 \text{ MB/sec}$ of garbage, overwhelming GC Generation 0.
2. **Ring Buffer Allocation:** For each ticker, pre-allocate two fixed-size circular buffers using `array.array('d')` (doubles) or `collections.deque(maxlen=300000)` holding raw timestamps and prices/volumes.
3. **Rolling Calculation:** Maintain running cumulative sums:
   $$
   \text{CumVol} = \sum v_i, \quad \text{CumPV} = \sum (p_i \cdot v_i)
   $$
   When an old tick falls outside the 300-second window, subtract its values from the running accumulators in $O(1)$ time and append the new tick:
   $$
   \text{VWAP}_t = \frac{\text{CumPV}_t}{\text{CumVol}_t}
   $$
4. **Disabling Cyclic GC for Raw Buffers:** Since the ring buffers contain only primitives and no object references, cycle detection is physically impossible. Calling `gc.disable()` or isolating ingestion threads prevents GC scans across millions of buffer slots.

```python
import collections
from typing import NamedTuple

class Tick(NamedTuple):
    timestamp: float
    price: float
    volume: float

class RollingVWAP:
    __slots__ = ('window_sec', 'queue', 'cum_pv', 'cum_vol')
    
    def __init__(self, window_sec: float = 300.0):
        self.window_sec = window_sec
        self.queue = collections.deque()
        self.cum_pv = 0.0
        self.cum_vol = 0.0
        
    def add_tick(self, ts: float, price: float, volume: float) -> float:
        # Evict expired ticks
        cutoff = ts - self.window_sec
        q = self.queue
        while q and q[0].timestamp < cutoff:
            old = q.popleft()
            self.cum_pv -= old.price * old.volume
            self.cum_vol -= old.volume
            
        # Append new tick
        q.append(Tick(ts, price, volume))
        self.cum_pv += price * volume
        self.cum_vol += volume
        
        return self.cum_pv / self.cum_vol if self.cum_vol > 0 else 0.0
```

---

### Scenario 2: Thread-Safe LRU Cache with TTL Eviction

**Question:** Implement an industrial-grade Least Recently Used (LRU) Cache in Python that supports $O(1)$ reads, $O(1)$ writes, time-to-live (TTL) expiration, and thread safety without relying on external libraries.

#### Solution & Architecture
We combine a hash map (`dict`) for $O(1)$ key-to-node indexing with a doubly linked list for $O(1)$ priority repositioning, protected by a fine-grained reentrant lock (`threading.RLock`).

```mermaid
flowchart LR
    Head[Head Sentinel] <--> NodeA["Node: Key 1 | TTL"]
    NodeA <--> NodeB["Node: Key 2 | TTL"]
    NodeB <--> Tail[Tail Sentinel]
    
    Map[Dict Hash Map] -.->|Key 1| NodeA
    Map -.->|Key 2| NodeB
```

#### Evaluation Rubric
- **Junior Answer:** Uses a standard `dict`, loops through all keys on every `get()` to check TTL ($O(N)$), uses no locks or puts a global lock around naive operations.
- **Senior Answer:** Uses `collections.OrderedDict` with `move_to_end()`, introduces `threading.Lock`, checks TTL on access, but forgets to clean up expired entries during high-write phases.
- **Staff Answer:** Implements explicit doubly linked list with sentinel nodes, evaluates lock contention trade-offs (e.g., read-write locks or partitioned stripe hashing), incorporates passive access eviction plus active background sweeping, and documents memory bounds.

---

## Laboratory Walkthrough & Notebook Companion Guide

The companion notebook `../notebooks/CS-01_python_core.ipynb` implements the computational experiments derived in this chapter.

### Running the Computational Labs
1. **Lab 1: Memory Profiling Across Container Architectures:** Quantify the exact byte footprint of Python lists, tuples, deques, and integer arrays using `sys.getsizeof` and heap traversal.
2. **Lab 2: CPython Hash Collision & Perturbation Simulation:** Programmatically construct keys that produce identical modulo hash slots, observe probe chain lengths, and visualize probe trajectories across table load factors.
3. **Lab 3: Dynamic Array Resizing Benchmarks:** Profile memory reallocation boundaries across $10^6$ continuous appends, verifying the geometric growth formula $S + (S \gg 3) + 6$.
4. **Lab 4: Functional Pipelines vs Comprehension Throughput:** Compare execution time and memory peak between lazy generator streams and eager list comprehensions.
5. **Lab 5: Senior Stress Test:** Execute the thread-safe LRU TTL Cache under concurrent worker threads, verifying zero data race conditions and zero memory leaks.
