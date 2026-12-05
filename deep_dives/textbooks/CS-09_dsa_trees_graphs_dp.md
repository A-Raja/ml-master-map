# CS-09: Data Structures & Algorithms: Trees, Graphs, Dynamic Programming & Recursion

> **Topic Index:** CS-09  
> **Formal Title:** Non-Linear Hierarchies, Shortest Paths, Topological Ordering, DP State-Spaces & Amortized Optimization  
> **Domain Phase:** Phase 1: CS & Mathematical Computing Foundations  
> **Target Audience:** Quantitative Software Engineers, Machine Learning Systems Architects, Senior Algorithm Engineers, Staff Technical Leaders  
> **Companion Notebook:** `../notebooks/CS-09_dsa_trees_graphs_dp.ipynb`  
> **Prerequisites:** Python Core (`CS-01`), Linear DSA & Hashing (`CS-08`)

---

## 1. Executive Summary & High-Level Architecture

### 1.1 The Mental Model: Non-Linear Topologies and Optimal Substructure
Linear data structures (arrays, linked lists) model sequential streams where each element has at most one predecessor and one successor. In real-world computing—such as neural network computational graphs, distributed transaction dependency DAGs, geographic routing networks, and combinatorial resource allocation—data is inherently **hierarchical and topological**.

Consider the progression of non-linear abstraction:
1. **The Binary Tree & BST:** A recursive hierarchy where each node branches into at most two subtrees. Imposing an ordering invariant ($v_{\text{left}} < v_{\text{parent}} < v_{\text{right}}$) transforms linear search into a logarithmic divide-and-conquer traversal ($O(H)$).
2. **The Graph ($G = (V, E)$):** The generalized mathematical representation of relationships between arbitrary entities. Vertices ($V$) model states or nodes, while edges ($E$) model pairwise constraints, capacities, or latencies.
3. **Topological Ordering (DAGs):** Linear serialization of vertices in a Directed Acyclic Graph such that every directed edge $u \to v$ guarantees that $u$ precedes $v$ (the foundation of build systems like Bazel, execution engines like Spark/PyTorch, and package managers).
4. **Dynamic Programming (DP):** An algorithmic paradigm that solves complex multi-stage decision problems by decomposing them into overlapping subproblems exhibiting **optimal substructure**. By memoizing or tabulating intermediate states, DP collapses exponential search spaces ($O(2^N)$ or $O(N!)$) into polynomial runtime ($O(N \cdot K)$).

### 1.2 System Architecture & Algorithmic Hierarchy Diagram

```mermaid
flowchart TD
    subgraph NonLinearFoundations [Hierarchical & Relational Topologies]
        Tree[Binary Tree / BST / Trie]
        Graph[General Graph: Directed / Undirected / Weighted]
        DAG[Directed Acyclic Graph: Causal Dependencies]
    end

    subgraph TraversalEngines [Graph Traversal & Pathfinding]
        Tree --> DFS[Depth-First Search: Backtracking & Pre/In/Post Order]
        Tree --> BFS[Breadth-First Search: Level-Order & Unweighted Shortest Path]
        Graph --> DSU[Disjoint Set Union: Cycle Detection & MST]
        Graph --> Dijkstra[Dijkstra Min-Heap: Non-Negative Shortest Path]
        Graph --> Bellman[Bellman-Ford: Negative Weights & Arbitrage Cycles]
        DAG --> Topo[Topological Sort: Kahn's In-Degree Algorithm]
    end

    subgraph OptimizationEngines [Dynamic Programming Paradigms]
        DAG --> Recur[Recurrence Relations: Master Theorem Bounds]
        Recur --> TopDown[Top-Down DP: Recursion + Memoization Cache]
        Recur --> BottomUp[Bottom-Up DP: Topological Tabulation]
        BottomUp --> Compress[Space Compression: Rolling 1D Buffers]
    end
```

---

## 2. Motivation & First-Principles Intuition

### 2.1 The Crisis of Combinatorial Explosion
When navigating decision trees without memoization—such as finding the shortest path across a grid, evaluating all subsets in a knapsack, or finding the longest common subsequence between DNA sequences—the number of possible paths explodes exponentially:

$$\text{Path Count} \propto 2^N \quad \text{or} \quad N!$$

For $N = 50$:
- $2^{50} \approx 1.125 \times 10^{15}$ operations (running for 13 days on a gigahertz CPU).
- $50! \approx 3.04 \times 10^{64}$ operations (exceeding the lifespan of the universe).

However, close inspection of the combinatorial search tree reveals an astonishing mathematical phenomenon: **Overlapping Subproblems**. The vast majority of branches re-evaluate identical sub-states millions of times:

```
Naive Fibonacci Recursion: Extreme Redundancy
                     fib(5)
                  /          \
             fib(4)          fib(3)  <-- Duplicate Subtree!
            /      \        /      \
        fib(3)    fib(2)  fib(2)  fib(1)
       /      \
    fib(2)  fib(1)
```

By storing the result of `fib(k)` upon its first evaluation, the recursion tree collapses into a linear directed chain of $N$ states, dropping complexity from $O(2^N)$ to $O(N)$!

### 2.2 Paradigm Comparison Matrix

| Algorithmic Strategy | Primary State Representation | Traversal Strategy | Space Optimization Mechanism | Ideal Application Domain |
|---|---|---|---|---|
| **Greedy Search** | Locally optimal choice at each step | Single forward pass (no backtracking) | $O(1)$ memory; no state history stored | Minimum spanning trees (Prim/Kruskal), Dijkstra, Huffman coding |
| **Backtracking (DFS)** | State-space search tree with pruning | Depth-first depth traversal with un-choose | $O(H)$ recursion call stack | Constraint satisfaction (N-Queens, Sudoku), subset generation |
| **Top-Down DP (Memo)** | Recursive function with hash cache | Demand-driven recursive evaluation | $O(\text{States}) + O(\text{Depth})$ call stack | Sparse state spaces, intuitive recursive formulation |
| **Bottom-Up DP (Tab)** | 1D / 2D table filled iteratively | Topological order from base cases to target | $O(1)$ or $O(W)$ via rolling array compression | Dense state spaces, high-performance production loops |
| **Kahn's Topo Sort** | In-degree counter array + FIFO queue | Breadth-first dependency resolution | $O(V + E)$ queue and degree vectors | Task schedulers, package resolution, build DAGs |

---

## 3. First-Principles Mathematical Formulation

### 3.1 The Master Theorem for Divide-and-Conquer Recurrences
In recursive tree algorithms (Merge Sort, Binary Search, Karatsuba Multiplication), the runtime $T(n)$ on input size $n$ satisfies the canonical recurrence:

$$T(n) = a \, T\left(\frac{n}{b}\right) + f(n)$$

Where:
- $a \ge 1$ is the number of subproblems spawned at each step.
- $b > 1$ is the factor by which the subproblem size is scaled down.
- $f(n)$ is the non-recursive work required to divide the problem and combine solutions.

Let the **Critical Exponent** be:

$$c_{\text{crit}} = \log_b a$$

The asymptotic bound of $T(n)$ is governed by the relationship between $f(n)$ and $n^{c_{\text{crit}}}$:

#### Case 1: Subproblem Dominated ($f(n)$ grows polynomially slower)
If $f(n) = O(n^{c_{\text{crit}} - \varepsilon})$ for some constant $\varepsilon > 0$:

$$T(n) = \Theta\left( n^{\log_b a} \right)$$

#### Case 2: Balanced Boundary ($f(n)$ matches critical exponent)
If $f(n) = \Theta(n^{c_{\text{crit}}} \log^k n)$ for $k \ge 0$:

$$T(n) = \Theta\left( n^{\log_b a} \log^{k+1} n \right)$$

*(Example: Merge Sort with $a=2, b=2, k=0 \implies T(n) = \Theta(n \log n)$).*

#### Case 3: Work-Dominated ($f(n)$ grows polynomially faster)
If $f(n) = \Omega(n^{c_{\text{crit}} + \varepsilon})$ and satisfies the regularity condition $a f(n/b) \le c f(n)$ for some $c < 1$:

$$T(n) = \Theta(f(n))$$

---

### 3.2 Dynamic Programming: 0/1 Knapsack Bellman Recurrence
Given $N$ items, each with weight $w_i \in \mathbb{Z}^+$ and value $v_i \in \mathbb{R}^+$, and a knapsack with maximum weight capacity $W \in \mathbb{Z}^+$:

Let $DP(i, w)$ denote the maximum value obtainable using a subset of the first $i$ items with total weight not exceeding $w$.

The **Principle of Optimality (Bellman)** defines the recursive state transition:

$$DP(i, w) = \begin{cases} 0 & \text{if } i = 0 \lor w = 0 \\ DP(i-1, w) & \text{if } w_i > w \\ \max\left( DP(i-1, w), \; DP(i-1, w - w_i) + v_i \right) & \text{if } w_i \le w \end{cases}$$

#### Space Complexity Compression:
Because row $i$ depends strictly on elements from the previous row $i-1$, the entire $N \times W$ matrix collapses into a **single 1D array of size $W+1$**.

Traversing $w$ in **reverse descending order** ($W$ down to $w_i$) prevents an item from being included multiple times:

$$DP[w] = \max(DP[w], \; DP[w - w_i] + v_i), \quad \text{for } w = W, W-1, \dots, w_i$$

---

### 3.3 Longest Common Subsequence (LCS) Optimal Substructure
Given two sequences $X = \langle x_1, \dots, x_m \rangle$ and $Y = \langle y_1, \dots, y_n \rangle$:

Let $L(i, j)$ be the length of the longest common subsequence of prefixes $X[1..i]$ and $Y[1..j]$.

$$L(i, j) = \begin{cases} 0 & \text{if } i = 0 \lor j = 0 \\ L(i-1, j-1) + 1 & \text{if } x_i = y_j \\ \max\left( L(i-1, j), \; L(i, j-1) \right) & \text{if } x_i \ne y_j \end{cases}$$

Time complexity: $O(m \cdot n)$. Space complexity: $O(\min(m, n))$ using two alternating rolling row buffers.

---

### 3.4 Shortest Paths: Dijkstra vs. Bellman-Ford Recurrences
Given a directed graph $G = (V, E)$ with edge weight function $w: E \to \mathbb{R}$:

#### 1. Dijkstra's Algorithm (Greedy Relaxation with Min-Priority Queue)
Valid strictly when all edge weights are non-negative: $\forall e \in E, w(e) \ge 0$.

Maintains a set $S$ of vertices whose shortest distance from source $s$ is finalized. At each step, selects $u \in V \setminus S$ minimizing $d(u)$ and relaxes all outgoing edges $(u, v) \in E$:

$$d(v) = \min(d(v), \; d(u) + w(u, v))$$

Complexity with a binary min-heap: $O((|V| + |E|) \log |V|)$.

#### 2. Bellman-Ford Algorithm (Dynamic Programming Relaxation)
Handles arbitrary negative edge weights and detects negative weight cycles.

Let $d^{(k)}(v)$ denote the shortest path distance from $s$ to $v$ using at most $k$ edge hops.

$$d^{(k)}(v) = \min\left( d^{(k-1)}(v), \; \min_{(u, v) \in E} \left( d^{(k-1)}(u) + w(u, v) \right) \right)$$

Running $k = 1, \dots, |V|-1$ relaxations guarantees convergence. If a further relaxation on iteration $|V|$ reduces any distance:

$$\exists (u, v) \in E \text{ such that } d(u) + w(u, v) < d(v) \implies \text{Negative Weight Cycle Exists!}$$

Complexity: $O(|V| \cdot |E|)$ time, $O(|V|)$ space.

---

### 3.5 Disjoint Set Union (DSU) & The Inverse Ackermann Function
Disjoint Set Union (Union-Find) maintains partitions over an $N$-element universe.

Using two foundational optimizations:
1. **Path Compression:** During `find(x)`, flattens the tree by attaching all visited nodes directly to the root:

$$\text{parent}[x] = \text{find}(\text{parent}[x])$$

2. **Union by Rank (or Size):** During `union(x, y)`, attaches the shallower tree beneath the root of the deeper tree.

#### Tarjan's Theorem:
Any sequence of $M$ operations across $N$ elements executes in amortized time:

$$T(M, N) = O(M \cdot \alpha(N))$$

Where $\alpha(N)$ is the **Functional Inverse of the Ackermann Function** $A(k, k)$. Because the Ackermann function grows hyper-exponentially:

$$A(4, 4) = 2^{2^{2^{65536}}} - 3$$

For all practical inputs in the physical universe ($N \le 10^{80}$ atoms), $\alpha(N) \le 4$. DSU runs in **effective $O(1)$ amortized constant time**.

---

## 4. Algorithmic Mechanics & Step-by-Step Computational Workflow

### 4.1 Topological Sorting via Kahn's In-Degree Algorithm
To evaluate execution order in a Directed Acyclic Graph (DAG), Kahn's algorithm operates on vertex in-degrees:

```mermaid
flowchart LR
    A[Compute In-Degrees for all V] --> B[Initialize FIFO Queue with In-Degree = 0]
    B --> C{Queue Empty?}
    C -->|No| D[Pop Vertex u; Append to Result List]
    D --> E[For each Neighbor v of u: Decrement In-Degree of v]
    E --> F{In-Degree of v == 0?}
    F -->|Yes| G[Push v onto Queue]
    F -->|No| C
    G --> C
    C -->|Yes| H{Processed Count == |V|?}
    H -->|Yes| I[Valid Topological Order Emitted]
    H -->|No| J[Cycle Detected: Graph is NOT a DAG!]
```

---

### 4.2 Lowest Common Ancestor (LCA) in Binary Trees
The Lowest Common Ancestor of nodes $p$ and $q$ is the deepest node in tree $T$ that has both $p$ and $q$ as descendants.

```python
class TreeNode:
    def __init__(self, val: int, left=None, right=None):
        self.val = val
        self.left = left
        self.right = right

def lowest_common_ancestor(root: TreeNode | None, p: TreeNode, q: TreeNode) -> TreeNode | None:
    # Base case: empty tree or matched target node
    if root is None or root == p or root == q:
        return root
        
    left = lowest_common_ancestor(root.left, p, q)
    right = lowest_common_ancestor(root.right, p, q)
    
    # If both subtrees return non-null, root is the LCA split point!
    if left is not None and right is not None:
        return root
        
    return left if left is not None else right
```

---

## 5. Real-World Architecture & Production Systems

### 5.1 Call Stack Frame Internals, Recursion Limits & Tail Calls
Every recursive function call pushes an activation record (stack frame) onto the thread's call stack:
- Return address pointer ($8\text{ bytes}$)
- Local variable bindings and parameters ($32 - 128\text{ bytes}$)
- Frame base pointer ($8\text{ bytes}$)

In standard CPython, `sys.getrecursionlimit()` defaults to $1,000$. Exceeding this boundary triggers:

$$\text{RecursionError: maximum recursion depth exceeded in comparison}$$

Furthermore, **CPython does NOT support Tail Call Optimization (TCO)**. Consequently, deep recursions over degenerate linked graphs ($N > 10^4$) cause process stack overflows.

**Production Remediation:** Convert deep recursions into iterative loops utilizing an explicit heap-allocated list as an artificial stack (`stack = [initial_state]`).

### 5.2 Currency Arbitrage Cycles via Bellman-Ford
In quantitative trading, foreign exchange rates form a complete directed graph where vertices are currencies ($USD, EUR, GBP, JPY$) and directed edges are exchange rates $R(u, v)$.

An arbitrage opportunity exists if a closed sequence of conversions yields a net multiplication factor $> 1.0$:

$$R(c_1, c_2) \cdot R(c_2, c_3) \dots R(c_k, c_1) > 1.0$$

Taking the negative natural logarithm of both sides converts the multiplicative problem into an additive shortest-path problem:

$$\ln\left( \prod R(c_i, c_{i+1}) \right) > 0 \iff \sum_{i=1}^k \left( -\ln R(c_i, c_{i+1}) \right) < 0$$

By setting edge weights to $w(u, v) = -\ln R(u, v)$, an arbitrage opportunity is mathematically equivalent to a **Negative Weight Cycle**. Running Bellman-Ford detects the arbitrage loop in $O(|V| \cdot |E|)$ time!

---

## 6. Comparative Decision Matrix & Trade-Off Analysis

### 6.1 Shortest Path & Graph Search Selection Matrix

| Algorithm | Edge Weights Allowed | Negative Cycles Detected? | Time Complexity | Auxiliary Space | Architectural Sweet Spot |
|---|---|---|---|---|---|
| **Breadth-First Search (BFS)** | Unweighted / Uniform ($w=1$) | N/A | $O(|V| + |E|)$ | $O(|V|)$ | Shortest hop counts in social graphs, maze routing |
| **Dijkstra (Binary Heap)** | Strictly non-negative ($w \ge 0$) | No (infinite loop) | $O((|V| + |E|) \log |V|)$ | $O(|V|)$ | GPS navigation, network packet routing (OSPF) |
| **Bellman-Ford** | Arbitrary real weights ($\mathbb{R}$) | Yes (flagged on step $|V|$) | $O(|V| \cdot |E|)$ | $O(|V|)$ | Forex arbitrage detection, distance-vector routing (RIP) |
| **Floyd-Warshall** | Arbitrary (no negative cycles) | Yes (negative diagonal) | $O(|V|^3)$ | $O(|V|^2)$ | Dense graphs ($|E| \approx |V|^2$), all-pairs distances |
| **A* Heuristic Search** | Strictly non-negative ($w \ge 0$) | No | $O(|E|)$ (heuristic dependent) | $O(|V|)$ | Game AI pathfinding with Euclidean distance heuristic |

---

## 7. Failure Modes, Edge Cases & Antipatterns

### 7.1 Diagnostic and Remediation Matrix

| Failure Mode | Root Cause | Observable Symptom | Detection Method | Mitigation Strategy |
|---|---|---|---|---|
| **Call Stack Overflow** | Deep recursion on unbalanced binary tree ($H \approx N$) | `RecursionError: maximum recursion depth exceeded` | Stack trace points to recursive self-invocation | Increase `sys.setrecursionlimit()`, or refactor to iterative DFS using explicit heap stack |
| **Knapsack Forward Loop Corruption** | Iterating weight capacity forward ($w_i \to W$) in 1D 0/1 knapsack | Item is purchased multiple times; transforms into Unbounded Knapsack | Output value exceeds optimal 0/1 knapsack bound | Enforce strict reverse iteration: `for w in range(W, w_i - 1, -1)` |
| **Dijkstra Negative Cycle Lockup** | Passing negative edge weights to standard Dijkstra | Infinite loop or incorrect shortest distance calculations | Validate input graph weights $\min_{(u,v)} w(u,v) < 0$ | Use Bellman-Ford or Johnson's algorithm for negative edge weights |
| **DSU Missing Path Compression** | Implementing `find()` without updating `parent[x] = find(parent[x])` | Tree degenerates into tall linear chain; DSU operations slow to $O(N)$ | Performance benchmark degrades under sequential joins | Always combine path compression with union-by-rank |
| **Topological Sort Cycle Hang** | Kahn's algorithm on graph containing directed cycles | Emitted list contains fewer than $|V|$ vertices | Assert `len(topo_order) == len(V)` | Raise `ValueError("Cycle detected in graph")` when count $< |V|$ |
| **DP Floating-Point State Collision** | Using continuous floats as dictionary keys in memoization cache | Cache misses due to IEEE 754 precision noise (`0.1 + 0.2 != 0.3`) | Redundant re-computation and massive memory bloat | Discretize floats into integer scaled buckets: `int(val * 1000)` |

---

## 8. Senior-Level System Design & Staff Interview Questions

### Scenario 1: Distributed Build Dependency Scheduler (DAG Engine)
**Question:** Design the core execution engine of a distributed build system (like Bazel or Google Borg) that coordinates $500,000$ compilation tasks. Tasks have strict acyclic dependencies ($A$ must compile before $B$). The engine must detect cyclical dependencies, identify the **Critical Path** (longest latency chain), and schedule independent tasks across a cluster of 1,000 worker nodes.

**Solution Architecture:**
1. **DAG Representation:** Store the dependency graph as an Adjacency List using contiguous integer vertex IDs (`uint32`).
2. **Cycle Detection & Scheduling via Kahn's Algorithm:**
   - Compute in-degrees for all $500,000$ tasks.
   - Seed a distributed priority queue (Redis / Kafka) with all tasks having `in_degree == 0`.
   - As workers finish task $u$, atomically decrement in-degrees of all child tasks $v \in \text{Adj}[u]$. When $v$'s in-degree hits 0, publish $v$ to the worker pool.
   - If the queue exhausts before all tasks are compiled, the un-processed tasks constitute the dependency cycle.
3. **Critical Path Identification via DAG Dynamic Programming:**
   - On a DAG, the longest path is efficiently solvable in linear $O(V + E)$ time (unlike general graphs where longest path is NP-hard).
   - In reverse topological order, compute the maximum finish time:
     $$T_{\text{finish}}(u) = \text{duration}(u) + \max_{(u, v) \in E} T_{\text{finish}}(v)$$
   - The task maximizing $T_{\text{finish}}$ at the root is the bottleneck critical path. Allocating maximum CPU/RAM to critical path tasks minimizes overall cluster build latency.

### Scenario 2: Real-Time Currency Arbitrage Detection Engine
**Question:** Build an ultra-low latency FX arbitrage engine monitoring 200 currency pairs streaming 100,000 tick quotes per second. The system must execute risk-free triangular arbitrage before price discrepancies close ($<5\text{ ms}$).

**Solution Architecture:**
1. **Pre-Allocated Adjacency Matrix:** With $|V| \approx 50$ currencies, represent the graph as a dense $50 \times 50$ 2D NumPy array of 64-bit floats storing $-\ln(\text{bid\_price})$.
2. **Optimized Shortest Path Variant (SPFA / Bellman-Ford):**
   - The Shortest Path Faster Algorithm (SPFA) maintains a FIFO queue of candidate relaxing vertices, skipping vertices whose distances did not change in the previous cycle.
   - Run SPFA across all currency nodes.
3. **Negative Cycle Reconstruction:**
   - Maintain a `predecessor[v]` array during relaxation.
   - Upon detecting a vertex relaxing on cycle hop $> |V|$, follow predecessor pointers backward until a cycle is closed.
   - Execute multi-leg atomic limit orders via direct market gateways.

### Candidate Evaluation Rubric

| Competency Area | Junior Candidate Expectation | Senior Candidate Expectation | Staff / Principal Architect Expectation |
|---|---|---|---|
| **Graph Mechanics** | Implements standard BFS/DFS; confuses DAGs with trees. | Detects cycles via 3-color DFS or Kahn's algorithm; implements Dijkstra with heaps. | Solves DAG longest path via DP; models complex domain problems as graphs (Forex arbitrage, build systems). |
| **Dynamic Programming** | Solves basic Fibonacci or coin change; struggles with 2D tables. | Explains optimal substructure and overlapping subproblems; implements 1D space compression. | Formulates state spaces rigorously; analyzes asymptotic bounds via Master Theorem; mitigates cache-line misses in table traversals. |
| **Systems Realism** | Hits `RecursionError` and does not understand why. | Replaces recursion with iterative explicit stacks; identifies CPython recursion limits. | Quantifies stack frame memory footprint; evaluates parallel scheduling topologies; designs distributed lock-free DAG executors. |

---

## 9. Laboratory Walkthrough & Notebook Companion Guide

The companion notebook `../notebooks/CS-09_dsa_trees_graphs_dp.ipynb` provides concrete, executable implementations of every algorithm:

1. **Cell 1–2: Environment Setup & Graph Benchmark Harness:** Instantiates timing fixtures and imports pure Python standard libraries.
2. **Cell 3: Binary Search Tree (BST) & Lowest Common Ancestor:** Implements a complete BST with recursive insertion and the $O(H)$ Lowest Common Ancestor algorithm.
3. **Cell 4: Topological Sort & Cycle Detection Engine:** Implements Kahn's in-degree algorithm, demonstrating both clean linear execution on valid DAGs and cycle detection on circular graphs.
4. **Cell 5: Dijkstra vs. Bellman-Ford Shortest Paths:** Constructs a weighted directed graph, finding shortest paths with Dijkstra's min-heap and detecting negative currency arbitrage loops with Bellman-Ford.
5. **Cell 6: 0/1 Knapsack: 2D Tabulation vs. 1D Space Compression:** Compares standard $O(N \cdot W)$ 2D matrix DP against the memory-optimized $O(W)$ reverse 1D array.
6. **Cell 7: Senior Stress Test: Recursion Stack Overflow vs. Iterative DFS:** Stresses CPython's recursion limit on a deep degenerate tree ($N = 2,500$), demonstrating the crash and verifying the iterative heap-stack remediation.
