# Mathematical Companion: Relational Algebra, Three-Valued Logic & Query Optimization

This mathematical companion provides the formal relational algebra, three-valued logic (3VL) lattices, query optimization rewrite rules, cardinality estimation probability models, and window function complexity theory underlying SQL. It directly supplements `part_02_sql.md` by explaining the mathematical principles governing cost-based query planners, relational transformations, join cardinality bounds, and analytical windowing.

---

## Visual Mental Model & Geometric Intuition

### The Relational Hyper-Graph & The 3VL Truth Lattice

To construct an intuitive visual mental model of database engines and relational processing, consider two geometric structures:

1. **The Three-Valued Logic (3VL) Partial Order Lattice:** Standard boolean algebra is a 2-element boolean lattice $\{0, 1\}$. SQL operates over a 3-element Kleene truth lattice where $\text{UNKNOWN} = \frac{1}{2}$ sits midway between $\text{FALSE} = 0$ and $\text{TRUE} = 1$:

```mermaid
graph TD
    T["TRUE (1.0)"] --> U["UNKNOWN (0.5)"]
    U --> F["FALSE (0.0)"]
```

Logical AND is the **meet** operator ($\min$), finding the greatest lower bound:

$$A \land B = \min(A, B)$$

Logical OR is the **join** operator ($\max$), finding the least upper bound:

$$A \lor B = \max(A, B)$$

Negation is a geometric reflection across the mid-point $\frac{1}{2}$:

$$\neg A = 1 - A$$

If a row evaluates to $\text{UNKNOWN}$ under a `WHERE` clause filter, it fails because SQL's filter criterion strictly requires $\text{eval}(\text{predicate}) = \text{TRUE} = 1.0$.

2. **The Query Optimization Hyper-Graph:** A multi-table join query is a hyper-graph where tables are vertices and join predicates are edges. The cost-based optimizer navigates an exponential search space of join trees (left-deep, bushy) using dynamic programming to find the Hamiltonian path that minimizes total intermediate row materialization.

---

## Real-World Problem Context

In distributed feature engineering, cloud data warehouses (Snowflake, BigQuery, ClickHouse), and transactional databases (PostgreSQL), mathematical ignorance in SQL causes catastrophic production failures:

1. **Catastrophic Cartesian Product Explosions in Feature Merging:** An ML engineer joins an `events` table ($10^7$ rows) with a `user_metadata` table ($10^6$ rows). Due to a missing join predicate or non-unique duplicate keys, the database triggers an accidental cross join. The intermediate cardinality explodes to $10^{13}$ rows, saturating disk spooling, exhausting terabytes of cloud storage, and generating a $\$40,000$ cloud compute billing spike overnight.
2. **Silent Training Set Poisoning via `NOT IN (NULL)`:** A data pipeline extracts negative training instances using `WHERE item_id NOT IN (SELECT item_id FROM fraud_events)`. If the subquery contains even a single `NULL` value, 3VL logic causes the entire expression to evaluate to `UNKNOWN` for every single candidate row. The query returns zero rows, causing feature extraction pipelines to fail silently and starving downstream retraining jobs.
3. **Cardinality Misestimation in Cost-Based Optimizers (CBO):** In a 5-table join query, an optimizer assumes statistical independence between `country` and `city`. The true correlation is near $1.0$. The optimizer misestimates selectivity by $1,000\times$, selecting a Nested Loop Join instead of a Hash Join. A query designed to complete in 2 seconds runs for 6 hours, deadlocking analytical workers.
4. **Quadratic Window Frame Degradation in Streaming Analytics:** A continuous time-series feature computes a 30-day moving average using `ROWS BETWEEN 10000 PRECEDING AND CURRENT ROW`. Naive implementations re-sum the frame for every row in $\mathcal{O}(N \cdot W)$ time, causing pipeline latency to breach real-time scoring deadlines.

---

## Mathematical Mechanism (HOW It Works Mechanically)

### 1. Formal Relational Algebra (Codd's Primitives & Derived Operators)

Relational algebra is an abstract procedural query language operating on relations (sets of tuples). Let $R$ and $S$ be relations with attribute schemas $\text{attr}(R)$ and $\text{attr}(S)$.

#### The Six Primitive Operators (Codd's Relational Completeness)
1. **Selection ($\sigma_\phi(R)$):** Filters tuples satisfying propositional formula $\phi$:
   $$\sigma_\phi(R) = \{t \in R \mid \phi(t) = \text{TRUE}\}$$
2. **Projection ($\pi_A(R)$):** Restricts tuples to attribute subset $A \subseteq \text{attr}(R)$:
   $$\pi_A(R) = \{t[A] \mid t \in R\}$$
3. **Cartesian Product ($R \times S$):** Pairwise tuple concatenation:
   $$R \times S = \{t \circ u \mid t \in R, u \in S\}, \quad \text{where } \text{attr}(R \times S) = \text{attr}(R) \cup \text{attr}(S)$$
4. **Set Union ($R \cup S$):** Merges tuples from union-compatible relations ($\text{attr}(R) = \text{attr}(S)$):
   $$R \cup S = \{t \mid t \in R \lor t \in S\}$$
5. **Set Difference ($R - S$):** Retains tuples present in $R$ but absent in $S$:
   $$R - S = \{t \mid t \in R \land t \notin S\}$$
6. **Rename ($\rho_{S}(R)$ or $\rho_{A \to B}(R)$):** Renames relation or attributes.

#### Derived Join Operators
- **Natural Join ($R \bowtie S$):**
  $$R \bowtie S = \pi_{\text{attr}(R) \cup \text{attr}(S)} \left( \sigma_{R.A_1 = S.A_1 \land \dots \land R.A_k = S.A_k}(R \times S) \right)$$
- **Theta Join ($R \bowtie_\theta S$):**
  $$R \bowtie_\theta S = \sigma_\theta(R \times S)$$
- **Semi-Join ($R \ltimes_\theta S$):** Returns tuples of $R$ that have at least one match in $S$:
  $$R \ltimes_\theta S = \pi_{\text{attr}(R)}(R \bowtie_\theta S)$$
- **Anti-Join ($R \rhd_\theta S$):** Returns tuples of $R$ that have no match in $S$:
  $$R \rhd_\theta S = R - (R \ltimes_\theta S)$$

---

### 2. Equivalence Rewrite Rules for Query Optimization

Database query optimizers transform an AST (Abstract Syntax Tree) into an optimal execution plan using relational equivalence transformations:

```mermaid
graph TD
    A["Initial Query Tree: Selection sigma over Join"] -->|"Pushdown Rule"| B["Optimized Tree: Selection pushed before Join"]
    B --> C["Massively Reduced Intermediate Cardinality |R'| << |R|"]
```

#### Selection Pushdown Theorem
Let $\theta$ be a predicate referencing only attributes of relation $R$. Then:

$$\sigma_\theta(R \bowtie S) \equiv \sigma_\theta(R) \bowtie S$$

#### Proof:
For any tuple $t \in R \bowtie S$:
$$\begin{aligned}
t \in \sigma_\theta(R \bowtie S) &\iff t \in (R \bowtie S) \land \theta(t) = \text{TRUE} \\
&\iff t[R] \in R \land t[S] \in S \land \text{join\_cond}(t) \land \theta(t[R]) = \text{TRUE} \\
&\iff (t[R] \in R \land \theta(t[R]) = \text{TRUE}) \land t[S] \in S \land \text{join\_cond}(t) \\
&\iff t[R] \in \sigma_\theta(R) \land t[S] \in S \land \text{join\_cond}(t) \\
&\iff t \in (\sigma_\theta(R) \bowtie S)
\end{aligned}$$

Because $|\sigma_\theta(R)| \ll |R|$, executing the filter first slashes the number of input rows to the join algorithm from $|R|$ to $|R'|$, reducing join computation time from $\mathcal{O}(|R| + |S|)$ to $\mathcal{O}(|R'| + |S|)$.

---

### 3. Three-Valued Logic (3VL) Algebra & Kleene Lattice

In SQL, comparisons involving `NULL` yield $\text{UNKNOWN}$.
Let truth values be mapped to real numbers:

$$\mathcal{T} = \left\{ \text{FALSE} = 0, \ \text{UNKNOWN} = \frac{1}{2}, \ \text{TRUE} = 1 \right\}$$

The fundamental truth functions are defined algebraically:

$$\begin{aligned}
A \land B &= \min(A, B) \\
A \lor B &= \max(A, B) \\
\neg A &= 1 - A
\end{aligned}$$

#### Algebraic Proof of the `NOT IN (NULL)` Trap
Consider the query predicate $x \notin \{a_1, a_2, \dots, a_k\}$, which expands logically to:

$$x \neq a_1 \land x \neq a_2 \land \dots \land x \neq a_k$$

Suppose one of the elements is `NULL`, say $a_k = \text{NULL}$.
By definition of null equality, for any non-null $x$:

$$(x \neq \text{NULL}) = \text{UNKNOWN} = \frac{1}{2}$$

Evaluating the total conjunction:

$$\begin{aligned}
\text{Eval} &= \min\left( (x \neq a_1), (x \neq a_2), \dots, (x \neq a_{k-1}), \ (x \neq \text{NULL}) \right) \\
&= \min\left( \text{val}_1, \dots, \text{val}_{k-1}, \ \frac{1}{2} \right) \le \frac{1}{2} < 1.0
\end{aligned}$$

Because the result is at most $\frac{1}{2} = \text{UNKNOWN}$, it can **never** equal $1.0 = \text{TRUE}$.
SQL's `WHERE` clause filters out any row where the condition is not strictly `TRUE`. Consequently, the filter evaluates to `UNKNOWN` for every single row in the dataset, returning zero rows.

---

### 4. Join Cardinality & Selectivity Estimation

A cost-based optimizer requires accurate cardinality estimates to choose between Nested Loop Join, Hash Join, and Merge Join.

#### Single-Attribute Selectivity ($s$)
Let $R$ have $|R|$ total rows, and let $V(A, R)$ denote the number of distinct values of attribute $A$ in $R$.
Under the **Uniform Distribution Assumption**, the selectivity of an equality predicate $A = \text{constant}$ is:

$$s(A = c) = \frac{1}{V(A, R)}$$

Expected output rows:

$$\mathbb{E}[|\sigma_{A = c}(R)|] = |R| \times s(A = c) = \frac{|R|}{V(A, R)}$$

#### Join Selectivity Formula
Consider an equijoin $R \bowtie_{R.A = S.A} S$. Assume:
1. Containment of Value Sets: The smaller distinct value set is a subset of the larger distinct value set.
2. Uniformity: Values are uniformly distributed.

The join selectivity factor $s(R \bowtie_A S)$ is given by:

$$s(R \bowtie_A S) = \frac{1}{\max(V(A, R), V(A, S))}$$

#### Proof of Join Cardinality Upper Bound
For each tuple $t \in R$, the expected number of matching tuples in $S$ is $\frac{|S|}{V(A, S)}$.
Summing across all $|R|$ tuples:

$$\mathbb{E}[|R \bowtie_A S|] = |R| \cdot \frac{|S|}{\max(V(A, R), V(A, S))} = \frac{|R| \cdot |S|}{\max(V(A, R), V(A, S))}$$

If $A$ is a primary key of $S$, then $V(A, S) = |S|$, yielding:

$$\mathbb{E}[|R \bowtie_A S|] = \frac{|R| \cdot |S|}{|S|} = |R|$$

The output size is guaranteed to be at most $|R|$, preventing fan-out explosions.

---

### 5. Monotonic Deque Sliding Window Complexity

In analytical SQL, sliding window aggregations (`AVG(x) OVER (PARTITION BY k ORDER BY t ROWS BETWEEN W PRECEDING AND CURRENT ROW)`) compute statistics over a moving frame of width $W$.

- **Naive Recomputation:** Summing $W$ elements for each of the $N$ rows requires $\mathcal{O}(N \cdot W)$ operations.
- **Incremental Add-Subtract:** Adding the incoming element and subtracting the outgoing element runs in $\mathcal{O}(N)$ total time for distributive aggregations (`SUM`, `COUNT`).
- **Monotonic Double-Ended Queue (Deque) for Extremum (`MIN`/`MAX`):**
  Maintaining the maximum over a sliding window requires a monotonic deque where elements are kept in strictly decreasing order.
  - When element $x_i$ arrives, elements smaller than $x_i$ are popped from the back of the deque (they can never be the maximum again).
  - Outdated elements whose index is $< i - W$ are popped from the front.
  - Each element is pushed onto the deque once and popped at most once.

Total operations across $N$ rows:

$$T(N) \le 2N = \mathcal{O}(N)$$

Amortized time per row is strictly $\mathcal{O}(1)$, independent of window size $W$.

---

## Justification & Alternatives (WHY This Math Over Alternatives)

### Physical Join Execution Algorithm Trade-offs

| Physical Operator | Time Complexity | Working Memory | Disk Spill Behavior | Best Input Pre-Conditions |
|---|---|---|---|---|
| **Nested Loop Join** | $\mathcal{O}(\|R\| \cdot \|S\|)$ | $\mathcal{O}(1)$ | Never spills | One table is tiny ($<100$ rows) with index on inner |
| **Index Nested Loop** | $\mathcal{O}(\|R\| \log \|S\|)$ | $\mathcal{O}(1)$ | Never spills | Inner table has B-Tree index on join key |
| **Classic Hash Join** | $\mathcal{O}(\|R\| + \|S\|)$ | $\mathcal{O}(\|R\|)$ | Spills to disk if hash table exceeds RAM | Large unsorted tables; equijoin ($=$) only |
| **Sort-Merge Join** | $\mathcal{O}(\|R\|\log\|R\| + \|S\|\log\|S\|)$ | $\mathcal{O}(1)$ | Highly efficient disk streaming merge | Both inputs already sorted or range join ($<, \le$) |

### Why Relational Hash Joins over Nested Loops in Big Data?
When joining two tables of $10^7$ rows each:
- A Nested Loop Join performs $(10^7)^2 = 10^{14}$ comparisons. At $10^9$ ops/sec, this requires $100,000\ \text{seconds} \approx 27.7\ \text{hours}$.
- An in-memory Hash Join builds a hash table in $10^7$ steps and probes it in $10^7$ steps. Total: $2 \times 10^7$ operations, completing in $0.02\ \text{seconds}$.
Understanding the complexity difference ($\mathcal{O}(N^2)$ vs $\mathcal{O}(N)$) is why query optimizers rely on selectivity math to guarantee Hash Joins for large relations.

---

## Architecture & System Integration

The interaction between declarative SQL, relational algebra optimization trees, and execution engines is mapped below:

```mermaid
graph TD
    A[Declarative SQL Query] --> B[SQL Parser: Abstract Syntax Tree AST]
    B --> C[Catalog & Type Resolver: Schema Validation]
    C --> D[Initial Relational Algebra Logical Plan]
    D --> E[Rule-Based Optimizer RBO: Predicate Pushdown / Projections]
    E --> F[Cost-Based Optimizer CBO: Statistics / Cardinality Estimation]
    F --> G[Physical Execution Plan: Hash Join / Index Scan]
    G --> H[Execution Engine: Vectorized Volcano Pipeline / LLVM Codegen]
```

### Data Pipeline Integration
In modern AI infrastructure, SQL feature transformations execute directly inside lakehouses (Databricks Photon, Trino, ClickHouse). Feature stores leverage relational completeness to compile declarative YAML feature definitions into optimized SQL ASTs, orchestrating multi-table joins and analytical window partitions without human code intervention.

---

## Concrete Python Implementation: 3VL & Cardinality Simulation

The following complete Python program implements:
1. A rigorous Three-Valued Logic (3VL) Boolean engine verifying the `NOT IN (NULL)` trap.
2. An equijoin selectivity and cardinality estimator verifying uniform distribution bounds.
3. A Monotonic Deque sliding window maximum engine running in strictly $\mathcal{O}(N)$ amortized time.

```python
import numpy as np
from collections import deque
from typing import List, Optional, Any, Tuple

# ==============================================================================
# 1. THREE-VALUED LOGIC (3VL) ENGINE
# ==============================================================================
class ThreeValuedLogic:
    """
    Implements Kleene Three-Valued Logic lattice:
    TRUE = 1.0, UNKNOWN = 0.5, FALSE = 0.0
    """
    TRUE = 1.0
    UNKNOWN = 0.5
    FALSE = 0.0

    @staticmethod
    def land(a: float, b: float) -> float:
        """Logical AND: meet operator min(a, b)"""
        return min(a, b)

    @staticmethod
    def lor(a: float, b: float) -> float:
        """Logical OR: join operator max(a, b)"""
        return max(a, b)

    @staticmethod
    def lnot(a: float) -> float:
        """Logical NOT: 1 - a"""
        return 1.0 - a

    @staticmethod
    def equals(val1: Optional[Any], val2: Optional[Any]) -> float:
        """SQL equality operator '=' considering NULL"""
        if val1 is None or val2 is None:
            return ThreeValuedLogic.UNKNOWN
        return ThreeValuedLogic.TRUE if val1 == val2 else ThreeValuedLogic.FALSE

    @staticmethod
    def not_equals(val1: Optional[Any], val2: Optional[Any]) -> float:
        return ThreeValuedLogic.lnot(ThreeValuedLogic.equals(val1, val2))

def verify_not_in_null_trap():
    print("=== 1. Three-Valued Logic (3VL) NOT IN (NULL) Trap Verification ===")
    candidate_id = 42
    # Set containing a NULL value
    subquery_results = [10, 20, None, 40]
    
    # Evaluate 'candidate_id NOT IN (subquery_results)'
    # Algebraically equivalent to: AND(candidate_id != x for x in subquery_results)
    accumulated_truth = ThreeValuedLogic.TRUE
    for item in subquery_results:
        term_truth = ThreeValuedLogic.not_equals(candidate_id, item)
        accumulated_truth = ThreeValuedLogic.land(accumulated_truth, term_truth)
        
    print(f"Candidate ID: {candidate_id}")
    print(f"Subquery Set: {subquery_results}")
    print(f"Final 3VL Predicate Truth Value: {accumulated_truth} (0.5 = UNKNOWN)")
    print(f"Passed WHERE Filter (Must be 1.0 TRUE): {accumulated_truth == ThreeValuedLogic.TRUE}")
    assert accumulated_truth == ThreeValuedLogic.UNKNOWN, "3VL trap failed to yield UNKNOWN!"

# ==============================================================================
# 2. JOIN SELECTIVITY & CARDINALITY ESTIMATOR
# ==============================================================================
def estimate_join_cardinality(
    n_R: int, distinct_R: int, 
    n_S: int, distinct_S: int
) -> Tuple[float, float]:
    """
    Estimates join selectivity and expected output row count.
    """
    selectivity = 1.0 / max(distinct_R, distinct_S)
    expected_rows = (n_R * n_S) * selectivity
    return selectivity, expected_rows

def test_join_estimation():
    print("\n=== 2. Join Cardinality Estimation ===")
    n_users = 100_000
    v_users = 100_000  # Primary key (unique)
    
    n_orders = 1_000_000
    v_orders = 50_000  # 50,000 distinct users placed orders
    
    sel, exp_rows = estimate_join_cardinality(n_users, v_users, n_orders, v_orders)
    print(f"Users Table Size:   {n_users:,} (Distinct IDs: {v_users:,})")
    print(f"Orders Table Size:  {n_orders:,} (Distinct IDs: {v_orders:,})")
    print(f"Join Selectivity:   {sel:.8f}")
    print(f"Expected Join Rows: {exp_rows:,.0f} (Exactly matches Orders table size!)")

# ==============================================================================
# 3. MONOTONIC DEQUE SLIDING WINDOW MAXIMUM
# ==============================================================================
def sliding_window_max_monotonic(nums: List[float], k: int) -> List[float]:
    """
    Computes sliding window maximum in O(N) amortized time using a monotonic deque.
    """
    q: deque = deque() # Stores indices of useful elements in decreasing order
    results = []
    
    for i in range(len(nums)):
        # 1. Remove indices outside current window [i - k + 1, i]
        if q and q[0] <= i - k:
            q.popleft()
            
        # 2. Maintain decreasing order: pop elements smaller than current
        while q and nums[q[-1]] <= nums[i]:
            q.pop()
            
        q.append(i)
        
        # 3. Record maximum once the first full window is formed
        if i >= k - 1:
            results.append(nums[q[0]])
            
    return results

def test_window_maximum():
    print("\n=== 3. Monotonic Deque Sliding Window O(N) Benchmark ===")
    data = [1.3, 3.1, -1.0, -3.2, 5.5, 3.6, 6.7, 7.0]
    window = 3
    maxima = sliding_window_max_monotonic(data, window)
    print(f"Data:           {data}")
    print(f"Window Size:    {window}")
    print(f"Sliding Maxima: {maxima}")
    assert maxima == [3.1, 3.1, 5.5, 5.5, 6.7, 7.0], "Window maximum mismatch!"

# ==============================================================================
# MAIN EXECUTION
# ==============================================================================
if __name__ == "__main__":
    verify_not_in_null_trap()
    test_join_estimation()
    test_window_maximum()
```

---

## Production Edge Cases & Numerical Traps

1. **`NULL` Inequality in `JOIN` Conditions:** In SQL, `ON a.key = b.key` excludes rows where `key IS NULL` on both sides because `(NULL = NULL)` evaluates to `UNKNOWN`. In customer churn modeling, joining unauthenticated sessions where `user_id IS NULL` drops all guest interactions. Use `ON a.key IS NOT DISTINCT FROM b.key` or coalesce defaults.
2. **Correlated Subquery O(N^2) Thrashing:** Writing `SELECT * FROM sales s WHERE amount > (SELECT AVG(amount) FROM sales WHERE region = s.region)` forces row-by-row re-execution of the inner query if unoptimized. Rewriting as an analytical window function (`AVG(amount) OVER (PARTITION BY region)`) cuts execution from $\mathcal{O}(N^2)$ to $\mathcal{O}(N \log N)$.
3. **Data Skew Hash Bucketing Spills:** When performing a distributed Hash Join in Spark or PostgreSQL, if $90\%$ of rows have the same foreign key (e.g., `user_id = 0` for guest checkouts), all those rows hash to a single worker partition. That worker crashes with an out-of-memory error while all other cores remain idle. Mitigate with key salting.
