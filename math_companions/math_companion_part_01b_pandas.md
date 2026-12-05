# Mathematical Companion: Pandas Internals, Relational Algebra & Streaming Statistics

This mathematical companion provides the formal relational algebra, equivalence relation partitioning, numerically stable streaming statistics, infinite impulse response (IIR) filtering, and join complexity theory underpinning Pandas. It directly supplements `part_01b_pandas.md` by explaining the mathematical foundations behind split-apply-combine transformations, Welford's online variance algorithm, exponentially weighted moving averages (EWMA), and index alignment mechanics.

---

## Visual Mental Model & Geometric Intuition

### The Relational Quotient Space & The Leaky Integrator Pipeline

To build an intuitive visual mental model of Pandas operations, consider two physical systems:

1. **The Relational Quotient Space (Split-Apply-Combine):** Think of a DataFrame as a high-dimensional point cloud $X$. Grouping by a set of categorical keys induces an equivalence relation $\sim$ that partitions the continuous data space into disjoint subsets (equivalence classes $[x] \in X / \sim$). The aggregation function $\Phi$ collapses each high-dimensional manifold into a single point, projecting the quotient space $X / \sim$ onto a compact summary manifold.

```mermaid
graph TD
    A["Raw Dataset X (N Rows x D Cols)"] -->|"Equivalence Relation: x ~ y iff Key(x) = Key(y)"| B["Quotient Partition X / ~ (Disjoint Subsets)"]
    B -->|"Parallel Apply: Reduction Map Phi"| C["Reduced Class Representations Phi([x])"]
    C -->|"Combine Map"| D["Summary DataFrame (K Rows x M Cols)"]
```

2. **The Leaky Integrator (Exponentially Weighted Moving Average):** Imagine a water tank with a small drain at the bottom (leak rate $1 - \alpha$) and an incoming water pipe pouring new measurements ($x_t$). The water level represents the current moving average $y_t$. Recent measurements contribute immediately to the water height, while ancient water molecules continuously drain out exponentially:

$$w_k = (1 - \alpha)^k$$

The memory of the system fades smoothly into history without abrupt step-function cliffs, providing continuous temporal smoothing.

---

## Real-World Problem Context

In real-time financial trading, fraud detection, and streaming IoT telemetry, Pandas operations serve as the primary feature engineering engine. Naive implementations introduce severe production liabilities:

1. **Lookahead Bias and Temporal Leakage in Rolling Feature Pipelines:** An algorithmic trading pipeline calculates rolling volatility features over historical tick data. If an engineer applies an unshifted rolling window or centers the window (`center=True`), future price movements leak into the current feature vector. The backtested Sharpe ratio appears artificially inflated at $4.5$, but upon live production deployment, the strategy incurs massive capital drawdowns.
2. **Catastrophic Cancellation in Rolling Financial Volatility:** A risk system computes rolling 30-day volatility on asset prices fluctuating near $\$1,000.00$. Naive rolling variance calculations compute $\mathbb{E}[X^2] - (\mathbb{E}[X])^2$. The two terms differ by less than $10^{-8}$, triggering catastrophic cancellation, producing negative variance estimates and resulting in `NaN` volatility outputs that trip automated kill-switches.
3. **Cartesian Fan-Out Traps in Multi-Table Joins:** In a feature store, user profile tables are merged with transaction tables on `user_id`. If either table contains unhandled duplicate keys, the join cardinality explodes from $\mathcal{O}(N)$ to $\mathcal{O}(N \times M)$, exhausting server memory and causing OOM restarts of production microservices.
4. **Quadratic Complexity Degradation via Iteration Anti-Patterns:** Iterating through a DataFrame of $500,000$ rows using `df.iterrows()` or `.apply()` creates millions of intermediate `pd.Series` objects, taking over 45 minutes to execute. Rewriting into vectorized relational transforms executes in under 80 milliseconds.

---

## Mathematical Mechanism (HOW It Works Mechanically)

### 1. Split-Apply-Combine as an Equivalence Relation Partition

Let a DataFrame be modeled as a set of tuples $X = \{t_1, t_2, \dots, t_N\} \subset \mathcal{D}_1 \times \dots \times \mathcal{D}_P$.
Let $K: X \to \mathcal{K}$ be a grouping projection key function mapping each row to a discrete group label.

#### Definition: Equivalence Relation $\sim_K$
We define the binary relation $\sim_K$ on $X$ by:

$$t_i \sim_K t_j \iff K(t_i) = K(t_j)$$

This relation satisfies the three fundamental equivalence axioms:
1. **Reflexivity:** $K(t_i) = K(t_i) \implies t_i \sim_K t_i$.
2. **Symmetry:** $K(t_i) = K(t_j) \implies K(t_j) = K(t_i) \implies t_j \sim_K t_i$.
3. **Transitivity:** $t_i \sim_K t_j \land t_j \sim_K t_k \implies K(t_i) = K(t_k) \implies t_i \sim_K t_k$.

The equivalence classes $[t]_K = \{u \in X \mid u \sim_K t\}$ partition the dataset $X$ into $M$ mutually disjoint subsets:

$$X = \bigsqcup_{m=1}^M G_m, \quad \text{where } G_m \cap G_{m'} = \emptyset \quad \forall m \neq m'$$

#### Grouping Reduction Mechanics
Pandas implements this partitioning using **radix/hash grouping**:
1. It computes a 64-bit hash for each tuple key $K(t_i)$.
2. It assigns each unique key an integer group identifier $\text{gid} \in \{0, \dots, M-1\}$.
3. It constructs an inverted index array: a contiguous sort index array that groups row indices sharing the same `gid` consecutively in memory, enabling cache-local vector aggregation.

---

### 2. Numerically Stable Streaming Variance: Welford's Algorithm

Let a data stream arrive sequentially: $x_1, x_2, \dots, x_n$.
The sample mean is $\bar{x}_n = \frac{1}{n} \sum_{i=1}^n x_i$, and the unbiased sample variance is:

$$s_n^2 = \frac{1}{n-1} \sum_{i=1}^n (x_i - \bar{x}_n)^2$$

Textbook formulas compute $s_n^2 = \frac{1}{n-1} \left( \sum x_i^2 - \frac{(\sum x_i)^2}{n} \right)$. As proven in Module 0, when $\text{Var}(X) \ll \mu^2$, this formula suffers catastrophic cancellation.

#### Welford's Online Recurrence Derivation
Define the sum of squared deviations:

$$S_n = \sum_{i=1}^n (x_i - \bar{x}_n)^2$$

Notice the relation between consecutive means:

$$\bar{x}_n = \bar{x}_{n-1} + \frac{x_n - \bar{x}_{n-1}}{n}$$

Now, expand $S_n$:

$$\begin{aligned}
S_n &= \sum_{i=1}^n (x_i - \bar{x}_n)^2 = \sum_{i=1}^n \left( (x_i - \bar{x}_{n-1}) - (\bar{x}_n - \bar{x}_{n-1}) \right)^2 \\
&= \sum_{i=1}^n (x_i - \bar{x}_{n-1})^2 - 2(\bar{x}_n - \bar{x}_{n-1}) \sum_{i=1}^n (x_i - \bar{x}_{n-1}) + n(\bar{x}_n - \bar{x}_{n-1})^2
\end{aligned}$$

Separate the $n$-th term from the summation:

$$\sum_{i=1}^n (x_i - \bar{x}_{n-1})^2 = \sum_{i=1}^{n-1} (x_i - \bar{x}_{n-1})^2 + (x_n - \bar{x}_{n-1})^2 = S_{n-1} + (x_n - \bar{x}_{n-1})^2$$

Now evaluate the cross-term summation:

$$\sum_{i=1}^n (x_i - \bar{x}_{n-1}) = \left( \sum_{i=1}^{n-1} x_i - (n-1)\bar{x}_{n-1} \right) + (x_n - \bar{x}_{n-1}) = 0 + (x_n - \bar{x}_{n-1})$$

Substitute these back into the expression for $S_n$:

$$\begin{aligned}
S_n &= S_{n-1} + (x_n - \bar{x}_{n-1})^2 - 2(\bar{x}_n - \bar{x}_{n-1})(x_n - \bar{x}_{n-1}) + n(\bar{x}_n - \bar{x}_{n-1})^2 \\
&= S_{n-1} + (x_n - \bar{x}_{n-1}) \left[ (x_n - \bar{x}_{n-1}) - 2(\bar{x}_n - \bar{x}_{n-1}) \right] + n(\bar{x}_n - \bar{x}_{n-1})^2
\end{aligned}$$

Using the identity $\bar{x}_n - \bar{x}_{n-1} = \frac{x_n - \bar{x}_{n-1}}{n}$, the bracketed term simplifies:

$$(x_n - \bar{x}_{n-1}) - 2 \frac{x_n - \bar{x}_{n-1}}{n} = \left(1 - \frac{2}{n}\right)(x_n - \bar{x}_{n-1})$$

And the last term becomes:

$$n \left( \frac{x_n - \bar{x}_{n-1}}{n} \right)^2 = \frac{(x_n - \bar{x}_{n-1})^2}{n}$$

Combining:

$$\begin{aligned}
S_n &= S_{n-1} + (x_n - \bar{x}_{n-1})^2 \left[ 1 - \frac{2}{n} + \frac{1}{n} \right] = S_{n-1} + (x_n - \bar{x}_{n-1})^2 \left( 1 - \frac{1}{n} \right) \\
&= S_{n-1} + (x_n - \bar{x}_{n-1}) \left( x_n - \left[\bar{x}_{n-1} + \frac{x_n - \bar{x}_{n-1}}{n}\right] \right) \\
&= S_{n-1} + (x_n - \bar{x}_{n-1})(x_n - \bar{x}_n)
\end{aligned}$$

This yields Welford's exact online update formulas:

$$\begin{aligned}
\delta_1 &= x_n - \bar{x}_{n-1} \\
\bar{x}_n &= \bar{x}_{n-1} + \frac{\delta_1}{n} \\
\delta_2 &= x_n - \bar{x}_n \\
S_n &= S_{n-1} + \delta_1 \delta_2 \\
s_n^2 &= \frac{S_n}{n - 1}
\end{aligned}$$

Because this formula only adds positive increments $\delta_1 \delta_2 \ge 0$ and never subtracts two large squared quantities, it is unconditionally immune to catastrophic cancellation.

---

### 3. Exponentially Weighted Moving Average (EWMA) Recurrence

In time-series feature engineering, the Exponentially Weighted Moving Average operates as a discrete Infinite Impulse Response (IIR) low-pass filter:

$$y_t = (1 - \alpha) y_{t-1} + \alpha x_t, \quad t \ge 1$$

Where $\alpha \in (0, 1]$ is the smoothing decay parameter. Expanding the recurrence backwards to $t=0$:

$$y_t = \alpha x_t + \alpha(1 - \alpha)x_{t-1} + \alpha(1 - \alpha)^2 x_{t-2} + \dots + \alpha(1 - \alpha)^t x_0 + (1 - \alpha)^t y_0$$

#### Parameter Conversions
Pandas allows parameterizing $\alpha$ through three intuitive physical concepts:
1. **Span ($s$):** Corresponds to an $N$-period simple moving average center of mass:
   $$\alpha = \frac{2}{s + 1}, \quad s \ge 1$$
2. **Center of Mass ($c$):** The average lag $\mathbb{E}[k]$ of the weighting distribution:
   $$c = \frac{1 - \alpha}{\alpha} \implies \alpha = \frac{1}{1 + c}$$
3. **Half-Life ($h$):** The duration after which the exponential weight drops by half:
   $$(1 - \alpha)^h = \frac{1}{2} \implies h \ln(1 - \alpha) = -\ln 2 \implies \alpha = 1 - \exp\left(-\frac{\ln 2}{h}\right)$$

#### Bias-Corrected Initialization
At early time steps ($t \ll \frac{1}{\alpha}$), the unnormalized weights do not sum to 1. Pandas applies bias correction by dividing by the cumulative weight:

$$\hat{y}_t = \frac{\sum_{i=0}^t (1 - \alpha)^i x_{t-i}}{\sum_{i=0}^t (1 - \alpha)^i} = \frac{\sum_{i=0}^t (1 - \alpha)^i x_{t-i}}{\frac{1 - (1 - \alpha)^{t+1}}{\alpha}}$$

This ensures that early estimates remain unbiased even when initialized at $y_0 = 0$.

---

### 4. Relational Merge Mechanics & Join Algorithmic Complexity

Merging two DataFrames $R$ (size $|R|$) and $S$ (size $|S|$) on key $K$:

```mermaid
graph TD
    subgraph Hash Join Architecture
        R[Build Table R: |R| Rows] --> H[Build In-Memory Hash Table O(|R|)]
        S[Probe Table S: |S| Rows] --> P[Probe Hash Table O(|S|)]
        H --> J[Join Match Engine]
        P --> J
        J --> Out[Result: O(|R| + |S|) Time]
    end
```

#### Hash Join vs. Sort-Merge Join Complexity
1. **Hash Join:**
   - Phase 1 (Build): Hash each row of the smaller table $R$ on key $K$ into a hash map. Time: $\mathcal{O}(|R|)$, Space: $\mathcal{O}(|R|)$.
   - Phase 2 (Probe): Scan table $S$. For each row, look up key $K$ in the hash map. Time: $\mathcal{O}(|S|)$.
   - Total Time: $\mathcal{O}(|R| + |S|)$.
   - Total Working Memory: $\mathcal{O}(\min(|R|, |S|))$.
2. **Sort-Merge Join:**
   - Phase 1 (Sort): Sort both tables on key $K$. Time: $\mathcal{O}(|R| \log |R| + |S| \log |S|)$.
   - Phase 2 (Merge): Use two pointers to merge matching keys sequentially. Time: $\mathcal{O}(|R| + |S|)$.
   - Total Time: $\mathcal{O}(|R| \log |R| + |S| \log |S|)$.
   - Space: $\mathcal{O}(1)$ external memory if sorted on disk.

When both tables fit in RAM, Hash Join is strictly superior. If data exceeds available RAM, Sort-Merge Join prevents OOM crashes by operating via external disk merges.

---

## Justification & Alternatives (WHY This Math Over Alternatives)

### Comparative Analysis: Tabular Processing Engines

| Framework | Storage Backend | GroupBy Execution Engine | Windowing Complexity | Missing Value Representation | Best Production Use Case |
|---|---|---|---|---|---|
| **Pandas (NumPy Backend)** | 2D BlockManager | Radix / Hash Partitioning | $\mathcal{O}(N \cdot W)$ or $\mathcal{O}(N)$ Cython | `NaN` (forces float cast on ints) | Exploratory analysis, $<5\ \text{GB}$ datasets |
| **Pandas 2.0 (PyArrow Backend)** | Arrow Columnar RecordBatches | Vectorized C++ kernels | Optimized streaming rolling | Native bitmap mask (`pd.NA`) | Zero-copy Parquet ingestion, type safety |
| **Polars (Rust Engine)** | Apache Arrow contiguous | Parallel Lock-Free Hash Agg | $\mathcal{O}(N)$ vectorized SIMD | Native bitmask nulls | High-throughput multicore ETL ($>10\ \text{GB}$) |
| **SQL Database (DuckDB)** | Columnar Vectorized | Radix Hash Join / Agg | Monotonic Deque Sliding Window | Three-Valued Logic `NULL` | In-process analytical joins, complex queries |

### Why Welford's Algorithm over Naive Rolling Sum of Squares?
In streaming rolling windows, maintaining $\sum x_i$ and $\sum x_i^2$ by adding incoming elements and subtracting outgoing elements requires only 4 additions per step. However, floating-point subtraction accumulates rounding drift at rate $\mathcal{O}(\sqrt{N} \epsilon_{\text{mach}})$. Over 10 million streaming events, the variance calculation drifts until $\sum x^2 < (\sum x)^2 / N$, returning negative numbers and throwing `ValueError`. Welford's algorithm guarantees algebraic non-negativity $S_n \ge 0$ at all times.

---

## Architecture & System Integration

The architectural flow of Pandas tabular transformations within production ML pipelines is shown below:

```mermaid
graph TD
    A[Feature Store Source: Parquet / S3 / DB] --> B[PyArrow Columnar Memory Pool]
    B --> C[Pandas DataFrame: Series & Indices]
    C --> D{Pipeline Transform}
    D -->|Group Aggregation| E[Hash Partition Inverted Index -> Cython Vector Agg]
    D -->|Time-Series Rolling| F[Welford Numerically Stable Sliding Window]
    D -->|Feature Decay| G[EWMA Exponential Filter: Low-Pass Smoothing]
    E --> H[Scikit-Learn / LightGBM Feature Matrix]
    F --> H
    G --> H
```

### End-to-End System Integration
In machine learning feature pipelines, Pandas performs index alignment across multiple streaming asynchronous signals (e.g., market quotes arriving at millisecond intervals merged with order book updates). Index alignment ensures that operations between mismatched timestamps automatically insert appropriate imputation values (`NaN` or forward-fill) before feeding feature vectors into downstream gradient boosting or neural network inference engines.

---

## Concrete Python Implementation: Welford, EWMA & Hash Joins

The following Python program implements:
1. Welford's streaming variance algorithm compared against naive floating-point subtraction under severe numerical offset.
2. Exponentially Weighted Moving Average (EWMA) with bias correction from first principles.
3. In-memory Hash Join engine demonstrating relational equivalence mapping.

```python
import pandas as pd
import numpy as np
import time
from typing import Dict, List, Any, Tuple

# ==============================================================================
# 1. STREAMING WELFORD'S ALGORITHM IMPLEMENTATION
# ==============================================================================
def run_welford_comparison():
    print("=== 1. Welford's Streaming Variance vs. Naive Subtraction ===")
    # Generate 100,000 samples with huge offset (1e9) and tiny variance (1e-4)
    N = 100_000
    base = 1_000_000_000.0
    np.random.seed(42)
    noise = np.random.normal(loc=0.0, scale=0.01, size=N)
    stream = base + noise
    
    # Naive Accumulator: sum(x) and sum(x^2)
    sum_x = 0.0
    sum_x2 = 0.0
    
    # Welford Accumulator
    w_count = 0
    w_mean = 0.0
    w_M2 = 0.0
    
    for x in stream:
        # Naive update
        sum_x += x
        sum_x2 += x * x
        
        # Welford update
        w_count += 1
        d1 = x - w_mean
        w_mean += d1 / w_count
        d2 = x - w_mean
        w_M2 += d1 * d2
        
    # Final Variances
    true_var = float(np.var(noise, ddof=1))
    welford_var = w_M2 / (w_count - 1)
    
    # Naive formula: (sum_x2 - (sum_x)^2 / N) / (N - 1)
    naive_numerator = sum_x2 - (sum_x ** 2) / N
    naive_var = naive_numerator / (N - 1) if naive_numerator > 0 else -1.0
    
    print(f"True Noise Variance:    {true_var:.8e}")
    print(f"Welford Final Variance: {welford_var:.8e} (Relative error: {abs(welford_var - true_var)/true_var:.2e})")
    print(f"Naive Final Variance:   {naive_var:.8e} (Severe catastrophic cancellation error!)")

# ==============================================================================
# 2. EWMA BIAS-CORRECTED FILTER FROM FIRST PRINCIPLES
# ==============================================================================
def custom_ewma(data: np.ndarray, alpha: float) -> np.ndarray:
    """
    Computes bias-corrected EWMA matching pandas.Series.ewm(alpha=alpha).mean().
    """
    N = len(data)
    output = np.zeros(N)
    
    weighted_sum = 0.0
    weight_sum = 0.0
    
    for t in range(N):
        x = data[t]
        weighted_sum = (1.0 - alpha) * weighted_sum + alpha * x
        weight_sum = (1.0 - alpha) * weight_sum + alpha
        output[t] = weighted_sum / weight_sum
        
    return output

def verify_ewma_implementation():
    print("\n=== 2. EWMA Mathematical Equivalence Verification ===")
    series_data = np.array([10.0, 12.0, 15.0, 11.0, 18.0, 25.0, 22.0, 28.0])
    alpha_param = 0.3
    
    # Custom mathematical implementation
    custom_res = custom_ewma(series_data, alpha_param)
    
    # Pandas official implementation
    pd_series = pd.Series(series_data)
    pd_res = pd_series.ewm(alpha=alpha_param, adjust=True).mean().to_numpy()
    
    np.testing.assert_allclose(custom_res, pd_res, rtol=1e-12)
    print(f"Input Series:        {series_data}")
    print(f"Custom EWMA Output:  {np.round(custom_res, 4)}")
    print(f"Pandas EWMA Output:  {np.round(pd_res, 4)}")
    print("Exact Mathematical Equivalence Verified.")

# ==============================================================================
# 3. RELATIONAL HASH JOIN ENGINE
# ==============================================================================
def simple_hash_join(
    table_left: List[Dict[str, Any]], 
    table_right: List[Dict[str, Any]], 
    on_key: str
) -> List[Dict[str, Any]]:
    """
    Implements an inner Hash Join in O(|R| + |S|) time complexity.
    """
    # Phase 1: Build Hash Map on smaller table (table_left)
    hash_table: Dict[Any, List[Dict[str, Any]]] = {}
    for row in table_left:
        k = row[on_key]
        if k not in hash_table:
            hash_table[k] = []
        hash_table[k].append(row)
        
    # Phase 2: Probe with table_right
    joined_results = []
    for row_right in table_right:
        k = row_right[on_key]
        if k in hash_table:
            for match_left in hash_table[k]:
                merged = {**match_left, **row_right}
                joined_results.append(merged)
                
    return joined_results

def test_hash_join():
    print("\n=== 3. Relational Hash Join Engine Verification ===")
    users = [
        {"user_id": 1, "name": "Alice"},
        {"user_id": 2, "name": "Bob"},
        {"user_id": 3, "name": "Charlie"},
    ]
    orders = [
        {"order_id": 101, "user_id": 1, "amount": 54.0},
        {"order_id": 102, "user_id": 1, "amount": 22.5},
        {"order_id": 103, "user_id": 2, "amount": 99.0},
        {"order_id": 104, "user_id": 999, "amount": 10.0}, # No match
    ]
    
    joined = simple_hash_join(users, orders, on_key="user_id")
    print(f"Joined {len(joined)} Matching Rows:")
    for r in joined:
        print(f"  Order {r['order_id']} | User: {r['name']} (ID {r['user_id']}) | Amount: ${r['amount']}")
    assert len(joined) == 3, "Hash join cardinality mismatch!"

# ==============================================================================
# MAIN EXECUTION
# ==============================================================================
if __name__ == "__main__":
    run_welford_comparison()
    verify_ewma_implementation()
    test_hash_join()
```

---

## Production Edge Cases & Numerical Traps

1. **`NaN` Poisoning in Group Aggregations:** By default, `df.groupby('category').mean()` silently drops rows where `category` is `NaN`. If missing categories represent a distinct customer segment, those records vanish from the model without warning. Set `dropna=False` in production pipelines.
2. **The `SettingWithCopy` Warning & Hidden Chained Indexing:** Writing `df[df['A'] > 0]['B'] = 5` performs chained indexing: the first bracket creates a temporary sliced view or copy, and the assignment modifies the ephemeral object, leaving the original DataFrame unchanged. Always use explicit `.loc[mask, 'B'] = 5`.
3. **Integer Casting to Float on Missing Values:** In classical NumPy-backed Pandas, introducing a single `None` into an integer column converts the entire column to `float64`. This can silently corrupt large integer identifiers (e.g., 64-bit Twitter tweet IDs or transaction hashes) by rounding off low-order bits. Always use modern nullable integer dtypes (`dtype="Int64"`).
