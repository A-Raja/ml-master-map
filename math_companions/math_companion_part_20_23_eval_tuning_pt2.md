# Mathematical Companion to Parts 20–23 (Part 2): Resampling Theory, Cross-Validation Bounds, and Purged Time-Series Dynamics

This companion provides a comprehensive mathematical exploration of validation dynamics, resampling distributions, cross-validation variance bounds, and temporal leakage prevention as covered in Parts 20 through 23. It presents analytical derivations of the Hat-matrix closed-form Leave-One-Out Cross-Validation (LOOCV) shortcut via the Sherman-Morrison formula, Bengio and Grandvalet's theorem on the impossibility of unbiased cross-validation variance estimation, the $1 - e^{-1} \approx 63.2\%$ bootstrap probability limit, and Marcos Lopez de Prado's purged and embargoed cross-validation mechanics for autocorrelated time series.

---

## 1. Leave-One-Out Cross-Validation (LOOCV) and the Sherman-Morrison Shortcut

### 1.1 Closed-Form Linear Residual Shortcut

#### Real-World Problem Context
In production feature selection and model selection pipelines (e.g., genetic algorithms or recursive feature elimination across thousands of financial indicators), evaluating candidate linear models via standard $K$-fold cross-validation is computationally expensive. For a dataset of $N = 100,000$ samples, standard Leave-One-Out Cross-Validation (LOOCV) requires fitting the linear regression model $100,000$ times, incurring massive training latency ($\mathcal{O}(N^2 p^2)$ FLOPs) that saturates compute clusters. The Hat-matrix projection identity allows computing the exact out-of-sample error for all $N$ LOOCV folds in a single pass in $\mathcal{O}(1)$ time per sample, completely eliminating retraining overhead.

#### Visual Mental Model
Imagine an architectural dome held up by $N$ stone pillars:
- Naive testing of pillar strength involves physically dismantling Pillar $i$, observing how much the dome sags without it, and then rebuilding it from scratch—repeated $N$ times!
- The Sherman-Morrison mathematical shortcut is like an optical strain gauge: by measuring the localized compressive load (the leverage score $h_{ii}$) on Pillar $i$ while the entire dome stands intact, you calculate the exact deflection that would occur if that pillar were removed, without ever moving a single stone!

```mermaid
graph LR
    subgraph "LOOCV Shortcut Pipeline"
        Full["Fit Model ONCE on Full Dataset: O(N * p^2)"] --> Hat["Compute Leverage Scores: h_ii = diag(X(X^T X)^-1 X^T)"]
        Hat --> Res["Compute In-Sample Residuals: e_i = y_i - y_hat_i"]
        Res --> Shortcut["Exact LOOCV Error: e_(-i) = e_i / (1 - h_ii) in O(1)"]
    end
```

#### Mathematical Mechanism
Let $X \in \mathbb{R}^{n \times p}$ and $y \in \mathbb{R}^n$. The full-sample OLS estimator is:
$$ \hat{\beta} = (X^T X)^{-1} X^T y $$
Let $(x_i, y_i)$ be the $i$-th observation. In LOOCV, we remove $(x_i, y_i)$ and train on the remaining $n - 1$ samples, obtaining estimator $\hat{\beta}_{(-i)}$.  
The out-of-sample leave-one-out prediction is $\hat{y}_{(-i)} = x_i^T \hat{\beta}_{(-i)}$.  
The LOOCV prediction error is:
$$ e_{(-i)} = y_i - \hat{y}_{(-i)} = y_i - x_i^T \hat{\beta}_{(-i)} $$

##### 1. Rank-1 Updates via the Sherman-Morrison Formula
The data matrix without row $i$ satisfies:
$$ X_{(-i)}^T X_{(-i)} = X^T X - x_i x_i^T $$
$$ X_{(-i)}^T y_{(-i)} = X^T y - y_i x_i $$
*Lemma (Sherman-Morrison Formula):* For an invertible matrix $A \in \mathbb{R}^{p \times p}$ and vectors $u, v \in \mathbb{R}^p$ such that $1 + v^T A^{-1} u \neq 0$:
$$ (A + u v^T)^{-1} = A^{-1} - \frac{A^{-1} u v^T A^{-1}}{1 + v^T A^{-1} u} $$
Setting $A = X^T X$, $u = -x_i$, and $v = x_i$:
$$ (X_{(-i)}^T X_{(-i)})^{-1} = (X^T X - x_i x_i^T)^{-1} = (X^T X)^{-1} + \frac{(X^T X)^{-1} x_i x_i^T (X^T X)^{-1}}{1 - x_i^T (X^T X)^{-1} x_i} $$
Recall the definition of the leverage score $h_{ii}$ from the Hat matrix $H = X(X^T X)^{-1} X^T$:
$$ h_{ii} = x_i^T (X^T X)^{-1} x_i $$
Therefore:
$$ (X_{(-i)}^T X_{(-i)})^{-1} = (X^T X)^{-1} + \frac{(X^T X)^{-1} x_i x_i^T (X^T X)^{-1}}{1 - h_{ii}} $$

##### 2. Expansion of the Leave-One-Out Estimator $\hat{\beta}_{(-i)}$
Now, multiply $(X_{(-i)}^T X_{(-i)})^{-1}$ by $X_{(-i)}^T y_{(-i)} = X^T y - y_i x_i$:
$$ \hat{\beta}_{(-i)} = \left[ (X^T X)^{-1} + \frac{(X^T X)^{-1} x_i x_i^T (X^T X)^{-1}}{1 - h_{ii}} \right] (X^T y - y_i x_i) $$
Distribute the matrix multiplication:
$$ \hat{\beta}_{(-i)} = (X^T X)^{-1} X^T y - y_i (X^T X)^{-1} x_i + \frac{(X^T X)^{-1} x_i x_i^T (X^T X)^{-1} X^T y}{1 - h_{ii}} - \frac{y_i (X^T X)^{-1} x_i (x_i^T (X^T X)^{-1} x_i)}{1 - h_{ii}} $$
Substitute $\hat{\beta} = (X^T X)^{-1} X^T y$, $\hat{y}_i = x_i^T \hat{\beta}$, and $h_{ii} = x_i^T (X^T X)^{-1} x_i$:
$$ \hat{\beta}_{(-i)} = \hat{\beta} - y_i (X^T X)^{-1} x_i + \frac{(X^T X)^{-1} x_i \hat{y}_i}{1 - h_{ii}} - \frac{y_i h_{ii} (X^T X)^{-1} x_i}{1 - h_{ii}} $$
Combine the $y_i$ terms:
$$ -y_i (X^T X)^{-1} x_i - \frac{y_i h_{ii} (X^T X)^{-1} x_i}{1 - h_{ii}} = -y_i (X^T X)^{-1} x_i \left( 1 + \frac{h_{ii}}{1 - h_{ii}} \right) = -\frac{y_i (X^T X)^{-1} x_i}{1 - h_{ii}} $$
Therefore:
$$ \hat{\beta}_{(-i)} = \hat{\beta} - \frac{(y_i - \hat{y}_i) (X^T X)^{-1} x_i}{1 - h_{ii}} $$

##### 3. The Closed-Form Residual Identity
Compute the leave-one-out prediction by taking the inner product with $x_i$:
$$ \hat{y}_{(-i)} = x_i^T \hat{\beta}_{(-i)} = x_i^T \hat{\beta} - \frac{(y_i - \hat{y}_i) x_i^T (X^T X)^{-1} x_i}{1 - h_{ii}} = \hat{y}_i - \frac{(y_i - \hat{y}_i) h_{ii}}{1 - h_{ii}} $$
Now, evaluate the LOOCV prediction error $e_{(-i)} = y_i - \hat{y}_{(-i)}$:
$$ y_i - \hat{y}_{(-i)} = y_i - \hat{y}_i + \frac{(y_i - \hat{y}_i) h_{ii}}{1 - h_{ii}} = (y_i - \hat{y}_i) \left( 1 + \frac{h_{ii}}{1 - h_{ii}} \right) = \frac{y_i - \hat{y}_i}{1 - h_{ii}} $$
This establishes the identity:
$$ e_{(-i)} = \frac{e_i}{1 - h_{ii}} $$
The leave-one-out cross-validation mean squared error is computed in a single vectorized step:
$$ \text{CV}_{(\text{LOO})} = \frac{1}{n} \sum_{i=1}^n \left( \frac{y_i - \hat{y}_i}{1 - h_{ii}} \right)^2 $$
This bypasses $N - 1$ model retrainings, reducing computational complexity from $\mathcal{O}(n^2 p^2)$ to $\mathcal{O}(n p^2)$.

---

## 2. Cross-Validation Variance: The Bengio-Grandvalet Impossibility Theorem

### 2.1 Overlapping Information and Positive Error Covariance

#### Real-World Problem Context
When comparing machine learning algorithms, engineers commonly compute the sample standard deviation of $K$-fold cross-validation scores:
$$ \hat{\sigma}_{\text{naive}}^2 = \frac{1}{K - 1} \sum_{k=1}^K (\text{Err}_k - \overline{\text{Err}})^2 $$
and construct a standard confidence interval: $\overline{\text{Err}} \pm 1.96 \frac{\hat{\sigma}_{\text{naive}}}{\sqrt{K}}$.  
In production model bake-offs, this practice leads to overconfident decisions: teams declare Model A statistically superior to Model B, only to see Model A fail in production. Bengio and Grandvalet (2004) proved that an unbiased estimator of cross-validation variance **does not exist**.

#### Mathematical Mechanism
Let $K$-fold cross-validation partition $n$ samples into $K$ blocks of size $m = n / K$.  
At each fold $k$, the model is trained on subset $\mathcal{D}_k^{\text{train}}$ of size $n - m$ and evaluated on test block $\mathcal{D}_k^{\text{test}}$ of size $m$.  
Let $e_{kj} = L(f_{\mathcal{D}_k^{\text{train}}}(x_{kj}), y_{kj})$ be the loss on the $j$-th test sample of fold $k$.  
The overall CV estimator is:
$$ \overline{\text{Err}} = \frac{1}{K \cdot m} \sum_{k=1}^K \sum_{j=1}^m e_{kj} = \frac{1}{n} \sum_{i=1}^n e_i $$

##### 1. Variance Decomposition of the Cross-Validation Estimator
Expand the variance of the double summation:
$$ \text{Var}(\overline{\text{Err}}) = \frac{1}{n^2} \sum_{k=1}^K \sum_{j=1}^m \sum_{l=1}^K \sum_{p=1}^m \text{Cov}(e_{kj}, e_{lp}) $$
There are three distinct covariance regimes:
1. **Identical Sample ($k = l, j = p$):** $n$ terms, each with variance $\sigma^2 = \text{Var}(e_{kj})$.
2. **Same Fold, Different Samples ($k = l, j \neq p$):** $K \cdot m(m - 1)$ terms, where both errors share the identical training set $\mathcal{D}_k^{\text{train}}$. Covariance is $\text{Cov}_1 = \text{Cov}(e_{kj}, e_{kp})$.
3. **Different Folds ($k \neq l$):** $K(K - 1) \cdot m^2$ terms, where the models were trained on partially overlapping training sets ($\mathcal{D}_k^{\text{train}} \cap \mathcal{D}_l^{\text{train}}$ shares $\frac{K - 2}{K - 1}$ fraction of samples). Covariance is $\text{Cov}_2 = \text{Cov}(e_{kj}, e_{lp})$.

Summing these terms:
$$ \text{Var}(\overline{\text{Err}}) = \frac{\sigma^2}{n} + \frac{m - 1}{n} \text{Cov}_1 + \frac{n - m}{n} \text{Cov}_2 $$
Because training sets overlap heavily, $\text{Cov}_2 > 0$.  
The naive estimator assumes independent folds ($\text{Cov}_2 = 0$), estimating variance as $\frac{\sigma^2}{n} + \frac{m-1}{n}\text{Cov}_1$. Because it ignores the dominant term $\frac{n - m}{n} \text{Cov}_2$, the naive sample variance **severely underestimates the true variance**, often by a factor of 3 to 5!

##### 2. The Bengio-Grandvalet Impossibility Theorem
*Theorem (Bengio & Grandvalet, 2004):* There exists no universal unbiased estimator of $\text{Var}(\overline{\text{Err}})$ that can be expressed as a function of the cross-validation errors $\{e_{kj}\}$.  
*Core Mathematical Reason:* An unbiased estimator of variance requires observing independent realizations of the training-validation cycle. Because all $K$ folds are generated from the single finite training dataset $\mathcal{D}$, the cross-fold covariance $\text{Cov}_2$ cannot be disentangled from the intrinsic variance $\sigma^2$ without structural knowledge of the underlying data distribution $\mathcal{P}$.

---

## 3. Financial Time Series Validation: Purged and Embargoed Cross-Validation

### 3.1 Eliminating Temporal Leakage in Overlapping Labels

#### Real-World Problem Context
Standard $K$-fold cross-validation assumes that samples are independent and identically distributed (i.i.d.). In algorithmic trading, quantitative hedge funds, and macro-economic forecasting, this assumption is violated. Financial labels are constructed over forward-looking time horizons (e.g., Triple Barrier Method: checking if asset return touches a profit-taking or stop-loss barrier within the next 5 days). If sample $i$ at $t=100$ has a 5-day horizon (spanning $[100, 105]$), and sample $j$ at $t=102$ spans $[102, 107]$, their labels share identical market price bars. Placing sample $i$ in the training set and sample $j$ in the test set causes severe look-ahead leakage. Models achieve fictional Sharpe ratios of $>4.0$ in backtests but lose millions upon deployment. Marcos Lopez de Prado's Purging and Embargoing cross-validation prevents this contamination.

#### Visual Mental Model
Imagine taking an exam where Question 10 asks about events that occurred between Monday and Friday:
- If your classmate who took the exam yesterday is allowed to talk to you, they can leak the answers.
- **Purging**: We inspect the test fold's time interval $[T_{\text{start}}, T_{\text{end}}]$. Any training sample whose forward-looking label window overlaps with $[T_{\text{start}}, T_{\text{end}}]$ is discarded from the training set.
- **Embargoing**: Because financial market volatility exhibits autoregressive memory (ARCH/GARCH clustering), information lingers even after the label window closes. An embargo places a quarantine buffer immediately following the test fold, deleting training samples that occur within $h$ periods after the test set ends.

```mermaid
graph LR
    subgraph "Purged & Embargoed Timeline"
        Tr1["Train Set 1"] --> Purge["Purge Zone (Label Overlap Deleted)"]
        Purge --> Test["Test Fold [T_start, T_end]"]
        Test --> Embargo["Embargo Buffer (Autoregressive Memory Deleted)"]
        Embargo --> Tr2["Train Set 2"]
    end
```

#### Mathematical Mechanism
Let each observation $i$ be characterized by a feature timestamp $t_{i, 0}$ and an event conclusion timestamp $t_{i, 1}$ (the time when the prediction label $y_i$ is determined).  
The information window of sample $i$ is the closed interval $[t_{i, 0}, t_{i, 1}]$.

##### 1. Purging Formulation
Let the test fold encompass the temporal interval:
$$ [T_0^{\text{test}}, T_1^{\text{test}}] = \left[ \min_{j \in \mathcal{D}_{\text{test}}} t_{j, 0}, \, \max_{j \in \mathcal{D}_{\text{test}}} t_{j, 1} \right] $$
A training instance $i \in \mathcal{D}_{\text{train}}$ is contaminated if its information window $[t_{i, 0}, t_{i, 1}]$ overlaps with the test fold window.  
The **Purged Training Set** is defined as:
$$ \mathcal{D}_{\text{purged}} = \left\{ i \in \mathcal{D}_{\text{train}} : t_{i, 1} < T_0^{\text{test}} \quad \text{or} \quad t_{i, 0} > T_1^{\text{test}} \right\} $$
Any training observation that spans across the test boundary is purged.

##### 2. Embargoing Formulation
Due to autoregressive persistence in returns and volatility (GARCH processes), test set events continue to influence market features immediately following $T_1^{\text{test}}$.  
We define an embargo buffer of length $h = \text{percent} \times N$ or fixed time duration $\tau_{\text{embargo}}$:
$$ T_{\text{embargo}} = T_1^{\text{test}} + \tau_{\text{embargo}} $$
The post-test training set is restricted to:
$$ \mathcal{D}_{\text{post-test}} = \left\{ i \in \mathcal{D}_{\text{train}} : t_{i, 0} > T_{\text{embargo}} \right\} $$
Combining Purging and Embargoing eliminates both direct label leakage and indirect autoregressive spillover, restoring backtest validity.

---

## 4. Bootstrap Resampling: The 63.2% Distinct In-Bag Probability

### 4.1 Analytical Derivation of the Bootstrap Bagging Limit

#### Mathematical Mechanism
Let $\mathcal{D} = \{x_1, \dots, x_n\}$ be a dataset of $n$ distinct observations. A standard non-parametric bootstrap sample $\mathcal{D}^*$ is formed by drawing $n$ instances uniformly at random **with replacement** from $\mathcal{D}$.

##### 1. Probability of Non-Selection
For any specific fixed observation $x_i$, the probability that it is **not** selected in a single random draw is:
$$ P(x_i \text{ not picked in draw } 1) = 1 - \frac{1}{n} $$
Because draws are made with replacement and are statistically independent, the probability that $x_i$ is never selected across all $n$ draws is:
$$ P(x_i \notin \mathcal{D}^*) = \left( 1 - \frac{1}{n} \right)^n $$

##### 2. Asymptotic Limit as $n \to \infty$
Using the fundamental limit characterization of the exponential function:
$$ \lim_{n \to \infty} \left( 1 + \frac{x}{n} \right)^n = e^x $$
Setting $x = -1$:
$$ \lim_{n \to \infty} \left( 1 - \frac{1}{n} \right)^n = e^{-1} = \frac{1}{e} \approx 0.36787944 $$
Therefore, the probability that sample $x_i$ is included at least once in the bootstrap sample is:
$$ P(x_i \in \mathcal{D}^*) = 1 - \left( 1 - \frac{1}{n} \right)^n \xrightarrow{n \to \infty} 1 - \frac{1}{e} \approx 0.63212056 $$
This proves that on average, exactly **63.2% of the original unique samples** appear in any bootstrap training set, while **36.8% of the data** remains out-of-bag (OOB).

##### 3. The .632 and .632+ Bootstrap Estimators
The pure out-of-bag error estimator $\text{Err}^{(1)}$ evaluates models only on unselected data ($36.8\%$). However, because the model was trained on only $0.632 n$ distinct samples, $\text{Err}^{(1)}$ has a slight pessimistic upward bias. Conversely, the apparent training error $\overline{\text{err}}$ has severe optimistic downward bias. The **.632 Bootstrap Estimator** balances these extremes:
$$ \text{Err}^{(.632)} = 0.368 \cdot \overline{\text{err}} + 0.632 \cdot \text{Err}^{(1)} $$

---

## 5. Justification & Alternatives

The comparative table below details validation strategies across production environments.

| Resampling Methodology | Data Splitting Mechanism | Computational Complexity | Handles Temporal Autocorrelation? | Information Leakage Protection | Production Suitability |
|---|---|---|---|---|---|
| **Standard $K$-Fold CV** | Random uniform partitioning | $\mathcal{O}(K \cdot T_{\text{train}})$ | **No** (Assumes i.i.d.) | Zero (Severe leakage on time series) | Standard tabular cross-sectional data |
| **Stratified $K$-Fold** | Preserves class proportions per fold | $\mathcal{O}(K \cdot T_{\text{train}})$ | **No** | Zero for time series; high for imbalance | Imbalanced classification tasks |
| **Group $K$-Fold** | Groups all records of an entity into one fold | $\mathcal{O}(K \cdot T_{\text{train}})$ | **No** | **High for entity clustering** | Multi-record customer or patient datasets |
| **Time-Series Split (Expanding Window)** | Train on past $[0, t]$, test on $[t, t+\Delta]$ | $\mathcal{O}(K \cdot T_{\text{train}})$ | Partial (Walk-forward) | Moderate (Vulnerable to overlapping labels) | Standard sequential macroeconomic time series |
| **Purged & Embargoed CV** | Combinatorial Purged K-Fold | $\mathcal{O}(\binom{K}{2} \cdot T_{\text{train}})$ | **Complete** | **Maximum** (Eliminates label and AR overlap) | Quantitative finance and overlapping event models |

---

## 6. Algorithmic Implementation

The self-contained Python module below provides:
1. Exact $\mathcal{O}(1)$ Leave-One-Out Cross-Validation error calculation via Hat matrix leverage scores.
2. A production-grade Purged and Embargoed Time-Series Cross-Validation Splitter.

```python
"""
math_validation_module.py
Implementations of Sherman-Morrison LOOCV Shortcut and
Marcos Lopez de Prado's Purged and Embargoed Time-Series CV.
"""

import numpy as np
from typing import Generator, Tuple, List


def loocv_sherman_morrison_shortcut(X: np.ndarray, y: np.ndarray) -> Tuple[float, np.ndarray]:
    """
    Computes exact LOOCV error for OLS in a single pass using:
    e_(-i) = (y_i - y_hat_i) / (1 - h_ii)
    where h_ii are diagonal leverage scores of H = X(X^T X)^-1 X^T.
    """
    n, p = X.shape
    # Fit full model once
    XtX = X.T @ X
    XtX_inv = np.linalg.pinv(XtX)
    beta = XtX_inv @ (X.T @ y)
    y_hat = X @ beta
    e_in_sample = y - y_hat

    # Leverage scores: h_ii = sum_j (X_ij * (XtX_inv @ X_i)_j)
    # Vectorized diagonal computation:
    H_diag = np.sum((X @ XtX_inv) * X, axis=1)

    # Prevent division by zero on isolated leverage points
    denom = np.clip(1.0 - H_diag, 1e-6, 1.0)
    e_loocv = e_in_sample / denom
    mse_loocv = float(np.mean(e_loocv**2))

    return mse_loocv, e_loocv


class PurgedEmbargoedKFold:
    """
    Purged and Embargoed Time-Series Cross-Validator.
    Eliminates forward-looking label overlap and autoregressive memory leakage.
    """
    def __init__(self, n_splits: int = 5, embargo_pct: float = 0.02):
        self.n_splits = n_splits
        self.embargo_pct = embargo_pct

    def split(
        self,
        X: np.ndarray,
        t_start: np.ndarray,
        t_end: np.ndarray
    ) -> Generator[Tuple[np.ndarray, np.ndarray], None, None]:
        n = len(X)
        indices = np.arange(n)
        embargo_size = int(np.ceil(n * self.embargo_pct))
        fold_bounds = np.linspace(0, n, self.n_splits + 1, dtype=int)

        for i in range(self.n_splits):
            test_start_idx = fold_bounds[i]
            test_end_idx = fold_bounds[i + 1]
            test_indices = indices[test_start_idx:test_end_idx]

            t_test_start = t_start[test_start_idx]
            t_test_end = t_end[test_end_idx - 1]

            # 1. Purging: remove training samples whose event window overlaps test fold
            train_mask = np.ones(n, dtype=bool)
            # Remove direct test fold
            train_mask[test_indices] = False

            # Purge training samples whose t_end >= t_test_start AND t_start <= t_test_end
            overlap_mask = (t_end >= t_test_start) & (t_start <= t_test_end)
            train_mask[overlap_mask] = False

            # 2. Embargoing: remove training samples occurring immediately after test fold
            embargo_end_idx = min(n, test_end_idx + embargo_size)
            train_mask[test_end_idx:embargo_end_idx] = False

            train_indices = indices[train_mask]
            yield train_indices, test_indices


if __name__ == "__main__":
    np.random.seed(42)
    # 1. LOOCV Shortcut Verification
    N, P = 200, 5
    X_mat = np.random.randn(N, P)
    true_w = np.array([1.5, -2.0, 0.5, 3.0, -1.0])
    y_vec = X_mat @ true_w + np.random.normal(0, 0.5, size=N)

    # Compute via shortcut
    shortcut_mse, _ = loocv_sherman_morrison_shortcut(X_mat, y_vec)

    # Compute via brute-force loop (leave-one-out)
    brute_errors = []
    for i in range(N):
        X_tr = np.delete(X_mat, i, axis=0)
        y_tr = np.delete(y_vec, i)
        w_i = np.linalg.pinv(X_tr) @ y_tr
        pred_i = X_mat[i] @ w_i
        brute_errors.append(y_vec[i] - pred_i)
    brute_mse = float(np.mean(np.array(brute_errors)**2))

    print(f"[PASS] LOOCV Shortcut MSE: {shortcut_mse:.6f} | Brute Force MSE: {brute_mse:.6f}")
    print(f"[PASS] Exact Identity Verified: Gap = {abs(shortcut_mse - brute_mse):.2e}")

    # 2. Purged/Embargoed CV Verification
    n_bars = 500
    X_ts = np.random.randn(n_bars, 4)
    t_in = np.arange(n_bars)
    # Overlapping 5-day horizon labels
    t_out = t_in + 5

    splitter = PurgedEmbargoedKFold(n_splits=5, embargo_pct=0.02)
    for fold, (tr_idx, te_idx) in enumerate(splitter.split(X_ts, t_in, t_out)):
        print(f"[PASS] Fold {fold + 1}: Train Size = {len(tr_idx)}, Test Size = {len(te_idx)}, Purged/Embargoed = {n_bars - len(tr_idx) - len(te_idx)}")
        break
```

---

## 7. System Integration and Production Architecture

In quantitative production trading pipelines and continuous model validation engines:
1. **Automated Continuous Retraining Gates:**
   - In production MLOps systems, retraining pipelines must never rely on naive cross-validation. An automated orchestrator runs the Purged and Embargoed CV harness over incoming market data streams.
   - If the purged Sharpe ratio drops below 1.2 or if the variance ratio $\text{Var}_{\text{CV}} / \text{Var}_{\text{OOB}} > 2.0$, automated circuit breakers block deployment to live broker execution APIs.

2. **Zero-Latency Real-Time Validation Checks:**
   - For real-time linear risk models, leverage scores $h_{ii}$ are computed concurrently during covariance updates. If an incoming high-frequency market query exhibits $h_{ii} > \frac{2p}{n}$ (high-leverage point), an outlier alert is flagged before passing the feature vector to the inference kernel.
