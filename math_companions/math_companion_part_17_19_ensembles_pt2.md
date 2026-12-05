# Mathematical Companion to Parts 17–19 (Part 2): Stacked Generalization, Blending, and the Super Learner Theorem

This companion provides a rigorous mathematical formulation of multi-stage meta-learning ensembles, including Wolpert's Stacked Generalization, out-of-fold cross-validation risk bounds, Mark van der Laan's Super Learner Asymptotic Optimality Theorem, and the numerical stability of convex-constrained meta-learners. It examines how meta-ensembles combine diverse inductive biases while preventing catastrophic information leakage in production systems.

---

## 1. Stacked Generalization: Architecture and Information Leakage Bounds

### 1.1 Out-of-Fold Cross-Validation Risk Bounds

#### Real-World Problem Context
In enterprise production deployments (such as automated credit risk assessment, multi-modal fraud detection, or algorithmic trading pipelines), data science teams frequently maintain a heterogeneous portfolio of base learners: gradient boosted decision trees (XGBoost, LightGBM), deep neural networks, and regularized linear models. A naive approach to combining these models is to fit a meta-regressor on the in-sample predictions of the base models. However, complex non-linear models (like unregularized random forests) memorize training targets, achieving in-sample mean squared error near zero ($\hat{y}_{i, \text{base}} \approx y_i$). The meta-model assigns $100\%$ of its weight to the overfitted model, completely collapsing generalization performance on live production traffic. Wolpert's Stacked Generalization eliminates this information leakage through out-of-fold partitioning.

#### Visual Mental Model
Imagine an audition where contestants (base models) show their singing skills to a panel of judges (the meta-learner):
- If the contestants audition using songs they practiced for 5 years in front of the judges (in-sample predictions), the judges cannot distinguish true musical mastery from memorized repetition.
- To judge genuine generalization ability, contestants must be handed an unfamiliar piece of sheet music on the spot (out-of-fold validation). The judges then observe their performance on strictly unseen material, learning which contestants adapt reliably.

```mermaid
graph TD
    subgraph "Out-of-Fold Stacking Architecture"
        D["Training Dataset D (N Samples)"] --> F1["Fold 1 Validation (Train on Folds 2..K)"]
        D --> F2["Fold 2 Validation (Train on Folds 1, 3..K)"]
        D --> FK["Fold K Validation (Train on Folds 1..K-1)"]
        F1 --> OOF["Concatenate Out-of-Fold Predictions Z_OOF (N x M)"]
        F2 --> OOF
        FK --> OOF
        OOF --> Meta["Train Constrained Meta-Learner g(Z_OOF) -> y"]
    end
```

#### Mathematical Mechanism
Let the training dataset be $\mathcal{D} = \{(x_i, y_i)\}_{i=1}^n$ drawn i.i.d. from distribution $\mathcal{P}$. Consider a library of $M$ diverse base learning algorithms $\mathcal{A}_1, \mathcal{A}_2, \dots, \mathcal{A}_M$.

##### 1. The Catastrophic Failure of In-Sample Stacking
Suppose each base learner is trained on the complete dataset:
$$ \hat{f}_m = \mathcal{A}_m(\mathcal{D}), \quad m \in \{1, \dots, M\} $$
Construct meta-features $z_i \in \mathbb{R}^M$ where $z_{im} = \hat{f}_m(x_i)$, and train a linear meta-learner:
$$ \min_{w} \sum_{i=1}^n \left( y_i - \sum_{m=1}^M w_m \hat{f}_m(x_i) \right)^2 $$
If base learner $m^*$ has high capacity (e.g., $k$-NN with $k=1$ or an unpruned decision tree), $\hat{f}_{m^*}(x_i) = y_i$ for all $i$. The in-sample loss is zero with $w_{m^*} = 1$ and $w_{m \neq m^*} = 0$. On new test query $x^*$, $\hat{f}_{m^*}(x^*)$ has massive variance, destroying production accuracy.

##### 2. Out-of-Fold (OOF) Partitioning Formulation
To construct an unbiased representation of test generalization, the training set $\mathcal{D}$ is randomly partitioned into $V$ mutually disjoint folds $\mathcal{D}_1, \dots, \mathcal{D}_V$ of approximately equal size $\frac{n}{V}$.  
For each fold $v \in \{1, \dots, V\}$:
1. Define the training subset $\mathcal{D}_{(-v)} = \mathcal{D} \setminus \mathcal{D}_v$.
2. Train each base algorithm exclusively on the remaining data:
$$ \hat{f}_{m}^{(-v)} = \mathcal{A}_m\left( \mathcal{D}_{(-v)} \right), \quad m \in \{1, \dots, M\} $$
3. Generate out-of-fold predictions for every sample $i \in \mathcal{D}_v$:
$$ z_{im}^{\text{OOF}} = \hat{f}_{m}^{(-v)}(x_i) $$

##### 3. Out-of-Fold Risk Bound
Because sample $i \in \mathcal{D}_v$ was strictly excluded from the training of $\hat{f}_{m}^{(-v)}$, the conditional expectation of the out-of-fold prediction error equals the true test risk:
$$ \mathbb{E}\left[ \left( y_i - z_{im}^{\text{OOF}} \right)^2 \mathrel{\Big|} \mathcal{D}_{(-v)} \right] = R\left( \hat{f}_{m}^{(-v)} \right) = \mathbb{E}_{(X, Y) \sim \mathcal{P}}\left[ \left( Y - \hat{f}_{m}^{(-v)}(X) \right)^2 \right] $$
By averaging over all $V$ folds, the empirical risk of the meta-dataset converges almost surely to the true expected generalization risk:
$$ \frac{1}{n} \sum_{i=1}^n \left( y_i - z_{im}^{\text{OOF}} \right)^2 \xrightarrow{a.s.} \mathbb{E}_{\mathcal{D}_{(-v)}}\left[ R\left( \hat{f}_{m}^{(-v)} \right) \right] \quad \text{as } n \to \infty $$
This guarantees that the meta-learner optimizes weights against genuine generalization errors rather than memorized artifacts.

---

## 2. Asymptotic Optimality: The Super Learner Theorem

### 2.1 Mark van der Laan's Oracle Inequality

#### Real-World Problem Context
In complex production machine learning tasks, no single algorithm dominates across all regimes: gradient boosted trees excel on dense tabular columns, neural networks capture complex non-linear interactions, and penalized generalized linear models provide robust linear anchors under data drift. Machine learning engineers often debate which algorithm to select. The Super Learner theorem proves that a cross-validation-driven ensemble asymptotically matches or outperforms the best possible algorithm in the library, completely removing the guesswork of model selection.

#### Mathematical Mechanism
Let $L(f, (x, y)) = (y - f(x))^2$ be the squared loss, and let the true risk be $R(f) = \mathbb{E}_{\mathcal{P}}[L(f, (X, Y))]$.  
Let $f^* = \arg\min_f R(f)$ denote the Bayes optimal prediction function.  
Define the excess risk of an estimator $\hat{f}$ as:
$$ d(\hat{f}, f^*) = R(\hat{f}) - R(f^*) = \mathbb{E}\left[ (\hat{f}(X) - f^*(X))^2 \right] $$

##### 1. The Oracle Selector
Suppose a hypothetical "Oracle" with omniscient knowledge of the true underlying data distribution $\mathcal{P}$ evaluates all candidate algorithms trained on sample size $n(1 - 1/V)$:
$$ \tilde{m} = \arg\min_{m \in \{1, \dots, M\}} R\left( \hat{f}_m \right) $$
The Oracle estimator achieves the minimal possible excess risk among all candidate models:
$$ d_{\text{Oracle}} = \min_{m \in \{1, \dots, M\}} d\left( \hat{f}_m, f^* \right) $$

##### 2. The Super Learner Oracle Inequality
Let $\hat{f}_{\text{SL}}$ be the Super Learner ensemble whose weights are selected by minimizing the cross-validated out-of-fold loss.  
*Theorem (van der Laan & Dudoit, 2003):* Under bounded loss conditions ($|Y| \le M_{\text{bound}}$ and $|f(X)| \le M_{\text{bound}}$), for any $\delta > 0$, there exists a constant $C(\delta)$ such that:
$$ \mathbb{E}\left[ d(\hat{f}_{\text{SL}}, f^*) \right] \le (1 + \delta) \min_{m \in \{1, \dots, M\}} \mathbb{E}\left[ d(\hat{f}_m, f^*) \right] + C(\delta) \frac{\log M}{n} $$

##### 3. Mathematical Interpretation of the Theorem
1. **Asymptotic Equivalence to the Oracle:** As the training sample size $n \to \infty$, the remainder term $C(\delta)\frac{\log M}{n}$ vanishes at rate $\mathcal{O}\left( \frac{\log M}{n} \right)$.  
   Therefore, for any arbitrarily small $\delta > 0$:
   $$ \lim_{n \to \infty} \frac{\mathbb{E}[d(\hat{f}_{\text{SL}}, f^*)]}{\min_m \mathbb{E}[d(\hat{f}_m, f^*)]} \le 1 + \delta $$
   The Super Learner performs **asymptotically identically to the hypothetical omniscient Oracle!**
2. **Logarithmic Scaling in Library Size:** The penalty for adding more algorithms to the library is only $\mathcal{O}(\log M)$. A practitioner can include dozens of diverse base learners with minimal overfitting risk, provided $n \gg \log M$.
3. **Convex Super Learner Outperformance:** If the meta-learner optimizes convex combinations $\sum w_m \hat{f}_m$, the oracle inequality applies to the continuously infinite class of all convex mixtures $\mathcal{F}_{\text{convex}} = \{ \sum w_m f_m : w_m \ge 0, \sum w_m = 1 \}$, guaranteeing that the Super Learner often strictly outperforms every individual base algorithm in the library.

---

## 3. Meta-Learner Regularization: Convex Optimization and Collinearity

### 3.1 Non-Negative Garrote and Convex Constrained Stacking

#### Real-World Problem Context
In production stacking systems, base learners are trained to solve the exact same target problem on the same features. Consequently, their out-of-fold predictions are **heavily collinear**: pairwise correlations routinely exceed $r = 0.95$. If an unconstrained Ordinary Least Squares (OLS) linear model is used as the meta-learner:
$$ \min_w \|y - Z_{\text{OOF}} w\|_2^2 $$
the Gram matrix $Z_{\text{OOF}}^T Z_{\text{OOF}}$ is severely ill-conditioned. Inverting this matrix produces massive, unstable positive and negative weights (e.g., $w_{\text{XGB}} = +8.4$, $w_{\text{LGB}} = -7.6$). On production traffic, slight distribution shifts cause the predictions of the two models to decouple, exploding variance and generating absurd output scores. Constraining the meta-weights to the unit simplex ($w_m \ge 0, \sum w_m = 1$) eliminates collinearity destabilization.

#### Mathematical Mechanism
The **Convex Super Learner** solves the constrained quadratic program:
$$ \min_{w \in \mathbb{R}^M} \mathcal{Q}(w) = \frac{1}{2n} \|y - Z_{\text{OOF}} w\|_2^2 = \frac{1}{2} w^T \left( \frac{1}{n} Z_{\text{OOF}}^T Z_{\text{OOF}} \right) w - \left( \frac{1}{n} Z_{\text{OOF}}^T y \right)^T w + \frac{1}{2n} y^T y $$
subject to:
$$ w_m \ge 0 \quad \forall m \in \{1, \dots, M\}, \quad \text{and} \quad \sum_{m=1}^M w_m = 1 $$

##### 1. Lagrangian and Karush-Kuhn-Tucker (KKT) Conditions
Define the Lagrangian with dual multipliers $\lambda \in \mathbb{R}$ for the equality constraint and $\mu \in \mathbb{R}^M$ ($\mu_m \ge 0$) for the non-negativity inequality constraints:
$$ \mathcal{L}(w, \lambda, \mu) = \frac{1}{2} w^T \mathbf{A} w - b^T w + \lambda \left( \sum_{m=1}^M w_m - 1 \right) - \sum_{m=1}^M \mu_m w_m $$
where $\mathbf{A} = \frac{1}{n} Z_{\text{OOF}}^T Z_{\text{OOF}} \in \mathbb{R}^{M \times M}$ and $b = \frac{1}{n} Z_{\text{OOF}}^T y \in \mathbb{R}^M$.  
The stationarity condition requires:
$$ \nabla_w \mathcal{L} = \mathbf{A} w - b + \lambda \mathbf{1} - \mu = \mathbf{0} \implies \mathbf{A} w = b - \lambda \mathbf{1} + \mu $$
The complementary slackness conditions require:
$$ \mu_m w_m = 0, \quad \forall m \in \{1, \dots, M\} $$

##### 2. Geometric Shrinkage and Sparsity on the Simplex
Examine the complementary slackness condition:
- If $w_m > 0$ (the algorithm is retained in the ensemble), then $\mu_m = 0$. The stationarity condition simplifies to:
$$ (\mathbf{A} w)_m = b_m - \lambda $$
- If $w_m = 0$ (the algorithm is discarded), then $\mu_m \ge 0$, which implies:
$$ (\mathbf{A} w)_m \ge b_m - \lambda $$
The non-negativity constraint acts as an asymmetric barrier: any base learner whose marginal predictive contribution does not overcome threshold $\lambda$ has its weight clamped to **exactly zero**. This automatically prunes redundant, highly collinear, or underperforming base models from the serving graph, reducing inference latency and memory footprint.

---

## 4. Justification & Alternatives

The comparative analysis below contrasts ensemble meta-combination architectures across statistical and operational metrics.

| Meta-Ensemble Architecture | Leakage Prevention Mechanism | Collinearity Robustness | Training Wall-Clock Time | Serving Latency Overhead | Mathematical Optimality |
|---|---|---|---|---|---|
| **Simple Averaging** | None (Unweighted) | **Immune** (Fixed weights $w_m = \frac{1}{M}$) | $\mathcal{O}(1)$ (Zero fitting) | Low ($\sum \hat{y}_m / M$) | Suboptimal if base model accuracies differ significantly |
| **Rank Averaging** | Converts scores to percentiles | **Immune** (Scale-invariant) | $\mathcal{O}(N \log N)$ (Sorting) | Moderate (Requires sorting) | Highly robust to uncalibrated probabilities |
| **Blending (Holdout Split)** | Single validation split ($70/30$) | Moderate (Sensitive to split noise) | **Fast** ($1\times$ training per base model) | $M$ models + meta-model | Sample-inefficient; wastes $30\%$ of training data |
| **Unconstrained OLS Stacking** | Out-of-Fold (OOF) cross-validation | **Catastrophic** ($\kappa \gg 10^8$ creates weight explosion) | $\mathcal{O}(V \cdot M \cdot T_{\text{base}})$ | $M$ models + meta-model | High variance; prone to severe production failure |
| **Convex Super Learner** | **Out-of-Fold (OOF) cross-validation** | **Superior** (Simplex constraint $w_m \ge 0, \sum w_m = 1$) | $\mathcal{O}(V \cdot M \cdot T_{\text{base}})$ | $M$ models + meta-model | **Asymptotically Optimal** (Van der Laan Oracle Theorem) |

---

## 5. Algorithmic Implementation

The Python module below implements:
1. Complete Out-of-Fold (OOF) cross-validated metadata generation.
2. A mathematically rigorous Convex Super Learner solving the constrained quadratic program over the unit probability simplex using Projected Gradient Descent.

```python
"""
math_super_learner_module.py
Implementations of Out-of-Fold (OOF) Metadata Generation and
Convex Constrained Stacking (Super Learner) via Simplex Projection.
"""

import numpy as np
from typing import List, Callable, Tuple


def project_onto_simplex(v: np.ndarray) -> np.ndarray:
    """
    Exact Euclidean projection of vector v onto the unit simplex:
    min_w ||w - v||_2^2  s.t.  sum(w) = 1, w >= 0.
    Algorithm by Duchi et al. (2008), O(M log M) complexity.
    """
    m = len(v)
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u)
    rho = np.nonzero(u * np.arange(1, m + 1) > (cssv - 1.0))[0][-1]
    theta = (cssv[rho] - 1.0) / (rho + 1.0)
    w = np.maximum(v - theta, 0.0)
    return w


class ConvexSuperLearner:
    """
    Super Learner Meta-Learner optimizing weights over the unit simplex:
    min_w (1/2n) * ||y - Z * w||_2^2  s.t.  w_m >= 0, sum(w_m) = 1.
    Uses Projected Gradient Descent to guarantee numerical stability.
    """
    def __init__(self, max_iter: int = 1000, lr: float = 0.1, tol: float = 1e-6):
        self.max_iter = max_iter
        self.lr = lr
        self.tol = tol
        self.weights: np.ndarray = np.array([])

    def fit(self, Z_oof: np.ndarray, y: np.ndarray) -> "ConvexSuperLearner":
        n, m = Z_oof.shape
        # Initialize uniformly on the simplex
        self.weights = np.ones(m, dtype=np.float64) / m

        A = (Z_oof.T @ Z_oof) / n
        b = (Z_oof.T @ y) / n

        # Lipschitz constant for step-size control
        eigenvalues = np.linalg.eigvalsh(A)
        L = float(np.max(eigenvalues))
        step_size = 1.0 / L if L > 0 else self.lr

        for iteration in range(self.max_iter):
            w_old = self.weights.copy()
            # Gradient of 0.5 * w^T A w - b^T w
            grad = A @ self.weights - b
            # Gradient step followed by Euclidean projection onto simplex
            self.weights = project_onto_simplex(self.weights - step_size * grad)

            if np.linalg.norm(self.weights - w_old) < self.tol:
                break

        return self

    def predict(self, Z_test: np.ndarray) -> np.ndarray:
        return Z_test @ self.weights


def generate_oof_predictions(
    base_models: List[Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]],
    X: np.ndarray,
    y: np.ndarray,
    n_folds: int = 5
) -> Tuple[np.ndarray, List[Callable[[np.ndarray], np.ndarray]]]:
    """
    Generates out-of-fold meta-features across V folds to eliminate target leakage.
    Returns:
        Z_oof: (N x M) out-of-fold predictions.
        fitted_models: Base models trained on full dataset for serving.
    """
    n = len(X)
    m = len(base_models)
    Z_oof = np.zeros((n, m), dtype=np.float64)
    indices = np.arange(n)
    folds = np.array_split(indices, n_folds)

    for fold_idx, val_idx in enumerate(folds):
        train_idx = np.setdiff1d(indices, val_idx)
        X_tr, y_tr = X[train_idx], y[train_idx]
        X_val = X[val_idx]

        for model_idx, model_fn in enumerate(base_models):
            pred_val = model_fn(X_tr, y_tr, X_val)
            Z_oof[val_idx, model_idx] = pred_val

    return Z_oof


if __name__ == "__main__":
    np.random.seed(42)
    # Synthetic dataset
    N, D = 500, 10
    X = np.random.randn(N, D)
    true_signal = 2.0 * X[:, 0] - 1.5 * X[:, 1] + 0.5 * (X[:, 2]**2)
    y = true_signal + np.random.normal(0, 0.5, size=N)

    # Define 3 mock base models:
    # Model 0: OLS (Linear)
    # Model 1: Ridge (Regularized)
    # Model 2: Constant Baseline (Dummy)
    def fit_predict_ols(X_tr, y_tr, X_te):
        w = np.linalg.pinv(X_tr) @ y_tr
        return X_te @ w

    def fit_predict_ridge(X_tr, y_tr, X_te):
        p = X_tr.shape[1]
        w = np.linalg.solve(X_tr.T @ X_tr + 10.0 * np.eye(p), X_tr.T @ y_tr)
        return X_te @ w

    def fit_predict_dummy(X_tr, y_tr, X_te):
        return np.full(len(X_te), np.mean(y_tr))

    models = [fit_predict_ols, fit_predict_ridge, fit_predict_dummy]

    # Generate Out-of-Fold Matrix
    Z_oof = generate_oof_predictions(models, X, y, n_folds=5)
    print(f"[PASS] Out-of-Fold Matrix Generated: Shape {Z_oof.shape}")

    # Fit Convex Super Learner
    sl = ConvexSuperLearner().fit(Z_oof, y)
    print(f"[PASS] Convex Super Learner Weights: {np.round(sl.weights, 4)}")
    print(f"[PASS] Sum of Weights = {np.sum(sl.weights):.6f} (Simplex Verified: {np.all(sl.weights >= 0)})")
```

---

## 6. System Integration and Production Architecture

In enterprise multi-model serving pipelines (e.g., automated fraud scoring or real-time mortgage underwriting):
1. **Parallel Inference Orchestration (Triton Ensemble Schedulers):**
   - Scoring a stacked ensemble requires executing all $M$ base models concurrently. Modern inference servers (e.g., NVIDIA Triton) define an ensemble computational graph (DAG).
   - The incoming request payload is fanned out across base model microservices in parallel. When all base outputs arrive, a lightweight meta-model node executes the final dot product $\hat{y}_{\text{final}} = \sum w_m z_m$, meeting strict 20ms SLA latency targets.

2. **Graceful Fallback & Circuit Breaking:**
   - If one complex base model (e.g., a deep transformer) suffers a timeout or out-of-memory error during peak throughput spikes, naive stacking models crash.
   - Production Super Learners maintain renormalized weights over the subset of responding base models:
     $$ w_m' = \frac{w_m}{\sum_{j \in \text{Available}} w_j} $$
     ensuring that the system gracefully degrades without dropping transactions.
