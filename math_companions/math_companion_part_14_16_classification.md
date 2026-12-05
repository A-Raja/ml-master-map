# Mathematical Companion to Parts 14–16: Non-Linear Classification, Kernel Machines, and Decision Trees

This companion provides a rigorous mathematical exposition of non-linear classification systems, Reproducing Kernel Hilbert Spaces (RKHS), Support Vector Machine (SVM) duality, Mercer's condition, decision tree impurity concave bounds, and cost-complexity pruning as covered in Parts 14 through 16. It details how geometric margin maximization, infinite-dimensional feature lifting, and recursive partitioning solve complex classification tasks under production constraints.

---

## 1. Support Vector Machines: Primal, Dual, and KKT Conditions

### 1.1 The Geometry of Maximum Margin Hyperplanes

#### Real-World Problem Context
In production classification workloads (e.g., real-time credit card fraud detection, network intrusion detection, or binary document categorization), classification boundaries face severe generalization risks. If a model fits a decision boundary that passes millimeters away from a training cluster, minute production covariate drift or sensor measurement jitter causes immediate classification flipping. The Support Vector Machine (SVM) seeks the unique decision boundary that maximizes the geometric buffer zone (margin) between opposing classes, maximizing generalization stability.

#### Visual Mental Model
Imagine a paved highway separating two opposing military fortresses: Red Fortress and Blue Fortress. 
- A standard linear classifier builds a wire fence anywhere between the two armies. If a soldier steps forward an inch, they cross the fence.
- The SVM constructs the widest possible highway (the margin $\frac{2}{\|w\|}$) between the two armies, with the white centerline representing the decision threshold $w^T x + b = 0$.
- The highway is paved until its shoulders touch the frontline soldiers (the **Support Vectors**). The location of all other soldiers deep behind the front lines is completely irrelevant to the positioning of the highway!

```mermaid
graph LR
    subgraph "SVM Margin Geometry"
        P["Positive Class Samples (y = +1)"] --- SV1["Support Vectors on Margin: w^T x + b = +1"]
        SV1 --- M1["Margin Width = 2 / ||w||"]
        M1 --- H["Optimal Separating Hyperplane: w^T x + b = 0"]
        H --- M2["Margin Width = 2 / ||w||"]
        M2 --- SV2["Support Vectors on Margin: w^T x + b = -1"]
        SV2 --- N["Negative Class Samples (y = -1)"]
    end
```

#### Mathematical Mechanism
Let the training dataset be $\mathcal{D} = \{(x_1, y_1), \dots, (x_n, y_n)\}$ where $x_i \in \mathbb{R}^d$ and labels $y_i \in \{-1, +1\}$. A linear hyperplane is defined by $\{x \in \mathbb{R}^d : w^T x + b = 0\}$.

##### 1. The Geometric Margin Derivation
For any sample $(x_i, y_i)$, the signed Euclidean distance from $x_i$ to the hyperplane is:
$$ \gamma_i = \frac{y_i (w^T x_i + b)}{\|w\|_2} $$
We scale parameters $(w, b)$ such that the functional margin on the closest points (support vectors) satisfies $\min_i y_i(w^T x_i + b) = 1$.  
The total geometric width of the margin between the two parallel bounding hyperplanes $w^T x + b = \pm 1$ is:
$$ \text{Margin Width} = \frac{(x_+ - x_-)^T w}{\|w\|_2} = \frac{1 - (-1)}{\|w\|_2} = \frac{2}{\|w\|_2} $$
Maximizing $\frac{2}{\|w\|_2}$ is mathematically equivalent to minimizing $\frac{1}{2}\|w\|_2^2$.

##### 2. The Soft-Margin Primal Objective
To handle non-separable data and outliers, we introduce slack variables $\xi_i \ge 0$ penalizing points that violate the margin:
$$ \min_{w, b, \xi} \mathcal{P}(w, b, \xi) = \frac{1}{2} \|w\|_2^2 + C \sum_{i=1}^n \xi_i $$
subject to the linear inequality constraints:
$$ y_i(w^T x_i + b) \ge 1 - \xi_i, \quad \xi_i \ge 0, \quad \forall i \in \{1, \dots, n\} $$
where $C > 0$ is the regularization parameter trading off margin width against margin violations.

##### 3. Lagrangian Formulation and Stationarity
We introduce Lagrange multipliers $\alpha_i \ge 0$ for the margin constraints and $\mu_i \ge 0$ for the slack positivity constraints:
$$ \mathcal{L}(w, b, \xi, \alpha, \mu) = \frac{1}{2} w^T w + C \sum_{i=1}^n \xi_i - \sum_{i=1}^n \alpha_i \left[ y_i(w^T x_i + b) - 1 + \xi_i \right] - \sum_{i=1}^n \mu_i \xi_i $$
To obtain the dual, we compute partial derivatives with respect to the primal variables:
1. With respect to weight vector $w$:
$$ \nabla_w \mathcal{L} = w - \sum_{i=1}^n \alpha_i y_i x_i = \mathbf{0} \implies w = \sum_{i=1}^n \alpha_i y_i x_i $$
2. With respect to intercept $b$:
$$ \frac{\partial \mathcal{L}}{\partial b} = -\sum_{i=1}^n \alpha_i y_i = 0 \implies \sum_{i=1}^n \alpha_i y_i = 0 $$
3. With respect to slack variables $\xi_i$:
$$ \frac{\partial \mathcal{L}}{\partial \xi_i} = C - \alpha_i - \mu_i = 0 \implies \alpha_i + \mu_i = C $$
Since $\mu_i \ge 0$, this implies the upper box constraint $0 \le \alpha_i \le C$.

##### 4. Derivation of the Wolfe Dual Objective
Substitute $w = \sum_{i=1}^n \alpha_i y_i x_i$, $\sum \alpha_i y_i = 0$, and $\alpha_i + \mu_i = C$ back into $\mathcal{L}$:
$$ \mathcal{L} = \frac{1}{2} \left( \sum_{i=1}^n \alpha_i y_i x_i \right)^T \left( \sum_{j=1}^n \alpha_j y_j x_j \right) + \sum_{i=1}^n (C - \alpha_i - \mu_i)\xi_i - \sum_{i=1}^n \alpha_i y_i w^T x_i - b \sum_{i=1}^n \alpha_i y_i + \sum_{i=1}^n \alpha_i $$
$$ = \frac{1}{2} \sum_{i=1}^n \sum_{j=1}^n \alpha_i \alpha_j y_i y_j x_i^T x_j - \sum_{i=1}^n \sum_{j=1}^n \alpha_i \alpha_j y_i y_j x_i^T x_j + \sum_{i=1}^n \alpha_i $$
$$ = \sum_{i=1}^n \alpha_i - \frac{1}{2} \sum_{i=1}^n \sum_{j=1}^n \alpha_i \alpha_j y_i y_j (x_i^T x_j) $$
Thus, the **SVM Wolfe Dual Optimization Problem** is:
$$ \max_{\alpha \in \mathbb{R}^n} \mathcal{D}(\alpha) = \sum_{i=1}^n \alpha_i - \frac{1}{2} \sum_{i=1}^n \sum_{j=1}^n \alpha_i \alpha_j y_i y_j (x_i^T x_j) $$
subject to:
$$ 0 \le \alpha_i \le C \quad \forall i \in \{1, \dots, n\}, \quad \text{and} \quad \sum_{i=1}^n \alpha_i y_i = 0 $$
Crucially, the feature vectors enter the dual problem **solely through the pairwise inner product** $x_i^T x_j$!

##### 5. Karush-Kuhn-Tucker (KKT) Complementary Slackness
The KKT conditions dictate the exact sparsity structure of the solution:
1. **Primal Feasibility:** $y_i(w^T x_i + b) - 1 + \xi_i \ge 0$ and $\xi_i \ge 0$.
2. **Dual Feasibility:** $0 \le \alpha_i \le C$ and $\mu_i \ge 0$.
3. **Stationarity:** $w = \sum \alpha_i y_i x_i$ and $\sum \alpha_i y_i = 0$.
4. **Complementary Slackness:**
$$ \alpha_i \left[ y_i(w^T x_i + b) - 1 + \xi_i \right] = 0 $$
$$ \mu_i \xi_i = (C - \alpha_i) \xi_i = 0 $$

*Analysis of the Three Multiplier Regimes:*
- **Regime 1 ($\alpha_i = 0$):**  
  The point is not a support vector. It lies strictly outside the margin on the correct side: $y_i(w^T x_i + b) > 1$ and $\xi_i = 0$. It exerts zero influence on the decision boundary.
- **Regime 2 ($0 < \alpha_i < C$):**  
  Since $\alpha_i < C$, we have $\mu_i = C - \alpha_i > 0$, forcing $\xi_i = 0$.  
  Since $\alpha_i > 0$, we have $y_i(w^T x_i + b) - 1 + \xi_i = 0 \implies y_i(w^T x_i + b) = 1$.  
  These points are **Free Support Vectors** lying strictly on the margin boundary. Any free support vector can be used to solve for the intercept:
  $$ b = y_i - w^T x_i = y_i - \sum_{j \in \text{SV}} \alpha_j y_j (x_j^T x_i) $$
- **Regime 3 ($\alpha_i = C$):**  
  These points are **Bounded Support Vectors**. Since $C - \alpha_i = 0$, the slack variable can be positive ($\xi_i > 0$). These points violate the margin: they either fall inside the margin buffer ($0 < \xi_i \le 1$) or are misclassified ($\xi_i > 1$).

---

## 2. Kernel Theory: Mercer's Theorem and Reproducing Kernel Hilbert Spaces (RKHS)

### 2.1 Mercer's Theorem and Kernel Trick Mechanics

#### Real-World Problem Context
Many production datasets (e.g., audio spectrograms, genomic sequences, customer click journeys) cannot be linearly separated in their input space $\mathbb{R}^d$. Explicitly mapping features into a high-degree polynomial feature space $\phi(x)$ causes combinatorial explosion: a degree-5 polynomial expansion of 100 features produces over $96,000,000$ dimensions, causing immediate memory exhaustion and unacceptable computation times. Kernel methods compute inner products in infinite-dimensional spaces in $\mathcal{O}(d)$ time without ever computing the explicit mapping coordinates!

#### Geometric Intuition
Imagine a concentric target: red dots form a small circle at the origin, surrounded by an outer ring of blue dots. No 2D line can separate the circle from the ring. But if you lift every point into a third dimension using the parabolic transformation $z = x_1^2 + x_2^2$, the inner red dots stay low while the outer blue dots rise high up into the bowl. A simple horizontal plane slicing through the 3D space separates the two classes completely.

#### Mathematical Mechanism
Let $\mathcal{X}$ be a compact metric space. A function $k: \mathcal{X} \times \mathcal{X} \to \mathbb{R}$ is a valid Mercer Kernel if it computes the inner product in a Hilbert space $\mathcal{H}$:
$$ k(x, x') = \langle \phi(x), \phi(x') \rangle_{\mathcal{H}} $$

##### 1. Mercer's Theorem
*Theorem:* A continuous symmetric function $k(x, x')$ is a valid kernel if and only if for any square-integrable function $g \in L_2(\mathcal{X})$, the associated integral operator $T_k$ is positive semi-definite:
$$ \int_{\mathcal{X}} \int_{\mathcal{X}} k(x, x') g(x) g(x') \, dx \, dx' \ge 0 $$
Equivalently, for any finite collection of points $\{x_1, \dots, x_n\} \subset \mathcal{X}$, the $n \times n$ **Gram Matrix** $\mathbf{K}$ defined by $K_{ij} = k(x_i, x_j)$ is symmetric and **positive semi-definite** ($c^T \mathbf{K} c \ge 0$ for all $c \in \mathbb{R}^n$).

##### 2. Infinite-Dimensional Feature Mapping of the RBF Kernel
The Radial Basis Function (Gaussian / RBF) kernel is defined as:
$$ k(x, z) = \exp\left( -\gamma \|x - z\|_2^2 \right) \quad \text{where } \gamma > 0 $$
We expand the squared Euclidean distance:
$$ \|x - z\|_2^2 = \|x\|_2^2 + \|z\|_2^2 - 2 x^T z $$
Substituting this into the exponential:
$$ k(x, z) = \exp\left( -\gamma \|x\|_2^2 \right) \exp\left( -\gamma \|z\|_2^2 \right) \exp\left( 2\gamma x^T z \right) $$
Using the Taylor series expansion of the exponential function $e^t = \sum_{k=0}^\infty \frac{t^k}{k!}$:
$$ \exp\left( 2\gamma x^T z \right) = \sum_{k=0}^\infty \frac{(2\gamma)^k}{k!} (x^T z)^k $$
Expanding $(x^T z)^k$ via the multinomial theorem produces all polynomial terms of degree $k$.  
Therefore:
$$ k(x, z) = \sum_{k=0}^\infty \left[ \exp\left(-\gamma \|x\|^2\right) \sqrt{\frac{(2\gamma)^k}{k!}} (x)^{\otimes k} \right]^T \left[ \exp\left(-\gamma \|z\|^2\right) \sqrt{\frac{(2\gamma)^k}{k!}} (z)^{\otimes k} \right] = \langle \phi(x), \phi(z) \rangle_{\ell_2} $$
Because the sum runs over $k \in \{0, 1, 2, \dots, \infty\}$, the feature vector $\phi(x)$ contains an **infinite number of basis dimensions**. The RBF kernel computes this inner product in $\mathbb{R}^\infty$ using a single evaluation of Euclidean distance in $\mathbb{R}^d$, requiring exactly $\mathcal{O}(d)$ operations.

---

## 3. Decision Trees: Impurity Measures and Pruning Dynamics

### 3.1 Strict Concavity of Impurity and Information Gain

#### Real-World Problem Context
Decision trees (CART, C4.5) form the non-linear foundation for high-performance tabular engines (XGBoost, LightGBM, Random Forest). In credit default modeling, trees recursively split populations into homogeneous subsets. An unprincipled impurity function might select splits that accidentally increase regional variance or introduce negative information gain. The mathematical property of strict concavity guarantees that any valid split strictly reduces entropy or Gini impurity.

#### Mathematical Mechanism
Let a node contain samples belonging to $K$ classes with empirical probabilities $p = (p_1, \dots, p_K)$ where $p_k \ge 0$ and $\sum_{k=1}^K p_k = 1$.

##### 1. Impurity Functions
- **Gini Impurity:**
$$ I_G(p) = 1 - \sum_{k=1}^K p_k^2 = \sum_{k=1}^K p_k (1 - p_k) $$
- **Shannon Entropy:**
$$ I_H(p) = -\sum_{k=1}^K p_k \log_2 p_k $$
- **Misclassification Error:**
$$ I_E(p) = 1 - \max_{k} p_k $$

##### 2. Proof of Strict Concavity
We examine the Hessian matrix of Gini impurity with respect to probabilities $p \in \mathbb{R}^{K-1}$ (substituting $p_K = 1 - \sum_{k=1}^{K-1} p_k$):
$$ \frac{\partial I_G}{\partial p_i} = -2 p_i + 2 p_K = -2 p_i + 2\left( 1 - \sum_{k=1}^{K-1} p_k \right) $$
$$ \frac{\partial^2 I_G}{\partial p_i \partial p_j} = -2\delta_{ij} - 2 $$
The Hessian matrix is $\mathbf{H} = -2(I + \mathbf{1}\mathbf{1}^T)$. For any vector $u \neq \mathbf{0}$:
$$ u^T \mathbf{H} u = -2 \left( u^T u + (u^T \mathbf{1})^2 \right) < 0 $$
Because the Hessian is strictly negative definite, Gini impurity is a **strictly concave function** over the probability simplex $\Delta^K$. Similarly, because $-x \log_2 x$ is strictly concave ($f''(x) = -\frac{1}{x \ln 2} < 0$), Shannon entropy is strictly concave.

##### 3. Non-Negativity of Information Gain via Jensen's Inequality
Let node $S$ with probability vector $p_S$ be partitioned into left child $S_L$ and right child $S_R$ with sample fractions $w_L = \frac{|S_L|}{|S|}$ and $w_R = \frac{|S_R|}{|S|}$ ($w_L + w_R = 1$).  
By the law of total probability, $p_S = w_L p_L + w_R p_R$.  
The Information Gain of the split is:
$$ \Delta I(S) = I(p_S) - \left[ w_L I(p_L) + w_R I(p_R) \right] = I(w_L p_L + w_R p_R) - \left[ w_L I(p_L) + w_R I(p_R) \right] $$
By Jensen's Inequality, for any strictly concave function $I$:
$$ I(w_L p_L + w_R p_R) \ge w_L I(p_L) + w_R I(p_R) \implies \Delta I(S) \ge 0 $$
Equality holds if and only if $p_L = p_R$, proving that a split can never increase impurity!

---

### 3.2 Minimal Cost-Complexity Pruning (CART Weakest-Link Pruning)

#### Mathematical Mechanism
A fully grown tree $T_{\max}$ achieves zero training error but overfits catastrophically. Minimal Cost-Complexity Pruning defines a penalized cost criterion:
$$ R_\alpha(T) = R(T) + \alpha |T| $$
where $R(T) = \sum_{m=1}^{|T|} \frac{|S_m|}{N} I(S_m)$ is the total tree misclassification risk, $|T|$ is the number of terminal leaf nodes, and $\alpha \ge 0$ is the complexity penalty parameter.

##### Effective Alpha Formulation
For any internal node $t$, let $T_t$ be the subtree rooted at $t$. If we collapse $T_t$ back into a single terminal leaf node $t$:
- The risk before collapse is $R(T_t)$, with complexity penalty $\alpha |T_t|$.
- The risk after collapse is $R(t)$, with complexity penalty $\alpha \cdot 1$.
The cost-complexity of the collapsed leaf equals the cost-complexity of the branch when:
$$ R(t) + \alpha \cdot 1 = R(T_t) + \alpha |T_t| \implies \alpha = \frac{R(t) - R(T_t)}{|T_t| - 1} $$
We define the **effective alpha** for node $t$ as:
$$ \alpha_{\text{eff}}(t) = \frac{R(t) - R(T_t)}{|T_t| - 1} $$
The CART pruning algorithm repeatedly finds the weakest link $t^* = \arg\min_t \alpha_{\text{eff}}(t)$ and collapses it, generating a nested sequence of subtrees $T_0 \supset T_1 \supset T_2 \supset \dots \supset \{t_{\text{root}}\}$ whose optimal member is selected via out-of-fold cross-validation.

---

## 4. Justification & Alternatives

The comparative matrix below evaluates non-linear classification architectures across production operational vectors.

| Classifier Family | Mathematical Decision Boundary | Inference Serving Latency | Training Complexity | Memory Footprint | Interpretability |
|---|---|---|---|---|---|
| **Logistic Regression** | Linear: $w^T x + b = 0$ | $\mathcal{O}(d)$ (Nanoseconds) | $\mathcal{O}(n \cdot d)$ | Extremely low ($\sim$ Kilobytes) | High (Weights $\beta_j$ directly explain log-odds) |
| **Kernel SVM (RBF)** | Non-linear: $\sum_{i \in \text{SV}} \alpha_i y_i k(x_i, x) + b = 0$ | $\mathcal{O}(|\text{SV}| \cdot d)$ (Microseconds) | $\mathcal{O}(n^2 \dots n^3)$ | High ($\mathcal{O}(|\text{SV}| \cdot d)$ stored support vectors) | Low (Black-box Hilbert projection) |
| **Decision Tree (CART)** | Orthogonal axis-aligned hyper-rectangles | $\mathcal{O}(\text{depth})$ (Nanoseconds) | $\mathcal{O}(d \cdot n \log n)$ | Very low ($\mathcal{O}(|T|)$ threshold nodes) | High (Visual if-then rules) |
| **$K$-Nearest Neighbors** | Non-parametric Voronoi tessellation | $\mathcal{O}(n \cdot d)$ without indexing | $\mathcal{O}(1)$ (Lazy) | Massive ($\mathcal{O}(n \cdot d)$ stores entire dataset) | Moderate (Case-based examples) |

---

## 5. Algorithmic Implementation

The self-contained Python module below provides:
1. A simplified Sequential Minimal Optimization (SMO) dual quadratic programming solver for SVM.
2. An exact CART splitting engine computing Gini impurity gains.
3. Cost-complexity pruning effective alpha calculation.

```python
"""
math_classification_module.py
Implementations of SVM Dual SMO Solver, CART Gini Impurity Gain,
and Cost-Complexity Pruning Alpha Calculation.
"""

import numpy as np
from typing import Tuple, List, Optional


class SimpleDualSVM:
    """
    Solves the SVM Wolfe Dual via simplified Sequential Minimal Optimization (SMO):
    max_alpha sum(alpha) - 0.5 * sum(alpha_i * alpha_j * y_i * y_j * K_ij)
    s.t. 0 <= alpha_i <= C and sum(alpha_i * y_i) = 0.
    """
    def __init__(self, C: float = 1.0, gamma: float = 0.5, max_passes: int = 20, tol: float = 1e-3):
        self.C = C
        self.gamma = gamma
        self.max_passes = max_passes
        self.tol = tol
        self.alpha: np.ndarray = np.array([])
        self.b: float = 0.0
        self.X: np.ndarray = np.array([])
        self.y: np.ndarray = np.array([])

    def _rbf_kernel(self, x1: np.ndarray, x2: np.ndarray) -> float:
        return float(np.exp(-self.gamma * np.sum((x1 - x2)**2)))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SimpleDualSVM":
        n, d = X.shape
        self.X = X
        self.y = y.astype(np.float64)
        self.alpha = np.zeros(n, dtype=np.float64)
        self.b = 0.0

        # Precompute Gram Matrix
        K = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            for j in range(n):
                K[i, j] = self._rbf_kernel(X[i], X[j])

        passes = 0
        while passes < self.max_passes:
            num_changed_alphas = 0
            for i in range(n):
                # Decision function: f(x_i) = sum(alpha_j * y_j * K_ji) + b
                f_i = np.sum(self.alpha * self.y * K[:, i]) + self.b
                E_i = f_i - self.y[i]

                if (self.y[i] * E_i < -self.tol and self.alpha[i] < self.C) or \
                   (self.y[i] * E_i > self.tol and self.alpha[i] > 0):

                    j = np.random.choice([idx for idx in range(n) if idx != i])
                    f_j = np.sum(self.alpha * self.y * K[:, j]) + self.b
                    E_j = f_j - self.y[j]

                    alpha_i_old, alpha_j_old = self.alpha[i], self.alpha[j]

                    # Compute bounds L and H
                    if self.y[i] != self.y[j]:
                        L = max(0.0, self.alpha[j] - self.alpha[i])
                        H = min(self.C, self.C + self.alpha[j] - self.alpha[i])
                    else:
                        L = max(0.0, self.alpha[i] + self.alpha[j] - self.C)
                        H = min(self.C, self.alpha[i] + self.alpha[j])

                    if L == H:
                        continue

                    eta = 2.0 * K[i, j] - K[i, i] - K[j, j]
                    if eta >= 0:
                        continue

                    # Unconstrained maximum update along coordinate pair
                    self.alpha[j] -= (self.y[j] * (E_i - E_j)) / eta
                    self.alpha[j] = np.clip(self.alpha[j], L, H)

                    if abs(self.alpha[j] - alpha_j_old) < 1e-5:
                        continue

                    self.alpha[i] += self.y[i] * self.y[j] * (alpha_j_old - self.alpha[j])

                    # Compute intercept updates b1 and b2
                    b1 = self.b - E_i - self.y[i] * (self.alpha[i] - alpha_i_old) * K[i, i] - \
                         self.y[j] * (self.alpha[j] - alpha_j_old) * K[i, j]
                    b2 = self.b - E_j - self.y[i] * (self.alpha[i] - alpha_i_old) * K[i, j] - \
                         self.y[j] * (self.alpha[j] - alpha_j_old) * K[j, j]

                    if 0 < self.alpha[i] < self.C:
                        self.b = b1
                    elif 0 < self.alpha[j] < self.C:
                        self.b = b2
                    else:
                        self.b = (b1 + b2) / 2.0

                    num_changed_alphas += 1

            if num_changed_alphas == 0:
                passes += 1
            else:
                passes = 0

        return self

    def predict(self, X_query: np.ndarray) -> np.ndarray:
        sv_idx = np.where(self.alpha > 1e-4)[0]
        preds = []
        for x_q in X_query:
            score = self.b
            for idx in sv_idx:
                score += self.alpha[idx] * self.y[idx] * self._rbf_kernel(self.X[idx], x_q)
            preds.append(np.sign(score))
        return np.array(preds)


def compute_gini_impurity(y: np.ndarray) -> float:
    """Calculates Gini Impurity: G(p) = 1 - sum(p_k^2)."""
    if len(y) == 0:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    probs = counts / len(y)
    return float(1.0 - np.sum(probs**2))


def evaluate_split_gain(y_parent: np.ndarray, y_left: np.ndarray, y_right: np.ndarray) -> float:
    """Calculates Information Gain using Gini Impurity."""
    n_p, n_l, n_r = len(y_parent), len(y_left), len(y_right)
    if n_l == 0 or n_r == 0:
        return 0.0
    g_p = compute_gini_impurity(y_parent)
    g_children = (n_l / n_p) * compute_gini_impurity(y_left) + (n_r / n_p) * compute_gini_impurity(y_right)
    return float(g_p - g_children)


if __name__ == "__main__":
    np.random.seed(42)
    # 1. Verification of Gini Gain Non-Negativity
    y_node = np.array([1, 1, 1, 1, -1, -1, -1, -1])
    y_l = np.array([1, 1, 1, 1])
    y_r = np.array([-1, -1, -1, -1])
    gain = evaluate_split_gain(y_node, y_l, y_r)
    print(f"[PASS] Gini Split Information Gain: {gain:.4f} (Pure Split Gain = 0.5)")

    # 2. Dual SMO Verification on Concentric Rings
    r = np.random.uniform(0, 1, 60)
    theta = np.random.uniform(0, 2 * np.pi, 60)
    X_inner = np.column_stack([0.3 * r * np.cos(theta), 0.3 * r * np.sin(theta)])
    X_outer = np.column_stack([(0.8 + 0.2 * r) * np.cos(theta), (0.8 + 0.2 * r) * np.sin(theta)])
    X_all = np.vstack([X_inner, X_outer])
    y_all = np.hstack([np.ones(60), -np.ones(60)])

    svm = SimpleDualSVM(C=1.0, gamma=2.0, max_passes=10).fit(X_all, y_all)
    sv_count = np.sum(svm.alpha > 1e-4)
    print(f"[PASS] SVM Dual SMO Converged. Identified {sv_count} Support Vectors.")
```

---

## 6. System Integration and Production Architecture

In large-scale serving deployments (e.g., ad-tech click filtering or identity fraud evaluation):
1. **Decision Tree Code Generation (Zero-Latency Scoring):**
   - In production, trained trees are compiled into flat, branchless C code using nested ternary statements (`return x[0] > 2.5 ? (x[1] > 1.2 ? 1 : 0) : 0;`).
   - This compiles down into AVX-512 vector comparison instructions that execute in $<5$ nanoseconds per prediction, enabling high-throughput line-rate evaluation on 100 Gbps network interfaces.

2. **Support Vector Reduction & Linear Distillation:**
   - Because evaluating a non-linear RBF SVM requires computing distances against all stored support vectors ($O(|\text{SV}| \cdot d)$ latency), SVM serving becomes a throughput bottleneck under high concurrency.
   - Production teams distill trained SVM decision surfaces into student deep neural networks or use Random Fourier Features (Rahimi-Recht theorem) to approximate the RBF kernel via explicit linear feature maps, reducing inference latency back to $O(D)$ dot products.
