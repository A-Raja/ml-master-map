# Mathematical Companion to Parts 45–46: Recommendation Systems & Time-Series Forecasting

This companion provides the rigorous mathematical, algebraic, and spectral foundations for modern Recommendation Systems and Time-Series Forecasting architectures as covered in Parts 45 and 46 of the ML/AI Master Curriculum. It establishes formal derivations for Alternating Least Squares (ALS) under implicit feedback, Bayesian Personalized Ranking (BPR) AUC maximization, ARIMA polynomial lag operator algebra, Augmented Dickey-Fuller (ADF) unit root stationarity testing, and Wavelet Multi-Resolution Analysis (MRA) via Mallat filter banks.

---

## 1. Collaborative Filtering: Implicit Alternating Least Squares (iALS)

### 1.1 The Implicit Feedback Matrix Factorization Formulation

#### Real-World Problem Context
In production recommendation platforms (e.g., Netflix, Spotify, Amazon, YouTube), user interaction data is overwhelming **implicit**: clicks, video watch durations, stream completions, and page dwell times. Unlike explicit 1-to-5 star ratings, implicit data lacks negative feedback. A user never explicitly rates an item as "disliked"; they simply do not interact with it. 

Furthermore, the user-item interaction matrix $R \in \mathbb{R}^{M \times N}$ is astronomically sparse: with $M = 10^8$ users and $N = 10^7$ items, over 99.9% of matrix entries are unobserved zeros. Treating unobserved entries as negative feedback in standard Stochastic Gradient Descent (SGD) introduces $10^{15}$ zero-loss calculations, creating an intractable computational bottleneck and exhausting memory bandwidth. The Implicit Alternating Least Squares (iALS) algorithm by Hu, Koren, and Volinsky (2008) provides an exact closed-form solution that scales linearly with the number of non-zero interactions $\mathcal{O}(|\mathcal{R}| \cdot k^2)$.

#### Geometric Intuition
Imagine a gigantic, almost entirely dark checkerboard measuring 100 million squares wide by 10 million squares tall. Only a tiny fraction of scattered squares emit light (user interactions). Standard matrix factorization tries to paint the entire dark board simultaneously, wasting 99.9% of its paint on empty darkness. iALS acts like two alternating spotlight teams: Team 1 fixes the item coordinates and instantly snaps the user coordinates into optimal positions using a closed-form algebraic trick; then Team 2 fixes the users and snaps the items into position. The entire dark board is accounted for without ever visiting the empty squares individually.

```mermaid
graph TD
    subgraph "Implicit Transformation"
        R["Raw Interactions r_{ui} (Watch Time / Clicks)"]
        P["Binary Preference: p_{ui} = 1 if r_{ui} > 0 else 0"]
        C["Confidence Matrix: c_{ui} = 1 + α · r_{ui}"]
    end
    subgraph "Alternating Closed-Form Updates"
        FixV["Step 1: Fix Item Latent Matrix V, Solve Users U"]
        FixU["Step 2: Fix User Latent Matrix U, Solve Items V"]
        Trick["Algebraic Factorization: V^T C^u V = V^T V + V^T (C^u - I) V"]
    end
    R --> P
    R --> C
    P --> FixV
    C --> FixV
    FixV --> Trick --> FixU
    FixU -->|Iterate until convergence| FixV
```

#### Mathematical Mechanism
Let $M$ denote the number of users and $N$ denote the number of items. We seek low-rank latent factor representations $u_u \in \mathbb{R}^k$ for each user $u$, and $v_i \in \mathbb{R}^k$ for each item $i$, where the latent dimension $k \ll \min(M, N)$ (e.g., $k = 64$ or $128$).
Define the binary preference variable $p_{ui}$:
$$ p_{ui} = \begin{cases} 1 & \text{if } r_{ui} > 0 \\ 0 & \text{if } r_{ui} = 0 \end{cases} $$
Define the confidence level $c_{ui}$ associated with interaction $r_{ui}$:
$$ c_{ui} = 1 + \alpha r_{ui} $$
where $\alpha \ge 0$ is a rate hyperparameter (typically $\alpha \in [10, 40]$). Note that if $r_{ui} = 0$, the confidence is non-zero ($c_{ui} = 1$), meaning we have low but positive confidence that the user does not prefer the item.

The global implicit loss function is:
$$ \mathcal{L}(U, V) = \sum_{u=1}^M \sum_{i=1}^N c_{ui} \left( p_{ui} - u_u^T v_i \right)^2 + \lambda \left( \sum_{u=1}^M \|u_u\|_2^2 + \sum_{i=1}^N \|v_i\|_2^2 \right) $$
where $\lambda > 0$ is an L2 regularization coefficient preventing latent factor over-fitting.

##### 1. Closed-Form User Update Derivation
While $\mathcal{L}(U, V)$ is non-convex jointly over $(U, V)$, it is quadratic and strictly convex with respect to $u_u$ when $V$ is held fixed.
Isolate the terms in $\mathcal{L}$ that depend on a specific user $u$:
$$ \mathcal{L}(u_u) = \sum_{i=1}^N c_{ui} \left( p_{ui} - u_u^T v_i \right)^2 + \lambda \|u_u\|_2^2 $$
Let $C^u \in \mathbb{R}^{N \times N}$ denote the diagonal confidence matrix for user $u$, where $C_{ii}^u = c_{ui}$, and let $p_u = [p_{u1}, p_{u2}, \dots, p_{uN}]^T \in \mathbb{R}^N$.
Expressing the summation in matrix-vector notation:
$$ \mathcal{L}(u_u) = (p_u - V u_u)^T C^u (p_u - V u_u) + \lambda u_u^T u_u $$
Differentiating with respect to $u_u$ and setting the gradient to zero:
$$ \frac{\partial \mathcal{L}}{\partial u_u} = -2 V^T C^u (p_u - V u_u) + 2 \lambda u_u = 0 $$
$$ \left( V^T C^u V + \lambda \mathbf{I}_k \right) u_u = V^T C^u p_u $$
Solving the linear system for the optimal user vector $u_u^*$:
$$ u_u^* = \left( V^T C^u V + \lambda \mathbf{I}_k \right)^{-1} V^T C^u p_u $$

##### 2. The $\mathcal{O}(|\mathcal{R}| k^2)$ Acceleration Trick
Computing $V^T C^u V$ directly requires multiplying an $N \times k$ matrix by an $N \times N$ matrix, costing $\mathcal{O}(N k^2)$ operations. Repeating this for all $M$ users would yield total computational complexity $\mathcal{O}(M N k^2)$, which is identical to dense factorization and computationally intractable for $M, N = 10^7$.

Hu, Koren, and Volinsky decomposed the diagonal matrix $C^u$ into the identity matrix plus a sparse difference matrix:
$$ C^u = \mathbf{I}_N + (C^u - \mathbf{I}_N) $$
Notice that $C^u - \mathbf{I}_N$ is non-zero *only* for the items user $u$ has actually interacted with ($r_{ui} > 0$):
$$ V^T C^u V = V^T \left( \mathbf{I}_N + (C^u - \mathbf{I}_N) \right) V = V^T V + V^T (C^u - \mathbf{I}_N) V $$
Observe that:
1. The matrix $V^T V \in \mathbb{R}^{k \times k}$ is completely independent of user $u$. It can be precomputed once per iteration in $\mathcal{O}(N k^2)$ time.
2. The matrix $C^u - \mathbf{I}_N$ contains only $n_u = |\{i : r_{ui} > 0\}|$ non-zero diagonal entries. Thus, $V^T (C^u - \mathbf{I}_N) V$ can be computed in $\mathcal{O}(n_u k^2)$ time.
3. Similarly, $p_u$ has non-zero entries only where $r_{ui} > 0$, so $V^T C^u p_u$ is computed in $\mathcal{O}(n_u k)$ time.

**Complexity Transformation:** The total cost to update all $M$ users collapses from $\mathcal{O}(M N k^2)$ to:
$$ \mathcal{O}\left( N k^2 + \sum_{u=1}^M (n_u k^2 + k^3) \right) = \mathcal{O}\left( |\mathcal{R}| k^2 + M k^3 \right) $$
Because the number of observed interactions $|\mathcal{R}| \ll M \times N$, this algebraic identity delivers a $1000\times$ speedup, enabling distributed training across clusters in minutes.

#### Justification & Alternatives
- **iALS versus SGD for Implicit Feedback**: In implicit collaborative filtering, every unobserved user-item pair is a potential negative sample. Standard Stochastic Gradient Descent requires negative sampling to approximate the objective, introducing sampling variance and hyperparameter sensitivity. In contrast, iALS computes exact closed-form ridge regressions over all $M \times N$ pairs in parallel, guaranteeing global convergence per alternating step with zero sampling noise.
- **Alternating Least Squares versus Deep Two-Tower Retrieval**: While modern deep neural networks capture rich categorical features, iALS provides an order-of-magnitude faster runtime and predictable training efficiency on pure collaborative matrix structures. In production architectures, iALS serves as a high-throughput, low-latency candidate generator or baseline prior before passing items to downstream cross-attention rankers.
- **Trade-off in Latency and Memory**: The primary trade-off in iALS is the $\mathcal{O}(k^3)$ matrix inversion per user. For large latent dimensions $k > 256$, inversion becomes the primary computational bottleneck. For real-time production serving, keeping $k \in [32, 128]$ guarantees sub-millisecond vector dot-product scoring.

---


## 2. Bayesian Personalized Ranking (BPR) & Pairwise AUC Maximization

### 2.1 Direct Optimization of Ranking Metrics

#### Real-World Problem Context
Pointwise regression losses (such as MSE in Matrix Factorization) assume that unobserved items have a target value of 0. However, in top-$N$ recommendation pipelines, users do not care about the absolute predicted score of an item; they only care that the items they will like are ranked above items they will ignore. Pointwise loss spends enormous capacity trying to fit negative items to 0 rather than preserving correct relative orderings. Bayesian Personalized Ranking (Rendle et al., 2009) directly optimizes the pairwise ranking criterion.

#### Mathematical Mechanism
Let $>_u$ denote a user-specific total ranking order over all items. Let dataset $\mathcal{D}_S$ consist of triplets $(u, i, j)$ where user $u$ interacted with item $i$, and item $j$ is an unobserved item:
$$ \mathcal{D}_S = \{ (u, i, j) \mid i \in \mathcal{I}_u^+ \land j \in \mathcal{I} \setminus \mathcal{I}_u^+ \} $$
The Bayesian maximum posterior formulation over model parameters $\Theta = (U, V)$ is:
$$ p(\Theta \mid >_u) \propto p(>_u \mid \Theta) p(\Theta) $$
Assuming individual user preferences are independent:
$$ \prod_{u \in \mathcal{U}} p(>_u \mid \Theta) = \prod_{(u, i, j) \in \mathcal{D}_S} p(i >_u j \mid \Theta) $$
The probability that user $u$ prefers item $i$ over item $j$ is modeled via the logistic sigmoid function over the real-valued score difference:
$$ p(i >_u j \mid \Theta) = \sigma\left( \hat{x}_{uij}(\Theta) \right) = \frac{1}{1 + e^{-\hat{x}_{uij}(\Theta)}} $$
where $\hat{x}_{uij} = \hat{x}_{ui} - \hat{x}_{uj} = u_u^T v_i - u_u^T v_j$.

```mermaid
graph LR
    subgraph "Pairwise Triplet (u, i, j)"
        User["User u"]
        Pos["Positive Item i (Interacted)"]
        Neg["Negative Item j (Unobserved)"]
        Diff["Margin Score: x̂_{uij} = u_u · v_i - u_u · v_j"]
        Sigmoid["Sigmoid: σ(x̂_{uij}) = 1 / (1 + e^{-x̂_{uij}})"]
        Loss["BPR Loss: -ln σ(x̂_{uij}) + (λ/2) ||Θ||^2"]
    end
    User --> Diff
    Pos --> Diff
    Neg --> Diff
    Diff --> Sigmoid --> Loss
```

##### 1. Maximizing the Area Under the ROC Curve (AUC)
The Area Under the ROC Curve for user $u$ is defined as:
$$ \text{AUC}(u) = \frac{1}{|\mathcal{I}_u^+| |\mathcal{I} \setminus \mathcal{I}_u^+|} \sum_{i \in \mathcal{I}_u^+} \sum_{j \in \mathcal{I} \setminus \mathcal{I}_u^+} \mathbb{I}(\hat{x}_{ui} > \hat{x}_{uj}) $$
The non-differentiable step indicator $\mathbb{I}(x > 0)$ is smoothed by the continuous sigmoid $\sigma(x)$. Maximizing the BPR posterior is mathematically equivalent to maximizing the smoothed Area Under the ROC Curve:
$$ \arg\max_\Theta \ln p(\Theta \mid >_u) = \arg\max_\Theta \sum_{(u, i, j) \in \mathcal{D}_S} \ln \sigma(\hat{x}_{uij}) - \frac{\lambda_\Theta}{2} \|\Theta\|^2 $$
The negative log-likelihood loss minimized during training is:
$$ \mathcal{L}_{\text{BPR}} = -\sum_{(u, i, j) \in \mathcal{D}_S} \ln \sigma(\hat{x}_{ui} - \hat{x}_{uj}) + \frac{\lambda_\Theta}{2} \left( \|u_u\|_2^2 + \|v_i\|_2^2 + \|v_j\|_2^2 \right) $$

##### 2. Stochastic Gradient Descent Updates
Compute the gradient with respect to parameter $\theta \in \Theta$:
$$ \frac{\partial \mathcal{L}_{\text{BPR}}}{\partial \theta} = -\frac{1}{\sigma(\hat{x}_{uij})} \cdot \sigma(\hat{x}_{uij})(1 - \sigma(\hat{x}_{uij})) \frac{\partial \hat{x}_{uij}}{\partial \theta} + \lambda_\theta \theta = -(1 - \sigma(\hat{x}_{uij})) \frac{\partial \hat{x}_{uij}}{\partial \theta} + \lambda_\theta \theta $$
Substituting the derivatives of $\hat{x}_{uij} = u_u^T (v_i - v_j)$:
$$ \frac{\partial \hat{x}_{uij}}{\partial u_u} = v_i - v_j, \quad \frac{\partial \hat{x}_{uij}}{\partial v_i} = u_u, \quad \frac{\partial \hat{x}_{uij}}{\partial v_j} = -u_u $$
The parameter update rules are:
$$ u_u \leftarrow u_u + \eta \left( \sigma(-\hat{x}_{uij}) (v_i - v_j) - \lambda_U u_u \right) $$
$$ v_i \leftarrow v_i + \eta \left( \sigma(-\hat{x}_{uij}) u_u - \lambda_V v_i \right) $$
$$ v_j \leftarrow v_j + \eta \left( -\sigma(-\hat{x}_{uij}) u_u - \lambda_V v_j \right) $$
**Insight:** If the model correctly ranks item $i$ far above item $j$ ($\hat{x}_{uij} \gg 0$), the error term $\sigma(-\hat{x}_{uij}) \to 0$, producing zero gradient update. Learning focuses entirely on borderline or violating pairs.

---

## 3. Time-Series Forecasting: Polynomial Lag Algebra & Stationarity

### 3.1 ARIMA Lag Operator Algebra & ADF Unit Root Testing

#### Real-World Problem Context
In financial algorithmic trading, cloud infrastructure capacity planning, and demand forecasting, non-stationary time series exhibit trends, seasonal cycles, and heteroskedasticity. Applying machine learning models directly to non-stationary data causes *spurious regression*: high $R^2$ scores driven by shared time trends rather than causal signals. 

To build stable predictive pipelines, time series must be made stationary through difference operators and tested via the Augmented Dickey-Fuller (ADF) test before entering ARIMA or transformer backbones.

#### Mathematical Mechanism
Define the backshift (lag) operator $L$ acting on time series $X_t$:
$$ L^k X_t = X_{t-k}, \quad \text{for } k \in \mathbb{Z}^+ $$
The first difference operator is defined as $\nabla = 1 - L$:
$$ \nabla X_t = (1 - L) X_t = X_t - X_{t-1} $$
Higher-order differencing of order $d$ is:
$$ \nabla^d X_t = (1 - L)^d X_t = \sum_{k=0}^d (-1)^k \binom{d}{k} X_{t-k} $$

##### 1. General ARIMA(p, d, q) Formulation
An Autoregressive Integrated Moving Average process $\text{ARIMA}(p, d, q)$ is defined by the polynomial equation:
$$ \Phi(L) (1 - L)^d X_t = c + \Theta(L) \epsilon_t $$
where:
- $\Phi(L) = 1 - \sum_{i=1}^p \phi_i L^i$ is the autoregressive polynomial of order $p$,
- $\Theta(L) = 1 + \sum_{j=1}^q \theta_j L^j$ is the moving average polynomial of order $q$,
- $\epsilon_t \sim \text{WN}(0, \sigma^2)$ is zero-mean Gaussian white noise.

**Stationarity & Invertibility Conditions:**
1. The differenced series $Y_t = (1 - L)^d X_t$ is strictly causal and stationary if and only if all complex roots of the characteristic polynomial $\Phi(z) = 0$ lie strictly outside the unit circle in the complex plane:
   $$ |z| > 1 \quad \forall z \in \mathbb{C} \text{ such that } \Phi(z) = 0 $$
2. The process is invertible (can be uniquely represented as an infinite AR process) if and only if all roots of $\Theta(z) = 0$ lie outside the unit circle:
   $$ |z| > 1 \quad \forall z \in \mathbb{C} \text{ such that } \Theta(z) = 0 $$

##### 2. The Augmented Dickey-Fuller (ADF) Unit Root Test
To determine if a time series possesses a unit root ($|z| = 1$), the ADF regression is estimated via Ordinary Least Squares:
$$ \Delta X_t = \alpha + \beta t + \gamma X_{t-1} + \sum_{s=1}^k \delta_s \Delta X_{t-s} + \epsilon_t $$
where:
- $\alpha$ is a drift constant, $\beta t$ is a deterministic linear time trend,
- $\gamma = \phi_1 - 1$ is the coefficient of interest,
- $\sum_{s=1}^k \delta_s \Delta X_{t-s}$ controls for higher-order serial autocorrelation.

The statistical hypotheses are:
$$ H_0: \gamma = 0 \quad (\text{Unit root exists } \implies \text{Series is non-stationary}) $$
$$ H_1: \gamma < 0 \quad (\text{No unit root } \implies \text{Series is stationary}) $$
The test statistic is the $t$-ratio:
$$ \text{DF}_\tau = \frac{\hat{\gamma}}{\text{SE}(\hat{\gamma})} $$
**Critical Statistical Justification:** Under the null hypothesis $H_0: \gamma = 0$, the $t$-ratio does *not* follow a Student's $t$-distribution because $X_{t-1}$ is non-stationary ($\mathcal{O}(T)$ variance). Instead, it asymptotically follows the Dickey-Fuller distribution, expressed as a functional of standard Brownian motion $W(r)$:
$$ \text{DF}_\tau \xrightarrow{d} \frac{\frac{1}{2} (W(1)^2 - 1) - W(1) \int_0^1 W(r) dr}{\sqrt{\int_0^1 W(r)^2 dr - \left( \int_0^1 W(r) dr \right)^2}} $$
If $\text{DF}_\tau < \text{Critical Value}_{0.05}$ (e.g., $-2.86$ for no-trend model), we reject the null hypothesis and confirm stationarity.

---

## 4. Spectral Decomposition: Fourier & Wavelet Multi-Resolution Analysis

### 4.1 From Global Frequencies to Localized Time-Frequency Atoms

#### Real-World Problem Context
Complex time series (e.g., electricity load profiles, stock market volatility, high-frequency telemetry) exhibit non-stationary multi-scale patterns: slow annual trends, sharp weekly cycles, and instantaneous flash crashes. 

The standard Discrete Fourier Transform (DFT) maps signals into sinusoidal basis functions spanning infinite time. While DFT accurately detects permanent global frequencies, it completely destroys time localization (Heisenberg-Gabor uncertainty): it cannot identify *when* a high-frequency transient spike occurred. Wavelet Multi-Resolution Analysis (MRA) resolves this by decomposing signals using localized scale-and-translation wavelets.

#### Mathematical Mechanism
##### 1. Continuous and Discrete Wavelet Transform
Let $\psi(t) \in L^2(\mathbb{R})$ denote the mother wavelet, satisfying the admissibility condition $\int_{-\infty}^\infty \psi(t) dt = 0$.
The family of dilated and translated wavelets is:
$$ \psi_{a, b}(t) = \frac{1}{\sqrt{|a|}} \psi\left( \frac{t - b}{a} \right) $$
where $a > 0$ is the scale parameter (inverse frequency) and $b \in \mathbb{R}$ is the time shift.
The Continuous Wavelet Transform (CWT) is:
$$ W(a, b) = \int_{-\infty}^\infty X(t) \psi_{a, b}^*(t) dt $$

##### 2. Mallat's Pyramid Algorithm (Filter Banks)
In production processing, the Discrete Wavelet Transform (DWT) uses dyadic scales $a = 2^j$ and translations $b = k 2^j$. Mallat (1989) proved that DWT decomposes a discrete signal $x \in \mathbb{R}^N$ via a cascading quadrature mirror filter bank:
- Low-pass scaling filter $h[n]$: yields approximation coefficients $A_j$ (macro trend).
- High-pass wavelet filter $g[n] = (-1)^n h[1 - n]$: yields detail coefficients $D_j$ (localized fluctuations).

At each decomposition level $j$:
$$ A_j[k] = \sum_{n} x[n] h[2k - n], \quad D_j[k] = \sum_{n} x[n] g[2k - n] $$
This multi-resolution decomposition runs in $\mathcal{O}(N)$ linear time, which is strictly faster than the Fast Fourier Transform ($\mathcal{O}(N \log N)$), providing localized feature extraction for downstream neural forecasters.

---

## 5. System Integration & Algorithmic Implementation

#### System Integration
In an enterprise recommendation and forecasting pipeline (e.g., retail demand forecasting and personalized recommendations):
1. **Time-Series Ingestion**: Telemetry passes through an ADF stationarity check; non-stationary series undergo automated differencing $\nabla^d$.
2. **Spectral Preprocessor**: DWT decomposes seasonal signals into multi-scale trend and residual streams.
3. **Recommender Engine**: Implicit ALS updates user and item vectors on streaming interaction events using the $V^T V$ caching optimization.

### Complete Python Implementation: Implicit ALS Solver & ADF Unit Root Test

```python
"""
Production-grade implementations of:
1. Implicit Alternating Least Squares (iALS) with O(|R| k^2) acceleration.
2. Augmented Dickey-Fuller (ADF) stationarity regression test.
"""

from __future__ import annotations
from typing import Tuple
import numpy as np


class ImplicitALSSolver:
    def __init__(self, num_factors: int = 16, regularization: float = 0.05, alpha: float = 20.0):
        self.k = num_factors
        self.lambda_reg = regularization
        self.alpha = alpha

    def fit(
        self,
        interactions: np.ndarray,
        num_users: int,
        num_items: int,
        iterations: int = 10,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Fits low-rank user and item factor matrices using implicit feedback ALS.
        Uses the algebraic trick: V^T C^u V = V^T V + V^T (C^u - I) V
        """
        np.random.seed(42)
        # Initialize latent factor matrices
        U = np.random.normal(0, 0.01, (num_users, self.k))
        V = np.random.normal(0, 0.01, (num_items, self.k))

        # Build sparse interaction lookup
        user_records = [[] for _ in range(num_users)]
        item_records = [[] for _ in range(num_items)]
        for u, i, r in interactions:
            user_records[int(u)].append((int(i), float(r)))
            item_records[int(i)].append((int(u), float(r)))

        eye_k = self.lambda_reg * np.eye(self.k)

        for it in range(iterations):
            # 1. Update Users: Precompute V^T V
            V_t_V = V.T @ V
            for u in range(num_users):
                if not user_records[u]:
                    continue
                # Compute A = V^T V + V^T (C^u - I) V
                A = V_t_V + eye_k
                b = np.zeros(self.k)
                for i, r in user_records[u]:
                    c_ui = 1.0 + self.alpha * r
                    v_i = V[i]
                    A += (c_ui - 1.0) * np.outer(v_i, v_i)
                    b += c_ui * v_i  # Since p_ui = 1
                U[u] = np.linalg.solve(A, b)

            # 2. Update Items: Precompute U^T U
            U_t_U = U.T @ U
            for i in range(num_items):
                if not item_records[i]:
                    continue
                A = U_t_U + eye_k
                b = np.zeros(self.k)
                for u, r in item_records[i]:
                    c_ui = 1.0 + self.alpha * r
                    u_u = U[u]
                    A += (c_ui - 1.0) * np.outer(u_u, u_u)
                    b += c_ui * u_u
                V[i] = np.linalg.solve(A, b)

        return U, V


def augmented_dickey_fuller_test(
    series: np.ndarray,
    max_lags: int = 1,
) -> Tuple[float, bool]:
    """
    Computes ADF unit root test statistic:
    delta X_t = alpha + gamma * X_{t-1} + sum delta_s * delta X_{t-s}
    Returns test statistic and boolean indicating stationarity at 5% level.
    """
    n = len(series)
    diff = np.diff(series)
    
    # Target variable: Delta X_t
    y = diff[max_lags:]
    
    # Construct design matrix: [1, X_{t-1}, Delta X_{t-1}]
    X_lag1 = series[max_lags:-1]
    X_diff_lags = [diff[max_lags - s - 1 : -s - 1] for s in range(max_lags)]
    
    design_matrix = np.column_stack([np.ones(len(y)), X_lag1] + X_diff_lags)
    
    # OLS Solution: beta_hat = (X^T X)^{-1} X^T y
    beta_hat = np.linalg.lstsq(design_matrix, y, rcond=None)[0]
    residuals = y - design_matrix @ beta_hat
    
    # Standard error of gamma (coefficient of X_{t-1}, column index 1)
    sigma_sq = np.sum(residuals**2) / (len(y) - design_matrix.shape[1])
    var_beta = sigma_sq * np.linalg.inv(design_matrix.T @ design_matrix)
    se_gamma = np.sqrt(var_beta[1, 1])
    
    adf_stat = beta_hat[1] / se_gamma
    
    # Critical value at alpha = 0.05 without trend is approximately -2.86
    critical_val_5pct = -2.86
    is_stationary = adf_stat < critical_val_5pct
    return float(adf_stat), is_stationary


# Self-contained verification harness
if __name__ == "__main__":
    # 1. Test Implicit ALS
    # 5 users, 5 items, sparse interactions
    dummy_interactions = np.array([
        [0, 0, 1.0], [0, 1, 2.0],
        [1, 1, 3.0], [1, 2, 1.0],
        [2, 3, 4.0], [3, 4, 2.0],
    ])
    solver = ImplicitALSSolver(num_factors=4, regularization=0.01, alpha=10.0)
    U_factors, V_factors = solver.fit(dummy_interactions, num_users=5, num_items=5, iterations=5)
    print("iALS user factor shape:", U_factors.shape)
    print("iALS item factor shape:", V_factors.shape)
    assert U_factors.shape == (5, 4) and V_factors.shape == (5, 4)
    
    # 2. Test ADF Stationarity
    np.random.seed(42)
    # Generate non-stationary random walk: X_t = X_{t-1} + noise
    random_walk = np.cumsum(np.random.randn(200))
    # Generate stationary white noise
    white_noise = np.random.randn(200)
    
    stat_rw, is_stat_rw = augmented_dickey_fuller_test(random_walk, max_lags=1)
    stat_wn, is_stat_wn = augmented_dickey_fuller_test(white_noise, max_lags=1)
    
    print(f"ADF Random Walk stat: {stat_rw:.3f} (Is stationary: {is_stat_rw})")
    print(f"ADF White Noise stat: {stat_wn:.3f} (Is stationary: {is_stat_wn})")
    assert not is_stat_rw, "Random walk must be identified as non-stationary!"
    assert is_stat_wn, "White noise must be identified as stationary!"
    print("RecSys & Time-Series verification passed successfully.")
```
