# CS-22: Logistic Regression — Generalized Linear Models, Maximum Likelihood & Decision Boundaries

> **Formal Title:** Binary and Multinomial Classification: Logit Link, Convex Optimization, and Calibration Theory  
> **Domain Phase:** Phase 4: Classical Machine Learning & XAI  
> **Target Audience:** Senior ML Engineers, Quantitative Analysts, and Production System Architects  
> **Estimated Reading Time:** 45 minutes  
> **Companion Notebook:** `curriculum/deep_dives/notebooks/CS-22_logistic_regression.ipynb`

---

## Executive Summary & High-Level Architecture

### The ELI5 Mental Model
Imagine you are an emergency room physician trying to predict whether a patient with specific vital signs needs immediate intensive care (Yes = 1, No = 0).

If you fit a straight ruler through historical patient data (Standard Linear Regression), the line will inevitably extend to absurd extremes: for an exceptionally ill patient, the ruler might predict a probability of $+180\%$, while for a healthy runner, it might predict $-40\%$. Furthermore, a single outlier patient with extreme blood pressure tilts the entire ruler, altering the diagnosis for everyone else in the hospital.

**Logistic Regression** bends that rigid straight ruler into an elegant, smooth S-shaped curve (the **Sigmoid**). No matter how extreme the patient's vitals are, the S-curve gracefully squashes the score strictly between $0.0$ ($0\%$ probability) and $1.0$ ($100\%$ probability). It models the natural logarithm of the *odds* of an event, providing a mathematically rigorous, probabilistic decision boundary that remains rock-solid in production.

### The 30,000-Foot System Perspective
Logistic Regression belongs to the family of **Generalized Linear Models (GLMs)** formulated by Nelder and Wedderburn (1972). It models a binary target $y \in \{0, 1\}$ conditioned on feature vector $\mathbf{x} \in \mathbb{R}^D$ as a Bernoulli trial:
$$ y | \mathbf{x} \sim \text{Bernoulli}(p), \quad \text{where } p = P(Y = 1 | \mathbf{x}) $$

The linear predictor $\eta = \mathbf{w}^T\mathbf{x} + b$ maps the unbounded Euclidean feature space $\mathbb{R}^D$ to the log-odds (the **logit** link function):
$$ \text{logit}(p) = \ln\left( \frac{p}{1 - p} \right) = \mathbf{w}^T\mathbf{x} + b $$

Inverting the logit link yields the **logistic sigmoid** response function:
$$ p = \sigma(\mathbf{w}^T\mathbf{x} + b) = \frac{1}{1 + e^{-(\mathbf{w}^T\mathbf{x} + b)}} $$

Because the Bernoulli variance $\text{Var}(y | \mathbf{x}) = p(1 - p)$ depends intrinsically on the mean, Ordinary Least Squares cannot be applied. Instead, the model parameters $\mathbf{w}$ are estimated via **Maximum Likelihood Estimation (MLE)**, minimizing the **Binary Cross-Entropy (Log-Loss)**.

```mermaid
flowchart TD
    subgraph FeatureSpace ["Input Space & Linear Combination"]
        InputVector["Feature Vector: x in R^D<br>Weight Vector: w in R^D"]
        LinearScore["Log-Odds / Logit Link:<br>z = w^T x + b<br>(-inf < z < +inf)"]
        InputVector --> LinearScore
    end

    subgraph ActivationSquashing ["Probability Mapping & Response"]
        SigmoidActivation["Sigmoid Function:<br>sigma(z) = 1 / (1 + e^-z)<br>(0.0 < p < 1.0)"]
        LinearScore --> SigmoidActivation
    end

    subgraph LossLandscape ["Convex Optimization Engine"]
        LogLoss["Binary Cross-Entropy Loss:<br>L(w) = -(1/N) sum [y ln(p) + (1-y) ln(1-p)]"]
        GradientHessian["Gradient: g = (1/N) X^T (p - y)<br>Hessian: H = (1/N) X^T S X (Strictly Convex)"]
        Solvers["Optimization Solvers:<br>1. Newton-Raphson / IRLS (O(D^3))<br>2. L-BFGS / SAGA (O(D))"]

        SigmoidActivation --> LogLoss
        LogLoss --> GradientHessian
        GradientHessian --> Solvers
    end

    subgraph DecisionServing ["Inference & Production Serving"]
        DecisionRule["Threshold Discriminator:<br>y_hat = 1 if p >= tau else 0"]
        Calibration["Calibration Engine:<br>Platt Scaling / Brier Score Audit"]
        ServingEngine["Ultra-Fast Dot Product Engine:<br>tau_boundary: w^T x + b = ln(tau / (1-tau))"]

        Solvers --> DecisionRule
        DecisionRule --> Calibration
        Calibration --> ServingEngine
    end
```

---

## Motivation & First-Principles Intuition

### The Three Fatal Flaws of Linear Regression for Classification
Attempting to model binary classification tasks with Ordinary Least Squares ($y = \mathbf{w}^T\mathbf{x} + \epsilon$) violates the core foundations of statistical estimation:

1. **Unbounded Probability Violation**: Linear regression produces unbounded output predictions $\hat{y} \in (-\infty, +\infty)$. Predicting $P(Y = 1) = 1.45$ or $-0.28$ is mathematically meaningless, corrupting risk calculations, cost-benefit matrices, and downstream automated bidding systems.
2. **Severe Heteroscedasticity**: The variance of a binary Bernoulli variable is $\text{Var}(y | \mathbf{x}) = \pi(\mathbf{x})(1 - \pi(\mathbf{x}))$. As features vary, the conditional variance inherently changes from $0.25$ (when $\pi = 0.5$) down to $0$ (when $\pi \to 0$ or $1$). This directly violates the Gauss-Markov homoscedasticity assumption, rendering OLS standard errors and hypothesis tests invalid.
3. **Hyperplane Distortion under Outlier Distance**: In OLS, points that are "too correct" (e.g., a strongly positive observation where $\mathbf{w}^T\mathbf{x} = 10.0$) incur a massive squared residual penalty $(1 - 10)^2 = 81$. The OLS hyperplane rotates to accommodate these distant points, shifting the $0.5$ decision threshold and misclassifying points near the boundary.

### The Breakthrough: Before vs. After
The table below contrasts naive Linear Regression against Logistic Regression and Generalized Linear Models.

| Dimension / Capability | Linear Regression (OLS) | Logistic Regression (GLM) | Softmax / Multinomial Logistic |
| :--- | :--- | :--- | :--- |
| **Target Domain** | Continuous scalars $y \in \mathbb{R}$. | Binary categorical $y \in \{0, 1\}$. | Multi-class categorical $y \in \{1, \dots, K\}$. |
| **Output Range** | Unbounded: $(-\infty, +\infty)$. | Strictly bounded probability: $[0, 1]$. | Probability simplex: $\sum_{k=1}^K p_k = 1, p_k \ge 0$. |
| **Link Function** | Identity link: $\eta = \mu$. | Logit link: $\eta = \ln\left(\frac{\mu}{1 - \mu}\right)$. | Generalized logit / Softmax link. |
| **Loss Function** | Mean Squared Error (MSE). | Binary Cross-Entropy (Log-Loss). | Categorical Cross-Entropy. |
| **Optimization Surface** | Quadratic (Closed-form OLS). | Strictly convex (Iterative numerical MLE). | Strictly convex (Iterative numerical MLE). |
| **Coefficient Meaning** | $\Delta y$ per unit change in $x_j$. | Multiplicative change in **Odds Ratio** $e^{\beta_j}$. | Multiplicative change in Relative Risk Ratio $e^{\beta_{jk}}$. |

---

## First-Principles Mathematical Formulation

### 1. The Sigmoid Function and its Unique Derivative
The standard logistic sigmoid function is defined as:
$$ \sigma(z) = \frac{1}{1 + e^{-z}} = \frac{e^z}{1 + e^z} $$

#### Derivation of the Sigmoid Derivative:
Using the quotient rule:
$$ \frac{d}{dz}\sigma(z) = \frac{d}{dz}\left( (1 + e^{-z})^{-1} \right) = -1(1 + e^{-z})^{-2} \cdot (-e^{-z}) = \frac{e^{-z}}{(1 + e^{-z})^2} $$
Rewrite this product into two factors:
$$ \frac{d}{dz}\sigma(z) = \left(\frac{1}{1 + e^{-z}}\right) \cdot \left(\frac{e^{-z}}{1 + e^{-z}}\right) = \sigma(z) \cdot \left(\frac{(1 + e^{-z}) - 1}{1 + e^{-z}}\right) = \sigma(z)(1 - \sigma(z)) $$
$$ \boxed{\sigma'(z) = \sigma(z)(1 - \sigma(z))} $$
This elegant property means the gradient of the sigmoid can be evaluated directly from its forward output with zero exponential re-computations.

### 2. Maximum Likelihood Estimation & Binary Cross-Entropy
Given a dataset of $N$ independent observations $\mathcal{D} = \{(\mathbf{x}_i, y_i)\}_{i=1}^N$ where $y_i \in \{0, 1\}$, the probability of observing label $y_i$ given $\mathbf{x}_i$ is:
$$ P(Y = y_i | \mathbf{x}_i) = p_i^{y_i} (1 - p_i)^{1 - y_i} $$
where $p_i = \sigma(\mathbf{w}^T\mathbf{x}_i) = \frac{1}{1 + e^{-\mathbf{w}^T\mathbf{x}_i}}$.

Because observations are drawn independently, the joint likelihood across the dataset is:
$$ \mathcal{L}(\mathbf{w}) = \prod_{i=1}^N P(Y = y_i | \mathbf{x}_i) = \prod_{i=1}^N p_i^{y_i} (1 - p_i)^{1 - y_i} $$

Taking the natural logarithm yields the **Log-Likelihood**:
$$ \ell(\mathbf{w}) = \ln \mathcal{L}(\mathbf{w}) = \sum_{i=1}^N \left[ y_i \ln p_i + (1 - y_i) \ln(1 - p_i) \right] $$

In machine learning, we frame estimation as minimizing the negative average log-likelihood, known as the **Binary Cross-Entropy (Log-Loss)**:
$$ \boxed{\mathcal{J}(\mathbf{w}) = -\frac{1}{N} \ell(\mathbf{w}) = -\frac{1}{N} \sum_{i=1}^N \left[ y_i \ln p_i + (1 - y_i) \ln(1 - p_i) \right]} $$

### 3. Gradient Vector Derivation
Let $z_i = \mathbf{w}^T\mathbf{x}_i$. Applying the chain rule to compute the partial derivative with respect to weight $w_j$:
$$ \frac{\partial \mathcal{J}}{\partial w_j} = -\frac{1}{N}\sum_{i=1}^N \left[ \frac{y_i}{p_i}\frac{\partial p_i}{\partial z_i}\frac{\partial z_i}{\partial w_j} - \frac{1 - y_i}{1 - p_i}\frac{\partial p_i}{\partial z_i}\frac{\partial z_i}{\partial w_j} \right] $$
Using $\frac{\partial p_i}{\partial z_i} = p_i(1 - p_i)$ and $\frac{\partial z_i}{\partial w_j} = x_{ij}$:
$$ \frac{\partial \mathcal{J}}{\partial w_j} = -\frac{1}{N}\sum_{i=1}^N \left[ \frac{y_i}{p_i} p_i(1 - p_i) x_{ij} - \frac{1 - y_i}{1 - p_i} p_i(1 - p_i) x_{ij} \right] $$
$$ \frac{\partial \mathcal{J}}{\partial w_j} = -\frac{1}{N}\sum_{i=1}^N \left[ y_i(1 - p_i)x_{ij} - (1 - y_i)p_i x_{ij} \right] = -\frac{1}{N}\sum_{i=1}^N (y_i - y_i p_i - p_i + y_i p_i) x_{ij} $$
$$ \frac{\partial \mathcal{J}}{\partial w_j} = \frac{1}{N}\sum_{i=1}^N (p_i - y_i) x_{ij} $$

In compact matrix notation:
$$ \boxed{\nabla_{\mathbf{w}}\mathcal{J}(\mathbf{w}) = \frac{1}{N}\mathbf{X}^T(\mathbf{p} - \mathbf{y})} $$
Notice the remarkable mathematical symmetry: this gradient vector is structurally identical to the OLS gradient, replacing continuous residual $\hat{\mathbf{y}} - \mathbf{y}$ with probability error $\mathbf{p} - \mathbf{y}$.

### 4. Hessian Matrix & Proof of Strict Convexity
Taking the second derivative with respect to weight $w_k$:
$$ \frac{\partial^2 \mathcal{J}}{\partial w_j \partial w_k} = \frac{1}{N}\sum_{i=1}^N \frac{\partial p_i}{\partial w_k} x_{ij} = \frac{1}{N}\sum_{i=1}^N p_i(1 - p_i) x_{ik} x_{ij} $$

In matrix notation, let $\mathbf{S} \in \mathbb{R}^{N \times N}$ be the diagonal weight matrix with entries $S_{ii} = p_i(1 - p_i)$:
$$ \boxed{\mathbf{H} = \nabla_{\mathbf{w}}^2 \mathcal{J}(\mathbf{w}) = \frac{1}{N}\mathbf{X}^T\mathbf{S}\mathbf{X}} $$

#### Proof of Convexity:
For any non-zero vector $\mathbf{v} \in \mathbb{R}^D$:
$$ \mathbf{v}^T \mathbf{H} \mathbf{v} = \frac{1}{N} \mathbf{v}^T (\mathbf{X}^T\mathbf{S}\mathbf{X}) \mathbf{v} = \frac{1}{N} (\mathbf{X}\mathbf{v})^T \mathbf{S} (\mathbf{X}\mathbf{v}) $$
Let $\mathbf{u} = \mathbf{X}\mathbf{v} \in \mathbb{R}^N$. Then:
$$ \mathbf{v}^T \mathbf{H} \mathbf{v} = \frac{1}{N} \sum_{i=1}^N S_{ii} u_i^2 = \frac{1}{N} \sum_{i=1}^N p_i(1 - p_i) u_i^2 $$
Because the sigmoid output $p_i \in (0, 1)$, the variance factor $p_i(1 - p_i) > 0$ for all finite $\mathbf{w}^T\mathbf{x}_i$. 
Since $u_i^2 \ge 0$, the sum is strictly non-negative: $\mathbf{v}^T \mathbf{H} \mathbf{v} \ge 0$.
If $\mathbf{X}$ has full column rank, $\mathbf{X}\mathbf{v} \ne \mathbf{0}$, guaranteeing $\mathbf{v}^T \mathbf{H} \mathbf{v} > 0$.
**Conclusion**: The Hessian $\mathbf{H}$ is strictly positive definite everywhere. The Binary Cross-Entropy loss is **strictly convex**, guaranteeing that any local minimum is the unique global minimum, and optimization cannot become trapped in spurious local minima.

### 5. Iteratively Reweighted Least Squares (IRLS)
The Newton-Raphson update rule for minimizing $\mathcal{J}(\mathbf{w})$ is:
$$ \mathbf{w}^{(t+1)} = \mathbf{w}^{(t)} - \mathbf{H}^{-1} \nabla \mathcal{J} = \mathbf{w}^{(t)} - (\mathbf{X}^T\mathbf{S}_t\mathbf{X})^{-1} \mathbf{X}^T(\mathbf{p}_t - \mathbf{y}) $$
Rewriting into a weighted least squares form:
$$ \mathbf{w}^{(t+1)} = (\mathbf{X}^T\mathbf{S}_t\mathbf{X})^{-1} \left( \mathbf{X}^T\mathbf{S}_t\mathbf{X}\mathbf{w}^{(t)} - \mathbf{X}^T(\mathbf{p}_t - \mathbf{y}) \right) = (\mathbf{X}^T\mathbf{S}_t\mathbf{X})^{-1} \mathbf{X}^T\mathbf{S}_t \left( \mathbf{X}\mathbf{w}^{(t)} - \mathbf{S}_t^{-1}(\mathbf{p}_t - \mathbf{y}) \right) $$
Let $\mathbf{z}_t = \mathbf{X}\mathbf{w}^{(t)} - \mathbf{S}_t^{-1}(\mathbf{p}_t - \mathbf{y})$ be the **adjusted response vector**. Then:
$$ \boxed{\mathbf{w}^{(t+1)} = (\mathbf{X}^T\mathbf{S}_t\mathbf{X})^{-1}\mathbf{X}^T\mathbf{S}_t\mathbf{z}_t} $$
At each iteration, Newton-Raphson solves a Weighted Least Squares regression problem where observations closer to the decision boundary ($p_i \approx 0.5$, maximum variance $S_{ii} \approx 0.25$) receive the highest weight.

### 6. Mathematical Notation Glossary

| Symbol | Mathematical Definition | Concrete System Meaning |
| :--- | :--- | :--- |
| $\sigma(z)$ | $\frac{1}{1 + e^{-z}}$ | Logistic sigmoid mapping real line $\mathbb{R}$ to probability $[0, 1]$. |
| $\text{logit}(p)$ | $\ln\left(\frac{p}{1 - p}\right)$ | Natural log of odds ratio (inverse sigmoid). |
| $\mathbf{w} \in \mathbb{R}^D$ | Model parameter vector | Feature weights defining orientation of separating hyperplane. |
| $p_i \in (0, 1)$ | $\sigma(\mathbf{w}^T\mathbf{x}_i + b)$ | Predicted probability that sample $i$ belongs to positive class. |
| $\text{OR}_j$ | $\exp(w_j)$ | **Odds Ratio**: Factor by which odds multiply per unit increase in $x_j$. |
| $\mathbf{S} \in \mathbb{R}^{N \times N}$ | $\text{diag}(p_i(1 - p_i))$ | Diagonal weighting matrix of Bernoulli variances in Hessian. |
| $\mathbf{H} \in \mathbb{R}^{D \times D}$ | $\frac{1}{N}\mathbf{X}^T\mathbf{S}\mathbf{X}$ | Exact Hessian matrix governing Newton-Raphson curvature. |
| $C \in \mathbb{R}^+$ | Inverse regularization parameter: $C = \frac{1}{\lambda}$ | Hyperparameter governing capacity ($C \to \infty$ is unregularized). |
| $\tau \in (0, 1)$ | Classification decision threshold | Cutoff threshold (default $\tau = 0.5$) mapping probabilities to binary labels. |

---

## Algorithmic Mechanics & Computational Workflow

### Execution Workflow of Iteratively Reweighted Least Squares (IRLS)
The dataflow diagram below traces the iterative Newton-Raphson optimization sequence:

```mermaid
flowchart LR
    A["Initialize Weights w_0 = 0"] --> B["Compute Linear Logits:<br>z = X w"]
    B --> C["Compute Sigmoid Probs:<br>p = sigma(z)"]
    C --> D["Evaluate Bernoulli Variance:<br>S_ii = p_i(1 - p_i)"]
    D --> E["Calculate Gradient & Hessian:<br>g = X^T(p - y)<br>H = X^T S X + lambda I"]
    E --> F["Solve Linear System:<br>Delta w = H^(-1) g"]
    F --> G["Update Parameters:<br>w = w - Delta w"]
    G --> H{"Converged?<br>||Delta w|| < tol"}
    H -- No --> B
    H -- Yes --> I["Final Calibrated Weights w*"]

    classDef proc fill:#e0f2fe,stroke:#0284c7,stroke-width:2px;
    class A,B,C,D,E,F,G,I proc;
```

### Pure NumPy Vectorized Implementation: IRLS with L2 Regularization
The following production-ready class implements Logistic Regression from first principles using Newton-Raphson with exact Hessian inversion and L2 regularization:

```python
import numpy as np

class ScratchLogisticRegression:
    '''
    Industrial-grade Logistic Regression solver implementing Newton-Raphson / IRLS
    with L2 Tikhonov Regularization. Pure NumPy implementation.
    '''
    def __init__(self, C: float = 1.0, max_iter: int = 50, tol: float = 1e-6):
        self.C = C  # C = 1 / lambda
        self.max_iter = max_iter
        self.tol = tol
        self.weights_ = None

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        # Numerically stable sigmoid preventing overflow
        return np.where(z >= 0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))

    def fit(self, X: np.ndarray, y: np.ndarray):
        n_samples, n_features = X.shape
        # Add column of ones for intercept
        X_aug = np.column_stack([np.ones(n_samples), X])
        d_aug = n_features + 1
        
        # Regularization parameter lambda = 1 / C (do not regularize intercept)
        reg_lambda = 1.0 / self.C if self.C > 0 else 0.0
        reg_matrix = reg_lambda * np.eye(d_aug)
        reg_matrix[0, 0] = 0.0  # Zero penalty on bias
        
        w = np.zeros(d_aug)
        
        for iteration in range(self.max_iter):
            z = X_aug @ w
            p = self._sigmoid(z)
            
            # 1. Gradient: g = (1/N) X^T (p - y) + lambda * w
            grad = (X_aug.T @ (p - y)) / n_samples + (reg_matrix @ w) / n_samples
            
            # 2. Diagonal weights S_ii = p_i * (1 - p_i)
            # Clip variances to prevent divide-by-zero on perfect predictions
            s_diag = np.clip(p * (1.0 - p), 1e-12, 0.25)
            
            # 3. Hessian: H = (1/N) X^T S X + lambda * I
            # Efficient vectorized computation without materializing N x N diagonal matrix
            H = (X_aug.T * s_diag) @ X_aug / n_samples + reg_matrix / n_samples
            
            # 4. Newton-Raphson update step: delta_w = H^(-1) g
            delta_w = np.linalg.solve(H, grad)
            w -= delta_w
            
            if np.linalg.norm(delta_w) < self.tol:
                break
                
        self.intercept_ = w[0]
        self.coef_ = w[1:]
        self.weights_ = w
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_aug = np.column_stack([np.ones(len(X)), X])
        p1 = self._sigmoid(X_aug @ self.weights_)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)
```

---

## Real-World Architecture & Engineering Implementation

### Optimization Solver Selection in Production
Choosing the appropriate numerical optimization solver in production libraries (Scikit-Learn, PyTorch, cuML) depends heavily on data sparsity and dimensionality:

1. **Newton-Raphson / Newton-CG**:
   - Inverts the exact $D \times D$ Hessian ($\mathcal{O}(D^3)$ FLOPs per step).
   - *Best for*: Small to medium feature spaces ($D < 2,000$). Converges quadratically in fewer than 10 iterations.
2. **L-BFGS (Limited-Memory BFGS)**:
   - Approximates the inverse Hessian using the last $m$ gradient differences ($\mathcal{O}(m D)$ memory).
   - *Best for*: Dense features, medium to large datasets ($D < 100,000$). Scikit-Learn's default solver.
3. **LIBLINEAR (Coordinate Descent)**:
   - Updates one weight coordinate at a time.
   - *Best for*: Large datasets with $L_1$ penalty; does not scale to multi-core architectures effectively.
4. **SAGA (Stochastic Average Gradient Amortized)**:
   - Fast incremental gradient algorithm with variance reduction.
   - *Best for*: Ultra-large sparse datasets ($N > 10^7, D > 10^6$) with elastic-net penalties ($L_1 + L_2$).

### Probability Calibration: Platt Scaling & Isotonic Regression
In risk-critical applications (credit scoring, clinical triage, real-time ad bidding), raw model outputs $p = \sigma(\mathbf{w}^T\mathbf{x})$ must reflect true empirical frequencies:
$$ P(Y = 1 | p = 0.80) = 0.80 $$
When classes are imbalanced or models are regularized with heavy $L_2$ penalties, probabilities are pushed toward the center, corrupting calibration.

- **Platt Scaling**: Fits a post-hoc univariate logistic regression on top of uncalibrated model decision margins $f(x)$:
  $$ P(Y = 1 | f) = \frac{1}{1 + \exp(A \cdot f(x) + B)} $$
- **Isotonic Regression**: Fits a non-parametric piecewise-constant isotonic step function minimizing $\sum (y_i - \hat{p}_i)^2$ under monotonicity constraint $\hat{p}_i \le \hat{p}_j$ for $f_i \le f_j$.
- **Audit Metric (Brier Score)**: Evaluates mean squared difference between predicted probabilities and binary outcomes:
  $$ \text{Brier} = \frac{1}{N} \sum_{i=1}^N (p_i - y_i)^2 \quad (\text{lower is better, } 0.0 \text{ is perfect}) $$

---

## Comparative Decision Matrix & Trade-Off Analysis

| Classifier | Mathematical Decision Boundary | Interpretability Mechanism | High-Dim Sparsity Handling | Calibration Out-of-the-Box | Training Asymptotics | Inference Asymptotics |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Logistic Regression** | Linear hyperplane: $\mathbf{w}^T\mathbf{x} + b = 0$ | Explicit **Odds Ratios** ($e^{w_j}$) | Excellent with $L_1$ / SAGA | **Superb** (optimizes log-likelihood directly) | $\mathcal{O}(N D)$ per step | $\mathcal{O}(D)$ (1 dot product + sigmoid) |
| **Linear Discriminant Analysis (LDA)** | Linear hyperplane (Bayes optimal under Gaussian) | Shared covariance $\boldsymbol{\Sigma}^{-1}(\boldsymbol{\mu}_1 - \boldsymbol{\mu}_0)$ | Poor (requires $\boldsymbol{\Sigma}$ inversion) | Moderate | $\mathcal{O}(N D^2 + D^3)$ (Closed-form) | $\mathcal{O}(D)$ |
| **Gaussian Naive Bayes** | Linear or quadratic depending on variance | Independent conditional likelihoods $P(x_j \| y)$ | Excellent | Terrible (drastically overconfident probabilities) | $\mathcal{O}(N D)$ | $\mathcal{O}(D)$ |
| **Linear Support Vector Machine (SVC)** | Maximum margin hyperplane: $\mathbf{w}^T\mathbf{x} + b = 0$ | Hinge loss support vectors | Excellent with coordinate descent | Zero (outputs raw distance; requires Platt scaling) | $\mathcal{O}(N^2 D)$ | $\mathcal{O}(D)$ |
| **Gradient Boosted Trees (LightGBM)** | Non-linear orthogonal step partitions | Tree SHAP feature attribution | High (handles mixed categorical natively) | Moderate (overconfident on extreme leaves) | $\mathcal{O}(M \cdot D \cdot N \log N)$ | $\mathcal{O}(M \cdot \text{depth})$ |

### Prescriptive Guidelines: When to Use vs. When NOT to Use
- **Use Logistic Regression** when:
  - Regulatory governance (e.g., Fair Lending Act, HIPAA) mandates transparent, auditable coefficients.
  - Well-calibrated probabilities are required for downstream economic utility optimization.
  - Serving latency must strictly remain under $10 \ \mu\text{s}$.
- **Do NOT use Logistic Regression when**:
  - The true underlying relationship involves complex high-order feature interactions without explicit manual polynomial expansions.
  - Complete separation exists in small datasets ($N < 100$), which causes unregularized weights to diverge to infinity.

---

## Failure Modes, Edge Cases & Antipatterns

### Diagnostic & Remediation Matrix

| Failure Mode | Root Cause | Observable Symptom | Detection Method | Mitigation Strategy |
| :--- | :--- | :--- | :--- | :--- |
| **Complete Separation Breakdown** | A feature or linear combination perfectly partitions classes with zero overlap. | Coefficients $\beta_j \to \pm \infty$; standard errors explode to $10^6$; Hessian non-invertible. | Check for near-infinite weight values or non-convergence warnings in solver. | Apply $L_2$ Ridge regularization ($C < 10.0$) or Firth's penalized likelihood regression. |
| **Severe Class Imbalance Collapse** | Positive class represents $< 0.1\%$ of dataset (fraud, rare disease). | Model predicts $p < 0.5$ everywhere; Recall drops to $0.0\%$. | Calculate PR-AUC and Confusion Matrix; plot threshold-response curve. | Tune decision threshold $\tau = \frac{N_{\text{pos}}}{N}$; apply class weights $w_c = \frac{N}{2 N_c}$. |
| **Uncalibrated Margin Overconfidence** | Training with heavy $L_1$ or $L_2$ shrinkage distorts probability estimates. | Reliability diagram shows steep S-curve; Brier score degrades. | Plot Calibration Curve (Reliability Diagram); compute Expected Calibration Error (ECE). | Apply post-hoc **Platt Scaling** or **Isotonic Regression** on holdout validation data. |
| **Severe Multicollinearity** | Features with pairwise correlation $|r| > 0.95$ distort log-odds interpretation. | Signs of coefficients invert unexpectedly; massive confidence intervals. | Calculate Variance Inflation Factor ($\text{VIF} > 5.0$). | Remove collinear features or apply ElasticNet regularization ($L_1 + L_2$). |
| **Extreme Outlier Leverage** | Contaminated observations with extreme feature coordinates far from distribution center. | Hyperplane shifts significantly, misclassifying boundary points. | Calculate Deviance Residuals; evaluate leverage values $h_{ii}$. | Truncate outliers via robust scaler (IQR capping) or use robust loss formulations. |

---

## Senior-Level System Design & Staff Interview Questions

### Scenario 1 (Mathematical Proof): Derivation of the Multinomial Softmax Gradient
**Question:** Generalize Logistic Regression to $K > 2$ classes using the Multinomial Softmax formulation, define the Categorical Cross-Entropy loss, and derive the gradient vector $\nabla_{\mathbf{w}_k}\mathcal{J}$ for class $k$.

**Solution:**
1. **The Softmax Response Function**:
   For $K$ classes, each class $k \in \{1, \dots, K\}$ has weight vector $\mathbf{w}_k \in \mathbb{R}^D$. The predicted probability is:
   $$ p_k = P(Y = k | \mathbf{x}) = \frac{e^{\mathbf{w}_k^T\mathbf{x}}}{\sum_{j=1}^K e^{\mathbf{w}_j^T\mathbf{x}}} $$
2. **The Softmax Derivative**:
   Let $z_j = \mathbf{w}_j^T\mathbf{x}$. Using the quotient rule:
   - If $j = k$:
     $$ \frac{\partial p_k}{\partial z_k} = \frac{e^{z_k} \sum_{m} e^{z_m} - e^{z_k} e^{z_k}}{(\sum_m e^{z_m})^2} = p_k(1 - p_k) $$
   - If $j \ne k$:
     $$ \frac{\partial p_k}{\partial z_j} = \frac{0 - e^{z_k} e^{z_j}}{(\sum_m e^{z_m})^2} = -p_k p_j $$
   In unified Kronecker delta notation:
   $$ \frac{\partial p_k}{\partial z_j} = p_k (\delta_{kj} - p_j) $$
3. **Categorical Cross-Entropy Loss**:
   For a one-hot encoded ground truth target vector $\mathbf{y} \in \{0, 1\}^K$ ($\sum y_m = 1$):
   $$ \mathcal{L} = -\sum_{m=1}^K y_m \ln p_m $$
4. **Gradient Derivation**:
   Using the multivariable chain rule:
   $$ \frac{\partial \mathcal{L}}{\partial z_k} = \sum_{m=1}^K \frac{\partial \mathcal{L}}{\partial p_m} \frac{\partial p_m}{\partial z_k} = \sum_{m=1}^K \left(-\frac{y_m}{p_m}\right) \cdot p_m (\delta_{mk} - p_k) = -\sum_{m=1}^K y_m (\delta_{mk} - p_k) $$
   $$ \frac{\partial \mathcal{L}}{\partial z_k} = -\sum_{m=1}^K y_m \delta_{mk} + p_k \sum_{m=1}^K y_m = -y_k + p_k(1) = p_k - y_k $$
   Finally, by chain rule with respect to $\mathbf{w}_k$:
   $$ \nabla_{\mathbf{w}_k}\mathcal{J} = \frac{1}{N}\sum_{i=1}^N (p_{ik} - y_{ik})\mathbf{x}_i $$
   The gradient for each class weight vector $\mathbf{w}_k$ is simply the feature vector weighted by the probability residual $p_k - y_k$, mirroring binary logistic regression across all classes.

---

### Scenario 2 (Large-Scale System Design): Real-Time Ad Click-Through Rate (CTR) Prediction Engine
**Question:** Design a real-time Click-Through Rate (CTR) prediction engine for an advertising exchange processing $2,000,000$ ad auction requests per second. The model uses $10^8$ sparse features (user-publisher crossed hashes). Probability calibration is critical because expected revenue equals $\text{Bid} \times \text{CTR}$. Describe the streaming architecture, solver, and low-latency calibration pipeline.

**Solution:**
1. **Streaming Learning Algorithm**:
   - Standard batch L-BFGS is impossible because the model cannot fit in single-node memory and user preferences drift in real time.
   - Deploy **FTRL-Proximal (Follow-the-Regularized-Leader)** (McMahan et al.):
     - Implements coordinate-wise learning rates $\alpha_j = \frac{\alpha}{\beta + \sqrt{n_j}}$ where $n_j = \sum g_{t,j}^2$.
     - Enforces exact $L_1$ sparsity on streaming hash features: weights with cumulative gradient below $\lambda_1$ remain strictly zero.
2. **Feature Hashing & Memory Footprint**:
   - High-cardinality categorical features (User ID $\times$ Publisher Domain $\times$ Time of Day) are hashed into a 28-bit space ($2^{28} \approx 2.68 \times 10^8$ buckets) using MurmurHash3.
   - Model weights stored as FP16 in distributed sharded memory (Memcached / Redis), consuming $\sim 536\text{ MB}$ of RAM per model shard.
3. **Probability Calibration & Serving**:
   - Because FTRL with $L_1$ shrinkage underestimates extreme CTRs, a streaming **Isotonic Calibrator** runs downstream.
   - Calibration is evaluated continuously via rolling Brier Score and Expected Calibration Error (ECE).
   - In C++ serving workers, evaluating $\sigma(\mathbf{w}^T\mathbf{x})$ on 40 active non-zero hash features takes **$< 1.5 \ \mu\text{s}$**, easily meeting the exchange's $10\text{ ms}$ hard SLA.

### Staff Candidate Evaluation Rubric
- **Junior Answer**: Writes sigmoid formula; defines cross-entropy loss; suggests $0.5$ threshold for all tasks without considering class imbalance.
- **Senior Answer**: Derives gradient and Hessian; proves convexity via positive definiteness; explains why OLS fails for binary targets; implements threshold tuning via PR-AUC and ROC-AUC.
- **Staff Answer**: Formulates exact proof of multinomial softmax gradient; explains complete separation breakdown and Firth's correction; designs billion-scale streaming CTR prediction system with FTRL-Proximal, MurmurHash3 feature hashing, and sub-microsecond calibrated serving.

---

## Laboratory Walkthrough & Notebook Companion Guide

The companion notebook (`curriculum/deep_dives/notebooks/CS-22_logistic_regression.ipynb`) provides a complete executable suite.

### Key Experiments in the Notebook:
1. **Synthetic Classification Environment**:
   - Generates non-linearly separated Gaussian clusters with configurable class imbalance.
2. **First-Principles IRLS vs. Scikit-Learn Benchmark**:
   - Implements pure NumPy `ScratchLogisticRegression` using Newton-Raphson.
   - Verifies convergence within 6 iterations and confirms $< 10^{-6}$ weight parity against Scikit-Learn.
3. **Decision Boundary & Probability Contour Geometry**:
   - Visualizes the 2D decision boundary alongside high-resolution probability contours ($\sigma(z) \in [0.1, 0.9]$).
4. **Probability Calibration Analysis**:
   - Plots Reliability Diagrams (Calibration Curves) comparing uncalibrated, Platt-scaled, and Isotonically calibrated models.
5. **ROC-AUC vs. PR-AUC Metric Comparison**:
   - Demonstrates why ROC-AUC masks performance degradation under 99:1 class imbalance, while PR-AUC exposes false positive contamination.
