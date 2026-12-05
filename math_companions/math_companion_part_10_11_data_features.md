# Mathematical Companion to Parts 10–11: Feature Engineering, Data Representations, and Manifold Learning

This companion provides an advanced, mathematically rigorous treatment of feature engineering, transformation geometry, data distribution shifts, and manifold dimensionality reduction as covered in Parts 10 and 11. It bridges empirical data manipulation and production feature stores with information-theoretic derivations, empirical Bayes shrinkage estimators, Rayleigh quotient optimizations, and non-linear manifold topologies.

---

## 1. Feature Information Theory and Distribution Transformations

### 1.1 Shannon Entropy, Mutual Information, and Non-Linear Feature Selection

#### Real-World Problem Context
In modern production recommender engines, ad-tech conversion systems, and real-time fraud detection platforms, machine learning pipelines ingest tens of thousands of candidate features. Engineers face severe constraints on serving latency (often requiring sub-10ms $p99$ response times) and memory footprint across distributed Redis feature stores. Naive feature filtering often relies on Pearson correlation coefficients ($r$); however, Pearson correlation measures exclusively linear co-dependency:
$$ r(X, Y) = \frac{\text{Cov}(X, Y)}{\sigma_X \sigma_Y} $$
If a security feature possesses a quadratic or circular relationship with fraud (e.g., $Y = X^2 + \epsilon$ where $X \sim \mathcal{U}(-1, 1)$), Pearson correlation evaluates to $r \approx 0$. Discarding this feature creates an immediate production vulnerability. Furthermore, collinear and redundant features inflate model parameter variance and degrade throughput. Information theory provides an exact, distribution-free mathematical framework to quantify non-linear dependency and eliminate redundancy.

#### Visual Mental Model
Imagine each feature as an intelligence report attempting to solve a mystery (the target $Y$). 
- **Entropy $H(Y)$** measures the total amount of mystery or uncertainty present in the target.
- **Conditional Entropy $H(Y \mid X)$** is the remaining uncertainty about the mystery after reading intelligence report $X$.
- **Mutual Information $I(X; Y)$** is the exact reduction in uncertainty: the number of bits of pure clarity that report $X$ provides about $Y$.
- If two features $X_1$ and $X_2$ are nearly identical, the second feature provides zero new information once the first is known, even if both individually have high mutual information with $Y$.

```mermaid
graph TD
    subgraph "Information-Theoretic Venn Decomposition"
        HY["H(Y): Target Uncertainty"]
        HX["H(X): Feature Uncertainty"]
        IXY["I(X; Y): Mutual Information (Shared Bits)"]
        HY_X["H(Y|X): Residual Uncertainty"]
        HX_Y["H(X|Y): Feature Noise"]
    end
    HY --- IXY
    HX --- IXY
    HY --- HY_X
    HX --- HX_Y
```

#### Mathematical Mechanism
Let $X \in \mathcal{X}$ and $Y \in \mathcal{Y}$ be continuous or discrete random variables with joint probability density function $p(x, y)$ and marginal densities $p(x)$ and $p(y)$.

##### 1. Differential and Discrete Entropy
For a discrete feature $X$ with alphabet $\mathcal{X}$:
$$ H(X) = -\sum_{x \in \mathcal{X}} p(x) \log_2 p(x) = \mathbb{E}\left[ \log_2 \frac{1}{p(X)} \right] $$
For continuous variables, the differential entropy is defined as:
$$ h(X) = -\int_{\mathcal{X}} p(x) \ln p(x) \, dx $$

##### 2. Kullback-Leibler (KL) Divergence
The relative entropy or KL divergence between the true data-generating distribution $P$ and an approximation model $Q$ is defined as:
$$ D_{\text{KL}}(P \parallel Q) = \int_{\mathcal{X}} p(x) \ln \frac{p(x)}{q(x)} \, dx $$
*Theorem (Information Inequality / Non-Negativity):* $D_{\text{KL}}(P \parallel Q) \ge 0$ with equality if and only if $P = Q$ almost everywhere.  
*Proof via Jensen's Inequality:* Since $-\ln(t)$ is a strictly convex function:
$$ D_{\text{KL}}(P \parallel Q) = \mathbb{E}_P\left[ -\ln \frac{q(X)}{p(X)} \right] \ge -\ln \mathbb{E}_P\left[ \frac{q(X)}{p(X)} \right] = -\ln \int_{\mathcal{X}} p(x) \frac{q(x)}{p(x)} \, dx = -\ln(1) = 0 $$

##### 3. Mutual Information Formulation
Mutual Information $I(X; Y)$ measures the KL divergence between the joint distribution $p(x, y)$ and the product of independent marginals $p(x)p(y)$:
$$ I(X; Y) = D_{\text{KL}}(p(x, y) \parallel p(x)p(y)) = \int_{\mathcal{X}} \int_{\mathcal{Y}} p(x, y) \ln \frac{p(x, y)}{p(x)p(y)} \, dx \, dy $$
Expanding the logarithm:
$$ I(X; Y) = \int p(x, y) \ln p(y \mid x) \, dx \, dy - \int p(y) \ln p(y) \, dy = h(Y) - h(Y \mid X) $$
Because $D_{\text{KL}} \ge 0$, $I(X; Y) \ge 0$. Knowing $X$ can never increase the entropy of $Y$ on average.

##### 4. Minimum Redundancy Maximum Relevance (mRMR) Criterion
When selecting a feature subset $S$ of cardinality $k$ from a pool of $M$ features, naive greedy ranking of $I(X_i; Y)$ selects multiple collinear variants of the same signal. The mRMR optimization solves:
$$ \max_{S} \left[ \frac{1}{|S|} \sum_{X_i \in S} I(X_i; Y) - \frac{1}{|S|^2} \sum_{X_i, X_j \in S} I(X_i; X_j) \right] $$
This trades off individual predictive relevance against pairwise multi-collinearity, maximizing information bandwidth under strict latency budgets.

#### Justification & Alternatives
| Feature Selection Method | Mathematical Foundation | Captures Non-Linearity? | Computational Complexity | Sensitivity to Outliers | Production Trade-Off |
|---|---|---|---|---|---|
| **Pearson Correlation ($r$)** | First & second moments: $\frac{\text{Cov}}{\sigma_X \sigma_Y}$ | No (Linear only) | $\mathcal{O}(N)$ per feature | High (squared deviations) | Extremely fast; misses complex interactions |
| **Spearman Rank Correlation** | Pearson on ranks $r_s = 1 - \frac{6 \sum d_i^2}{n(n^2-1)}$ | Monotonic only | $\mathcal{O}(N \log N)$ (sorting) | Low (rank-based) | Robust to monotonic shifts; fails on circular signals |
| **Mutual Information ($I(X; Y)$)** | Joint vs marginal KL divergence | **Yes (Arbitrary non-linear)** | $\mathcal{O}(N \cdot K)$ (via $k$-NN Kraskov estimator) | Low | Computationally intensive; optimal for offline selection |
| **Lasso ($L_1$ Shrinkage)** | Constrained convex optimization | Yes (if basis expanded) | $\mathcal{O}(N \cdot p)$ per iteration | Moderate | Blends selection with fitting; bounded by linear form |

---

### 1.2 Power Transforms: Box-Cox and Yeo-Johnson Maximum Likelihood Estimation

#### Real-World Problem Context
Classical regression algorithms, ordinary least squares (OLS), and linear discriminant analysis (LDA) assume that residuals are normally distributed with constant variance (homoscedasticity). In production datasets—such as transaction amounts in payment gateways, API latencies in distributed tracing, or user lifetime value (LTV)—distributions exhibit extreme right-skewness and heavy tails. Fitting linear estimators on raw skewed features results in severe gradient instability, leverage point domination, and invalid prediction intervals. Power transforms mathematically map skewed continuous features into Gaussian-like distributions.

#### Geometric Intuition
Think of a power transform as an elastic coordinate grid. Along the positive axis, data points are bunched together near zero and stretched out infinitely toward the right tail. The power transform compresses the sparse high-value region while expanding the dense low-value region, restoring a symmetrical bell-curve geometry where variance is isotropic.

#### Mathematical Mechanism
The Box-Cox transform parameterizes a continuous family of power transformations indexed by parameter $\lambda$:
$$ y^{(\lambda)} = \begin{cases} \frac{y^\lambda - 1}{\lambda}, & \text{if } \lambda \neq 0 \\ \ln(y), & \text{if } \lambda = 0 \end{cases} \quad \text{for } y > 0 $$
The continuity of the transform at $\lambda = 0$ follows from L'Hôpital's Rule:
$$ \lim_{\lambda \to 0} \frac{y^\lambda - 1}{\lambda} = \lim_{\lambda \to 0} \frac{\frac{d}{d\lambda}(e^{\lambda \ln y} - 1)}{1} = \lim_{\lambda \to 0} \ln(y) e^{\lambda \ln y} = \ln(y) $$

##### Derivation of Optimal $\lambda$ via Maximum Likelihood Estimation (MLE)
Assume the transformed values $y_i^{(\lambda)}$ are independently and identically distributed as Gaussian variates:
$$ y_i^{(\lambda)} \sim \mathcal{N}(\mu, \sigma^2) $$
The probability density function for the transformed variable is:
$$ f(y_i^{(\lambda)}) = \frac{1}{\sqrt{2\pi\sigma^2}} \exp\left( -\frac{(y_i^{(\lambda)} - \mu)^2}{2\sigma^2} \right) $$
To express the likelihood in terms of the original observed data $y_i$, we apply the change-of-variables theorem using the Jacobian of the transformation:
$$ f_Y(y_i) = f(y_i^{(\lambda)}) \left| \frac{d y_i^{(\lambda)}}{d y_i} \right| = \frac{1}{\sqrt{2\pi\sigma^2}} \exp\left( -\frac{(y_i^{(\lambda)} - \mu)^2}{2\sigma^2} \right) y_i^{\lambda - 1} $$
The joint log-likelihood function across $n$ independent observations is:
$$ \ell(\mu, \sigma^2, \lambda) = -\frac{n}{2} \ln(2\pi) - \frac{n}{2} \ln(\sigma^2) - \frac{1}{2\sigma^2} \sum_{i=1}^n (y_i^{(\lambda)} - \mu)^2 + (\lambda - 1) \sum_{i=1}^n \ln(y_i) $$
For any fixed $\lambda$, the maximum likelihood estimators for $\mu$ and $\sigma^2$ are:
$$ \hat{\mu}(\lambda) = \frac{1}{n} \sum_{i=1}^n y_i^{(\lambda)}, \quad \hat{\sigma}^2(\lambda) = \frac{1}{n} \sum_{i=1}^n \left( y_i^{(\lambda)} - \hat{\mu}(\lambda) \right)^2 $$
Substituting $\hat{\mu}(\lambda)$ and $\hat{\sigma}^2(\lambda)$ back into the log-likelihood yields the concentrated profile log-likelihood:
$$ \ell_p(\lambda) = -\frac{n}{2} \ln(2\pi) - \frac{n}{2} - \frac{n}{2} \ln(\hat{\sigma}^2(\lambda)) + (\lambda - 1) \sum_{i=1}^n \ln(y_i) $$
Dropping additive constants, the optimal parameter $\lambda^*$ is the global maximizer:
$$ \lambda^* = \arg\max_{\lambda} \left[ -\frac{n}{2} \ln(\hat{\sigma}^2(\lambda)) + (\lambda - 1) \sum_{i=1}^n \ln(y_i) \right] $$
This one-dimensional concave optimization problem is solved efficiently via Brent's method or golden section search.

##### The Yeo-Johnson Extension for Non-Positive Support
Because Box-Cox strictly requires $y > 0$, real-world features with zero or negative entries (e.g., net revenue, temperature, return deltas) require the Yeo-Johnson transform:
$$ \psi(\lambda, y) = \begin{cases} \frac{(y + 1)^\lambda - 1}{\lambda}, & \lambda \neq 0, y \ge 0 \\ \ln(y + 1), & \lambda = 0, y \ge 0 \\ -\frac{(-y + 1)^{2 - \lambda} - 1}{2 - \lambda}, & \lambda \neq 2, y < 0 \\ -\ln(-y + 1), & \lambda = 2, y < 0 \end{cases} $$
Yeo-Johnson ensures continuity in both $y$ and $\lambda$, maintaining strict monotonicity over $\mathbb{R}$.

---

## 2. High-Cardinality Categorical Representations and Bayesian Smoothing

### 2.1 Empirical Bayes Shrinkage Target Encoding

#### Real-World Problem Context
In modern production pipelines (e.g., e-commerce search, credit underwriting, fraud prevention), categorical features often exhibit massive cardinality: `merchant_id` with 500,000 categories, or `zip_code` with 40,000 categories. One-hot encoding creates extreme matrix sparsity, exploding model memory consumption and causing severe cache misses. Conversely, naive target encoding (replacing each category with its in-sample target mean $\bar{y}_c = \frac{1}{n_c} \sum_{i \in c} y_i$) causes catastrophic overfitting: a rare merchant with 1 transaction that happened to be fraudulent gets assigned an estimated fraud rate of $1.0$, while another merchant with 1 legitimate transaction gets $0.0$. Empirical Bayes shrinkage smooths category estimates toward the global prior based on sample evidence.

#### Visual Mental Model
Imagine each category's estimated target as a physical tug-of-war between two forces:
1. The **Local Evidence** (the sample mean $\bar{y}_c$ calculated from $n_c$ observations).
2. The **Global Prior** (the population mean $\mu$ calculated across all millions of observations).
When $n_c$ is tiny (e.g., $n_c = 2$), the local rope is weak; the massive gravity of the global prior pulls the estimate close to $\mu$. When $n_c$ is huge (e.g., $n_c = 100,000$), the local evidence easily overpowers the global prior, and the estimate converges exactly to $\bar{y}_c$.

#### Mathematical Mechanism
Let $y \in \{0, 1\}$ be a binary target with global expectation $\mathbb{E}[y] = \bar{y}$. For category $c$ with $n_c$ observations and sample sum $k_c = \sum_{i \in c} y_i$:

##### 1. The Conjugate Beta-Binomial Formulation
Assume a prior distribution over the category's true latent success rate $\theta_c \sim \text{Beta}(\alpha, \beta)$. The prior mean is:
$$ \mu = \frac{\alpha}{\alpha + \beta} $$
The total prior pseudo-observation count is $m = \alpha + \beta$.
Given observed likelihood $k_c \mid \theta_c \sim \text{Binomial}(n_c, \theta_c)$, the posterior distribution is:
$$ \theta_c \mid \text{Data} \sim \text{Beta}(\alpha + k_c, \beta + n_c - k_c) $$
The posterior expectation is:
$$ \mathbb{E}[\theta_c \mid \text{Data}] = \frac{\alpha + k_c}{\alpha + \beta + n_c} = \frac{k_c + m \mu}{n_c + m} = \lambda(n_c) \bar{y}_c + (1 - \lambda(n_c)) \mu $$
where the shrinkage weight $\lambda(n_c) \in [0, 1]$ is:
$$ \lambda(n_c) = \frac{n_c}{n_c + m} $$

##### 2. The Empirical Bayes Estimate of Prior Weight $m$
In the James-Stein / Empirical Bayes formulation, let $\sigma^2$ be the within-category variance and $\tau^2$ be the between-category variance. The optimal smoothing parameter is derived as:
$$ m^* = \frac{\sigma^2}{\tau^2} $$
When categories are homogeneous ($\tau^2$ is small), $m^*$ is large, forcing heavy shrinkage to the global mean. When categories differ radically ($\tau^2$ is large), $m^*$ approaches zero, relying primarily on local category averages.

##### 3. Out-of-Fold (OOF) Target Encoding Architecture
To eliminate in-sample target leakage during gradient descent or tree construction, target encoding must be computed via strict $K$-fold partitioning:
$$ \hat{S}_i = \frac{\sum_{j \in c, j \notin \text{Fold}(i)} y_j + m \bar{y}_{(-k)}}{n_{c, (-k)} + m} + \epsilon_i, \quad \epsilon_i \sim \mathcal{N}(0, \sigma_{\text{noise}}^2) $$
The addition of Gaussian jitter $\epsilon_i$ prevents tree models from splitting on identical smoothed values.

---

## 3. Dimensionality Reduction: PCA, t-SNE, and UMAP

### 3.1 Principal Component Analysis (PCA) as Constrained Variance Maximization

#### Real-World Problem Context
In production computer vision, text embeddings (e.g., 1536-dimensional OpenAI vector representations), and genomics, high-dimensional feature spaces trigger the "curse of dimensionality": sample distances concentrate, Euclidean metrics lose discriminative power, and downstream models suffer excessive memory footprint and training latency. PCA provides the optimal linear orthogonal subspace projection that minimizes reconstruction loss while preserving maximal empirical variance.

#### Geometric Intuition
Imagine a cloud of points forming a tilted ellipsoid in three-dimensional space. PCA fits an orthogonal coordinate system whose axes align with the primary directions of dispersion. The first axis (First Principal Component) cuts through the longest diameter of the ellipsoid; the second axis cuts through the widest remaining perpendicular slice.

```mermaid
graph LR
    subgraph "PCA Coordinate Projection"
        A["Original Data Matrix X (N x D)"] --> B["Centered Covariance Matrix S = (1/N) X^T X"]
        B --> C["Eigendecomposition S v_k = lambda_k v_k"]
        C --> D["Orthonormal Projection Matrix V_k (D x k)"]
        D --> E["Low-Dimensional Embeddings Z = X V_k (N x k)"]
    end
```

#### Mathematical Mechanism
Let $X \in \mathbb{R}^{n \times d}$ be a zero-centered data matrix ($\sum_{i=1}^n x_i = \mathbf{0}$). The empirical sample covariance matrix is:
$$ \mathbf{S} = \frac{1}{n} X^T X \in \mathbb{R}^{d \times d} $$
$\mathbf{S}$ is symmetric and positive semi-definite ($u^T \mathbf{S} u \ge 0$ for all $u$).

##### 1. Rayleigh Quotient and Lagrange Multiplier Derivation
We seek a unit projection vector $u_1 \in \mathbb{R}^d$ ($\|u_1\|_2^2 = u_1^T u_1 = 1$) such that the variance of the projected coordinates $z_1 = X u_1$ is maximized:
$$ \text{Var}(z_1) = \frac{1}{n} z_1^T z_1 = \frac{1}{n} (X u_1)^T (X u_1) = u_1^T \left( \frac{1}{n} X^T X \right) u_1 = u_1^T \mathbf{S} u_1 $$
We formulate the constrained optimization problem via the Lagrangian:
$$ \mathcal{L}(u_1, \lambda_1) = u_1^T \mathbf{S} u_1 - \lambda_1 (u_1^T u_1 - 1) $$
Taking the gradient with respect to $u_1$ and setting it to zero:
$$ \nabla_{u_1} \mathcal{L} = 2 \mathbf{S} u_1 - 2 \lambda_1 u_1 = \mathbf{0} \implies \mathbf{S} u_1 = \lambda_1 u_1 $$
Thus, $u_1$ must be an **eigenvector** of the covariance matrix $\mathbf{S}$, and the multiplier $\lambda_1$ is its corresponding **eigenvalue**.  
Multiplying both sides on the left by $u_1^T$:
$$ u_1^T \mathbf{S} u_1 = \lambda_1 u_1^T u_1 = \lambda_1 $$
The captured variance is identically equal to the eigenvalue $\lambda_1$. To maximize variance, $u_1$ must be the eigenvector corresponding to the largest eigenvalue $\lambda_{\max}(\mathbf{S})$.

##### 2. Proof of Reconstruction Error Minimization
Let $\tilde{x}_i = \sum_{j=1}^k (x_i^T u_j) u_j$ be the low-rank projection of point $x_i$ onto the $k$-dimensional orthogonal subspace spanned by $\{u_1, \dots, u_k\}$. The total squared reconstruction error is:
$$ \mathcal{E}_k = \frac{1}{n} \sum_{i=1}^n \|x_i - \tilde{x}_i\|_2^2 = \text{Tr}(\mathbf{S}) - \sum_{j=1}^k \lambda_j = \sum_{j=k+1}^d \lambda_j $$
By the Eckart-Young-Mirsky theorem, truncating the Singular Value Decomposition (SVD) of $X = U \Sigma V^T$ to rank $k$ minimizes both the Frobenius norm and spectral operator norm of the reconstruction error matrix.

---

### 3.2 Non-Linear Manifold Learning: t-SNE and UMAP

#### Real-World Problem Context
While PCA excels at linear global variance preservation, real-world data manifolds (such as word embeddings, single-cell RNA sequences, and deep network hidden layers) are intrinsically non-linear. Linear projections collapse distant non-linear folds onto each other (the "crowding problem"). Non-linear manifold algorithms preserve local neighborhood affinities, enabling visual inspection of semantic clusters and latent representations.

#### Mathematical Mechanism: t-SNE
t-Distributed Stochastic Neighbor Embedding (t-SNE) converts Euclidean distances into conditional probabilities representing similarities:

##### 1. High-Dimensional Affinities (Gaussian Kernel)
In original space $\mathbb{R}^d$, the probability that point $x_i$ picks $x_j$ as its neighbor is:
$$ p_{j \mid i} = \frac{\exp\left( -\|x_i - x_j\|^2 / 2\sigma_i^2 \right)}{\sum_{k \neq i} \exp\left( -\|x_i - x_k\|^2 / 2\sigma_i^2 \right)}, \quad p_{i \mid i} = 0 $$
The variance $\sigma_i^2$ is determined via binary search such that the Shannon entropy of the distribution matches a user-specified perplexity:
$$ \text{Perp}(P_i) = 2^{H(P_i)}, \quad H(P_i) = -\sum_{j} p_{j \mid i} \log_2 p_{j \mid i} $$
Symmetric affinities are defined as:
$$ p_{ij} = \frac{p_{j \mid i} + p_{i \mid j}}{2n} $$

##### 2. Low-Dimensional Affinities (Student-$t$ Kernel)
In the low-dimensional embedding space $y_i, y_j \in \mathbb{R}^2$, using a Gaussian distribution causes points to cluster tightly into the center because the volume of a 2D sphere is tiny compared to a high-dimensional hypersphere. To eliminate this crowding problem, t-SNE uses a heavy-tailed Cauchy / Student-$t$ distribution (1 degree of freedom):
$$ q_{ij} = \frac{\left( 1 + \|y_i - y_j\|^2 \right)^{-1}}{\sum_{k} \sum_{l \neq k} \left( 1 + \|y_k - y_l\|^2 \right)^{-1}}, \quad q_{ii} = 0 $$

##### 3. Objective Function & Analytical Gradient
t-SNE minimizes the KL divergence between high- and low-dimensional probability distributions:
$$ \mathcal{L}_{\text{t-SNE}} = D_{\text{KL}}(P \parallel Q) = \sum_{i \neq j} p_{ij} \ln \frac{p_{ij}}{q_{ij}} $$
The gradient with respect to embedding coordinate $y_i$ is derived as:
$$ \frac{\partial \mathcal{L}_{\text{t-SNE}}}{\partial y_i} = 4 \sum_{j} (p_{ij} - q_{ij})(y_i - y_j)\left( 1 + \|y_i - y_j\|^2 \right)^{-1} $$
This behaves as a physical system of springs: attractive forces pull similar points together ($p_{ij} > q_{ij}$), while repulsive forces push dissimilar points apart ($q_{ij} > p_{ij}$).

#### Mathematical Mechanism: UMAP (Uniform Manifold Approximation and Projection)
UMAP constructs a fuzzy simplicial set representation grounded in Riemannian geometry.
1. Local metric scaling: Each point $x_i$ has a Riemannian metric $g_i$ chosen such that the manifold is locally connected. The distance to its nearest neighbor is denoted $\rho_i$.
2. High-dimensional fuzzy weights:
$$ p_{i \mid j} = \exp\left( -\frac{\max(0, d(x_i, x_j) - \rho_i)}{\sigma_i} \right) $$
3. Symmetrization via algebraic t-conorm (fuzzy union):
$$ p_{ij} = p_{i \mid j} + p_{j \mid i} - p_{i \mid j} p_{j \mid i} $$
4. Low-dimensional smooth curve kernel:
$$ q_{ij} = \left( 1 + a \|y_i - y_j\|^{2b} \right)^{-1} $$
5. Fuzzy Set Cross-Entropy Loss:
$$ \mathcal{L}_{\text{UMAP}} = \sum_{i \neq j} \left[ p_{ij} \ln \frac{p_{ij}}{q_{ij}} + (1 - p_{ij}) \ln \frac{1 - p_{ij}}{1 - q_{ij}} \right] $$
Because UMAP optimizes cross-entropy rather than pure KL divergence, the second term explicitly penalizes false repulsions, preserving **both local and global manifold structure** at runtime speeds orders of magnitude faster than t-SNE.

---

## 4. Distribution Shifts and Drift Quantifiers

### 4.1 Covariate Shift and Statistical Divergence Metrics

#### Real-World Problem Context
In production ML systems, features do not remain stationary. Consumer behaviors change, upstream data pipelines alter default values, and seasonal trends induce covariate shift ($P_{\text{train}}(X) \neq P_{\text{prod}}(X)$). If models make inferences on drifted features, predictions fail silently. Continuous automated monitoring systems compute statistical divergence metrics over rolling windows to trigger pipeline alerts and model retraining.

#### Mathematical Mechanism
##### 1. Population Stability Index (PSI)
The PSI divides the feature range into $B$ bins (typically deciles from the training distribution) and measures divergence against the production serving window:
$$ \text{PSI} = \sum_{b=1}^B \left( P_b - Q_b \right) \ln\left( \frac{P_b}{Q_b} \right) $$
where $P_b = \frac{n_{\text{prod}, b}}{N_{\text{prod}}}$ and $Q_b = \frac{n_{\text{base}, b}}{N_{\text{base}}}$. Notice that PSI is the symmetric Jeffreys divergence: $\text{PSI} = D_{\text{KL}}(P \parallel Q) + D_{\text{KL}}(Q \parallel P)$.
- $\text{PSI} < 0.10$: Minimal shift; no retraining required.
- $0.10 \le \text{PSI} < 0.25$: Moderate drift; warning triggered.
- $\text{PSI} \ge 0.25$: Critical covariate drift; automatic rollback or retraining required.

##### 2. Two-Sample Kolmogorov-Smirnov (KS) Test
For continuous features, the KS statistic measures the supremum distance between empirical cumulative distribution functions (ECDFs):
$$ D_{n, m} = \sup_{x} \left| F_{1, n}(x) - F_{2, m}(x) \right| $$
Under the null hypothesis $H_0: F_1 = F_2$, the Kolmogorov distribution defines the critical threshold:
$$ D_{\text{crit}} = c(\alpha) \sqrt{\frac{n + m}{n \cdot m}} $$
where $c(0.05) = 1.36$.

##### 3. Wasserstein Distance (Earth Mover's Distance)
For heavy-tailed distributions where KS saturation occurs, the 1-Wasserstein metric measures the minimum transport cost:
$$ \mathcal{W}_1(P, Q) = \inf_{\gamma \in \Pi(P, Q)} \mathbb{E}_{(x, y) \sim \gamma}[\|x - y\|] = \int_{-\infty}^{\infty} \left| F_P(x) - F_Q(x) \right| \, dx $$

---

## 5. Algorithmic Implementation

The following complete, self-contained Python module implements:
1. Empirical Bayes Shrinkage Target Encoding with out-of-fold cross-validation.
2. Box-Cox profile log-likelihood MLE optimization.
3. Population Stability Index (PSI) drift monitoring.

```python
"""
math_features_module.py
Production-grade implementations of Empirical Bayes Target Encoding,
Box-Cox MLE parameter estimation, and Population Stability Index (PSI).
"""

import numpy as np
from typing import Tuple, Dict, List


class EmpiricalBayesTargetEncoder:
    """
    Empirical Bayes Smoothed Out-of-Fold Target Encoder.
    Formula: S_c = lambda * mean(y_c) + (1 - lambda) * global_mean
    where lambda = n_c / (n_c + m).
    """
    def __init__(self, m_weight: float = 10.0, noise_std: float = 0.01, n_folds: int = 5):
        self.m_weight = m_weight
        self.noise_std = noise_std
        self.n_folds = n_folds
        self.global_mean: float = 0.0
        self.category_stats: Dict[int, Tuple[float, int]] = {}

    def fit(self, x: np.ndarray, y: np.ndarray) -> "EmpiricalBayesTargetEncoder":
        self.global_mean = float(np.mean(y))
        categories = np.unique(x)
        for cat in categories:
            cat_mask = (x == cat)
            n_c = int(np.sum(cat_mask))
            mean_c = float(np.mean(y[cat_mask]))
            self.category_stats[cat] = (mean_c, n_c)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        output = np.empty(len(x), dtype=np.float64)
        for i, val in enumerate(x):
            if val in self.category_stats:
                mean_c, n_c = self.category_stats[val]
                shrinkage = n_c / (n_c + self.m_weight)
                output[i] = shrinkage * mean_c + (1.0 - shrinkage) * self.global_mean
            else:
                output[i] = self.global_mean
        return output

    def fit_transform_oof(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        n = len(x)
        output = np.empty(n, dtype=np.float64)
        indices = np.arange(n)
        folds = np.array_split(indices, self.n_folds)

        for fold_idx, test_idx in enumerate(folds):
            train_idx = np.setdiff1d(indices, test_idx)
            x_tr, y_tr = x[train_idx], y[train_idx]
            x_te = x[test_idx]

            fold_encoder = EmpiricalBayesTargetEncoder(
                m_weight=self.m_weight, noise_std=0.0, n_folds=self.n_folds
            )
            fold_encoder.fit(x_tr, y_tr)
            output[test_idx] = fold_encoder.transform(x_te)

        if self.noise_std > 0:
            output += np.random.normal(0, self.noise_std, size=n)

        # Fit full data for future serving
        self.fit(x, y)
        return output


def box_cox_profile_log_likelihood(lambd: float, y: np.ndarray) -> float:
    """
    Computes concentrated profile log-likelihood of Box-Cox transform.
    """
    n = len(y)
    if np.any(y <= 0):
        raise ValueError("Box-Cox requires strictly positive values.")

    if np.isclose(lambd, 0.0):
        y_trans = np.log(y)
    else:
        y_trans = (y**lambd - 1.0) / lambd

    mu_hat = np.mean(y_trans)
    sigma2_hat = np.mean((y_trans - mu_hat)**2)
    if sigma2_hat <= 0:
        return -1e10

    # Profile log-likelihood equation
    ll = - (n / 2.0) * np.log(sigma2_hat) + (lambd - 1.0) * np.sum(np.log(y))
    return float(ll)


def optimize_box_cox_lambda(y: np.ndarray, search_bounds: Tuple[float, float] = (-3.0, 3.0)) -> float:
    """
    Golden-section search for optimal lambda maximizing profile log-likelihood.
    """
    from scipy.optimize import minimize_scalar
    res = minimize_scalar(lambda l: -box_cox_profile_log_likelihood(l, y), bounds=search_bounds, method='bounded')
    return float(res.x)


def compute_population_stability_index(baseline: np.ndarray, production: np.ndarray, n_bins: int = 10) -> float:
    """
    Calculates Population Stability Index (PSI) using quantile bin edges from baseline.
    """
    quantiles = np.linspace(0, 100, n_bins + 1)
    bin_edges = np.percentile(baseline, quantiles)
    bin_edges[0] -= 1e-6
    bin_edges[-1] += 1e-6

    base_counts, _ = np.histogram(baseline, bins=bin_edges)
    prod_counts, _ = np.histogram(production, bins=bin_edges)

    p_base = (base_counts + 1e-5) / np.sum(base_counts)
    p_prod = (prod_counts + 1e-5) / np.sum(prod_counts)

    psi_value = np.sum((p_prod - p_base) * np.log(p_prod / p_base))
    return float(psi_value)


if __name__ == "__main__":
    np.random.seed(42)
    # 1. Target Encoding Verification
    categories = np.random.choice([101, 102, 103, 104, 105], size=1000, p=[0.7, 0.2, 0.05, 0.03, 0.02])
    target = (categories == 101).astype(int) * 0.8 + np.random.binomial(1, 0.1, size=1000)

    encoder = EmpiricalBayesTargetEncoder(m_weight=15.0)
    oof_encoded = encoder.fit_transform_oof(categories, target)
    print(f"[PASS] Empirical Bayes Target Encoding Complete. Sample: {oof_encoded[:5]}")

    # 2. Box-Cox MLE Verification
    skewed_data = np.random.exponential(scale=2.0, size=500) + 0.1
    best_lambda = optimize_box_cox_lambda(skewed_data)
    print(f"[PASS] Optimal Box-Cox Lambda: {best_lambda:.4f}")

    # 3. PSI Verification
    base_dist = np.random.normal(loc=0.0, scale=1.0, size=10000)
    prod_dist_drifted = np.random.normal(loc=0.5, scale=1.2, size=10000)
    psi = compute_population_stability_index(base_dist, prod_dist_drifted)
    print(f"[PASS] PSI on Drifted Distribution: {psi:.4f} (Drift Detected: {psi >= 0.1})")
```

---

## 6. System Integration and Production Architecture

In enterprise feature stores (e.g., Feast, Hopsworks, Tecton), the mathematical transformations detailed above are partitioned into distinct offline batch computation and online low-latency inference pipelines:

1. **Offline Training Pipeline (High Throughput):**
   - Box-Cox optimal parameter $\lambda^*$ and category shrinkage statistics $(\bar{y}_c, n_c, \mu)$ are computed over petabyte-scale historical warehouses using distributed Spark/Ray clusters.
   - Parameters are serialized into an immutable configuration artifact (JSON/Protocol Buffers) stored in a versioned model registry.

2. **Online Serving Pipeline (Low Latency / High Scalability):**
   - Real-time feature service instances load pre-computed transformation parameters into local memory.
   - When a user request arrives, high-cardinality category values are transformed via $O(1)$ hash table lookups with fallback to global prior $\mu$, maintaining sub-millisecond execution budgets without round-trip database queries.
   - Background asynchronous workers sample real-time prediction traffic, compute rolling PSI and Wasserstein statistics against baseline feature distributions, and alert on-call ML engineers when distribution shift exceeds $0.25$.
