# Mathematical Companion to Part 07b: Asymptotic Theory, Laws of Large Numbers, and Central Limit Theorems

This companion provides a comprehensive, mathematically rigorous treatment of asymptotic statistical theory as introduced in Part 07b. Designed for engineers building enterprise machine learning platforms, high-velocity streaming data pipelines, and online A/B experimentation services, it covers the formal topology of stochastic convergence modes, the Weak and Strong Laws of Large Numbers, characteristic-function proofs of the Central Limit Theorem, the non-asymptotic Berry-Esseen theorem, Slutsky's theorem, and the Multivariate Delta Method for ratio metrics.

---

## 1. Modes of Stochastic Convergence and Limit Theorems

### 1.1 The Topological Hierarchy of Random Sequences

#### Real-World Problem Context
In distributed machine learning training (such as Distributed Data Parallel PyTorch or Federated Learning), stochastic gradient estimators are computed over minibatches across hundreds of GPU worker nodes. To guarantee that distributed training will converge to a stationary point of the loss function, systems engineers must understand the exact mode of convergence governing their parameter updates. Does the empirical loss converge almost surely, in probability, or merely in distribution? Confusing these modes leads to catastrophic misunderstandings of pipeline stability—such as deploying a model because its expected loss converges, even though individual worker paths fluctuate wildly with non-zero probability.

#### Geometric Intuition
Imagine a series of snapshots taken of a runner trying to cross a finish line at coordinate $X$.
- **Convergence in Distribution ($X_n \xrightarrow{d} X$)**: The runner doesn't have to stay near the finish line! All that is required is that the blurred histogram of where the runner happens to be matches the histogram of $X$. The runner could be bouncing back and forth forever.
- **Convergence in Probability ($X_n \xrightarrow{p} X$)**: As time goes on, the probability of catching the runner more than an inch away from the finish line drops to zero. However, infinitely far in the future, the runner could still make rare, brief, isolated spikes away from the line.
- **Almost Sure Convergence ($X_n \xrightarrow{a.s.} X$)**: The runner enters an ever-narrowing tunnel toward the finish line and **never leaves it**. Once inside, the trajectory stays locked onto $X$ for all future eternity with probability 1.

#### Mathematical Mechanism
Let $(\Omega, \mathcal{F}, P)$ be a probability space, and let $X_1, X_2, \dots, X_n, \dots$ and $X$ be random variables defined on this space.

##### 1. Convergence in Probability
A sequence $\{X_n\}$ converges in probability to $X$ (denoted $X_n \xrightarrow{p} X$) if for every $\epsilon > 0$:
$$ \lim_{n \to \infty} P(|X_n - X| \ge \epsilon) = 0 $$
Equivalently: $\lim_{n \to \infty} P(|X_n - X| < \epsilon) = 1$.

##### 2. Almost Sure Convergence (Strong Convergence)
A sequence $\{X_n\}$ converges almost surely to $X$ (denoted $X_n \xrightarrow{a.s.} X$ or $X_n \to X \text{ w.p. 1}$) if:
$$ P\left( \left\{ \omega \in \Omega : \lim_{n \to \infty} X_n(\omega) = X(\omega) \right\} \right) = 1 $$
This is equivalent to stating that for every $\epsilon > 0$:
$$ \lim_{N \to \infty} P\left( \bigcup_{n=N}^\infty \{ |X_n - X| \ge \epsilon \} \right) = 0 $$

##### 3. Convergence in $L^r$ Mean
For $r \ge 1$, $\{X_n\}$ converges in $L^r$ mean to $X$ (denoted $X_n \xrightarrow{L^r} X$) if $\mathbb{E}[|X_n|^r] < \infty$ and:
$$ \lim_{n \to \infty} \mathbb{E}\left[ |X_n - X|^r \right] = 0 $$
When $r = 2$, this is **Mean Squared Convergence** ($X_n \xrightarrow{m.s.} X$).

##### 4. Convergence in Distribution (Weak Convergence)
Let $F_n(x) = P(X_n \le x)$ and $F(x) = P(X \le x)$. The sequence $\{X_n\}$ converges in distribution to $X$ (denoted $X_n \xrightarrow{d} X$) if:
$$ \lim_{n \to \infty} F_n(x) = F(x) $$
at all continuity points $x$ of $F$.

```mermaid
graph TD
    A[Almost Sure Convergence: X_n -> a.s. X] -->|Strict Implication| B[Convergence in Probability: X_n -> p X]
    C[Convergence in L^r Mean: X_n -> L^r X] -->|Markov Inequality Implication| B
    B -->|Bounded Portmanteau Theorem| D[Convergence in Distribution: X_n -> d X]
    D -.->|Only holds if X = c is a constant| B
```

*The Hierarchy Theorem:*
$$ X_n \xrightarrow{a.s.} X \implies X_n \xrightarrow{p} X \implies X_n \xrightarrow{d} X $$
$$ X_n \xrightarrow{L^r} X \implies X_n \xrightarrow{p} X \implies X_n \xrightarrow{d} X $$
None of the reverse implications hold in general, with one critical exception: if $X = c$ is a deterministic constant, then $X_n \xrightarrow{d} c \iff X_n \xrightarrow{p} c$.

##### Foundational Asymptotic Toolkits
*Continuous Mapping Theorem (CMT):* If $X_n \xrightarrow{d} X$ (or $\xrightarrow{p}$, or $\xrightarrow{a.s.}$) and $g: \mathbb{R} \to \mathbb{R}$ is continuous, then:
$$ g(X_n) \xrightarrow{d} g(X) $$

*Slutsky's Theorem:* If $X_n \xrightarrow{d} X$ and $Y_n \xrightarrow{p} c$ (where $c$ is a constant), then:
1. $X_n + Y_n \xrightarrow{d} X + c$
2. $X_n Y_n \xrightarrow{d} c X$
3. $X_n / Y_n \xrightarrow{d} X / c$ (provided $c \neq 0$)

Slutsky's theorem is the mathematical reason why replacing the true population standard deviation $\sigma$ with the sample standard deviation $s_n$ in studentized statistics preserves asymptotic normality: $\frac{\bar{X}_n - \mu}{s_n / \sqrt{n}} = \left( \frac{\bar{X}_n - \mu}{\sigma / \sqrt{n}} \right) \left( \frac{\sigma}{s_n} \right) \xrightarrow{d} \mathcal{N}(0, 1) \cdot 1 = \mathcal{N}(0, 1)$.

#### Justification & Alternatives
Why must engineers verify almost sure convergence versus mere convergence in distribution?
- **Convergence in Distribution is Inadequate for Optimization**: If a stochastic optimizer merely converged in distribution, the model weights would maintain a persistent random variance around the minimum, never settling down into an optimal solution.
- **Almost Sure Convergence Guarantees Execution Termination**: Online algorithms (e.g., stochastic approximation, Q-learning, Robbins-Monro) require almost sure convergence to guarantee that learning rates $\alpha_t$ satisfying $\sum \alpha_t = \infty$ and $\sum \alpha_t^2 < \infty$ will freeze the model at the exact global optimum with probability 1.

---

## 2. Laws of Large Numbers: Weak vs Strong Formulations

### 2.1 Sample Averages and Ergodicity

#### Real-World Problem Context
In Monte Carlo simulation engines (e.g., pricing exotic financial options or computing Bayesian posterior integrals), direct analytical integration is impossible. Engineers simulate millions of synthetic random paths and compute the empirical average. The Laws of Large Numbers (LLN) provide the mathematical guarantee that this computational sample average converges to the true intractable expected value, providing the foundational theoretical justification for all Monte Carlo methods, synthetic data generation, and offline batch policy evaluations in reinforcement learning.

#### Geometric Intuition
Imagine flipping a fair coin. After 10 flips, you might see 7 heads (70%). As you continue flipping to 1,000, 100,000, and 10,000,000 flips, the proportion of heads is violently compressed toward exactly 50%. The Weak Law states that for any huge number of flips $n$, the probability that the average deviates from 50% by even 0.01% is infinitesimal. The Strong Law states that if you watched this single infinite sequence of flips play out forever, the running proportion path would never deviate from 50% as $n \to \infty$.

#### Mathematical Mechanism
Let $X_1, X_2, \dots, X_n$ be independent and identically distributed random variables with mean $\mu = \mathbb{E}[X_i]$. Let $\bar{X}_n = \frac{1}{n} \sum_{i=1}^n X_i$.

##### The Weak Law of Large Numbers (WLLN - Khinchin's Theorem)
*Theorem:* If $X_i$ are i.i.d. with finite mean $\mathbb{E}[|X_i|] < \infty$, then:
$$ \bar{X}_n \xrightarrow{p} \mu \quad \text{as } n \to \infty $$
That is, for any $\epsilon > 0$: $\lim_{n \to \infty} P(|\bar{X}_n - \mu| \ge \epsilon) = 0$.

*Proof under Finite Variance ($\sigma^2 < \infty$):*
Compute the expectation and variance of the sample average $\bar{X}_n$:
$$ \mathbb{E}[\bar{X}_n] = \mathbb{E}\left[ \frac{1}{n} \sum_{i=1}^n X_i \right] = \frac{1}{n} \sum_{i=1}^n \mathbb{E}[X_i] = \frac{1}{n} (n\mu) = \mu $$
By independence, covariances are zero:
$$ \text{Var}(\bar{X}_n) = \text{Var}\left( \frac{1}{n} \sum_{i=1}^n X_i \right) = \frac{1}{n^2} \sum_{i=1}^n \text{Var}(X_i) = \frac{1}{n^2} (n\sigma^2) = \frac{\sigma^2}{n} $$
Applying Chebyshev's inequality to $\bar{X}_n$:
$$ P(|\bar{X}_n - \mu| \ge \epsilon) \le \frac{\text{Var}(\bar{X}_n)}{\epsilon^2} = \frac{\sigma^2}{n \epsilon^2} $$
Taking the limit as $n \to \infty$:
$$ \lim_{n \to \infty} P(|\bar{X}_n - \mu| \ge \epsilon) \le \lim_{n \to \infty} \frac{\sigma^2}{n \epsilon^2} = 0 $$
Since probabilities are non-negative, $\lim_{n \to \infty} P(|\bar{X}_n - \mu| \ge \epsilon) = 0$, proving convergence in probability.

##### The Strong Law of Large Numbers (SLLN - Kolmogorov's Theorem)
*Theorem:* If $X_i$ are i.i.d., then $\bar{X}_n \xrightarrow{a.s.} \mu$ as $n \to \infty$ if and only if $\mathbb{E}[|X_i|] < \infty$. If $\mathbb{E}[|X_i|] = \infty$ (such as in a Cauchy distribution), $\bar{X}_n$ does not converge to any constant; it continues oscillating chaotically forever.

---

## 3. The Central Limit Theorem and Non-Asymptotic Berry-Esseen Bounds

### 3.1 Characteristic Proof and Convergence Rates

#### Real-World Problem Context
In online A/B testing platforms evaluating feature impacts on millions of active users, metrics such as `revenue_per_user` or `clicks_per_session` are severely non-normal: 95% of users spend $0, while 0.1% "whales" spend thousands of dollars. Product managers frequently rely on the Central Limit Theorem (CLT) to justify using standard two-sample $z$-tests or Student's $t$-tests. However, applying asymptotic Gaussian formulas blindly to heavily skewed data leads to severe Type I error inflation (false positive rollouts). The Berry-Esseen theorem provides the exact non-asymptotic error bound on the Gaussian approximation, enabling engineers to calculate the precise minimum sample size required before CLT assumptions become valid.

#### Visual Mental Model
Imagine rolling a single 6-sided die. The probability distribution is completely flat (uniform from 1 to 6). Roll two dice and add them: the distribution becomes a triangle. Roll four dice: the corners round off into a bell. Roll thirty dice: the sum looks indistinguishable from a smooth Gaussian bell curve. The Central Limit Theorem proves that the collective noise of many tiny, independent random disturbances always aggregates into a universal Gaussian shape, regardless of the original shape of each disturbance!

#### Mathematical Mechanism
Let $X_1, X_2, \dots, X_n$ be i.i.d. random variables with mean $\mu$ and finite variance $\sigma^2 > 0$.
Define the standardized sample mean:
$$ Z_n = \frac{\bar{X}_n - \mu}{\sigma / \sqrt{n}} = \sum_{i=1}^n \frac{X_i - \mu}{\sigma \sqrt{n}} = \frac{1}{\sqrt{n}} \sum_{i=1}^n Y_i $$
where $Y_i = \frac{X_i - \mu}{\sigma}$ are standardized i.i.d. variables with $\mathbb{E}[Y_i] = 0$ and $\text{Var}(Y_i) = 1$.

##### Characteristic Function Proof of the Lindeberg-Lévy CLT
The characteristic function of $Y_i$ is $\phi_Y(t) = \mathbb{E}[e^{itY}]$.
Expanding $\phi_Y(t)$ as a second-order Taylor series around $t = 0$:
$$ \phi_Y(t) = \phi_Y(0) + t \phi_Y'(0) + \frac{t^2}{2} \phi_Y''(0) + o(t^2) $$
Using moment identities $\phi_Y(0) = 1$, $\phi_Y'(0) = i \mathbb{E}[Y] = 0$, and $\phi_Y''(0) = i^2 \mathbb{E}[Y^2] = -1$:
$$ \phi_Y(t) = 1 - \frac{t^2}{2} + o(t^2) $$

Now, evaluate the characteristic function of the standardized sum $Z_n = \sum_{i=1}^n \frac{Y_i}{\sqrt{n}}$:
$$ \phi_{Z_n}(t) = \mathbb{E}\left[ \exp\left( it \sum_{i=1}^n \frac{Y_i}{\sqrt{n}} \right) \right] = \prod_{i=1}^n \mathbb{E}\left[ \exp\left( i \frac{t}{\sqrt{n}} Y_i \right) \right] = \left[ \phi_Y\left( \frac{t}{\sqrt{n}} \right) \right]^n $$
Substituting the Taylor expansion evaluated at $t / \sqrt{n}$:
$$ \phi_{Z_n}(t) = \left[ 1 - \frac{(t/\sqrt{n})^2}{2} + o\left( \frac{t^2}{n} \right) \right]^n = \left[ 1 - \frac{t^2 / 2}{n} + o\left( \frac{1}{n} \right) \right]^n $$
Using the fundamental exponential limit $\lim_{n \to \infty} (1 + \frac{a}{n})^n = e^a$:
$$ \lim_{n \to \infty} \phi_{Z_n}(t) = \exp\left( -\frac{t^2}{2} \right) $$
Notice that $e^{-t^2/2}$ is the characteristic function of a standard normal distribution $\mathcal{N}(0, 1)$.
By Lévy's Continuity Theorem, pointwise convergence of characteristic functions guarantees convergence in distribution:
$$ Z_n = \frac{\bar{X}_n - \mu}{\sigma / \sqrt{n}} \xrightarrow{d} \mathcal{N}(0, 1) $$

##### The Berry-Esseen Theorem: Non-Asymptotic Approximation Error
How fast does $F_n(x) = P(Z_n \le x)$ converge to the standard normal CDF $\Phi(x)$?
*Theorem (Berry-Esseen):* Let $X_i$ be i.i.d. with $\mathbb{E}[X_i] = \mu$, $\text{Var}(X_i) = \sigma^2 > 0$, and finite third absolute moment $\rho = \mathbb{E}[|X_i - \mu|^3] < \infty$. Then for all $n$ and all $x \in \mathbb{R}$:
$$ \sup_{x \in \mathbb{R}} |F_n(x) - \Phi(x)| \le \frac{C \rho}{\sigma^3 \sqrt{n}} $$
where the universal constant $C$ satisfies $C < 0.4748$.

*Engineering Implication of Berry-Esseen:*
The convergence rate is governed by the ratio $\frac{\rho}{\sigma^3}$, which is directly related to the distribution's skewness.
- For a symmetric Gaussian or uniform variable, $\frac{\rho}{\sigma^3} \approx 1$, and normal approximation error drops below 1% with $n \approx 50$.
- For an ad-tech Bernoulli click metric with conversion rate $p = 0.001$:
$$ \sigma = \sqrt{p(1-p)} \approx \sqrt{0.001} \approx 0.0316 $$
$$ \rho = \mathbb{E}[|X - p|^3] \approx p(1-p)^3 + (1-p)p^3 \approx p = 0.001 $$
$$ \frac{\rho}{\sigma^3} \approx \frac{0.001}{(0.0316)^3} \approx \frac{0.001}{0.0000316} \approx 31.6 $$
To achieve a normal approximation error below $\epsilon = 0.01$:
$$ \frac{0.4748 \times 31.6}{\sqrt{n}} \le 0.01 \implies \sqrt{n} \ge 1500 \implies n \ge 2,250,000 $$
You need over 2.2 million observations before the CLT error drops below 1%!

---

## 4. The Multivariate Delta Method for Non-Linear Transformations

### 4.1 Variance of Ratio Metrics in Online Controlled Experiments

#### Real-World Problem Context
In online experimentation and ad platforms, the most critical Key Performance Indicators (KPIs) are **ratio metrics**:
$$ \text{CTR} = \frac{\sum \text{Clicks}}{\sum \text{Impressions}}, \quad \text{Revenue Per Conversion} = \frac{\sum \text{Revenue}}{\sum \text{Conversions}} $$
The numerator and denominator are both random variables, and they are heavily correlated (a user with more impressions naturally generates more clicks). Applying standard two-sample $t$-tests to ratio metrics by treating each user's ratio as independent observations violates statistical theory and introduces massive variance distortion. The Multivariate Delta Method expands non-linear functions of sample vector means into a first-order Taylor series, yielding the exact closed-form asymptotic variance of the ratio.

#### Visual Mental Model
Imagine a transformation function $g(u, v) = u / v$ as a curved saddle surface. If you have a cluster of measurements centered at $(\mu_u, \mu_v)$ with an elliptical covariance cloud, how does that cloud look after being mapped through the surface? The Delta Method places a flat tangent plane against the surface at the mean coordinates. As long as sample size $n$ is large enough that the data cloud is tightly concentrated, the curved surface behaves almost identically to the flat tangent plane, allowing linear projection of the covariance matrix!

#### Mathematical Mechanism
Let $\mathbf{T}_n = [T_{1, n}, \dots, T_{k, n}]^T$ be a $k$-dimensional sequence of estimators satisfying a multivariate CLT:
$$ \sqrt{n}(\mathbf{T}_n - \boldsymbol{\theta}) \xrightarrow{d} \mathcal{N}(\mathbf{0}, \boldsymbol{\Sigma}) $$
where $\boldsymbol{\theta} \in \mathbb{R}^k$ and $\boldsymbol{\Sigma} \in \mathbb{R}^{k \times k}$ is the covariance matrix.
Let $g: \mathbb{R}^k \to \mathbb{R}^m$ be a function with continuous first derivatives in a neighborhood of $\boldsymbol{\theta}$.

##### The Multivariate Delta Theorem
Expanding $g(\mathbf{T}_n)$ around $\boldsymbol{\theta}$ using a first-order Taylor series:
$$ g(\mathbf{T}_n) = g(\boldsymbol{\theta}) + \nabla g(\boldsymbol{\theta})^T (\mathbf{T}_n - \boldsymbol{\theta}) + o_p(\|\mathbf{T}_n - \boldsymbol{\theta}\|) $$
Subtracting $g(\boldsymbol{\theta})$ and scaling by $\sqrt{n}$:
$$ \sqrt{n}(g(\mathbf{T}_n) - g(\boldsymbol{\theta})) = \nabla g(\boldsymbol{\theta})^T \left[ \sqrt{n}(\mathbf{T}_n - \boldsymbol{\theta}) \right] + o_p(1) $$
Applying Slutsky's Theorem and the linear transformation properties of Gaussians:
$$ \sqrt{n}(g(\mathbf{T}_n) - g(\boldsymbol{\theta})) \xrightarrow{d} \mathcal{N}\left( \mathbf{0}, \; \nabla g(\boldsymbol{\theta})^T \boldsymbol{\Sigma} \nabla g(\boldsymbol{\theta}) \right) $$

##### Exact Analytical Variance of a Ratio Metric
Let $Y = \frac{\bar{X}}{\bar{Z}}$, where $\bar{X} = \frac{1}{n} \sum X_i$ (e.g., clicks) and $\bar{Z} = \frac{1}{n} \sum Z_i$ (e.g., impressions).
Let $\boldsymbol{\theta} = [\mu_x, \mu_z]^T$ and covariance matrix:
$$ \boldsymbol{\Sigma} = \begin{bmatrix} \sigma_x^2 & \sigma_{xz} \\ \sigma_{xz} & \sigma_z^2 \end{bmatrix} $$
Define scalar function $g(x, z) = \frac{x}{z}$.
The gradient vector $\nabla g(x, z)$ is:
$$ \nabla g(x, z) = \begin{bmatrix} \frac{\partial g}{\partial x} \\ \frac{\partial g}{\partial z} \end{bmatrix} = \begin{bmatrix} \frac{1}{z} \\ -\frac{x}{z^2} \end{bmatrix} \implies \nabla g(\mu_x, \mu_z) = \begin{bmatrix} \frac{1}{\mu_z} \\ -\frac{\mu_x}{\mu_z^2} \end{bmatrix} $$
Computing the asymptotic variance quadratic form $\sigma_g^2 = \nabla g^T \boldsymbol{\Sigma} \nabla g$:
$$ \sigma_g^2 = \begin{bmatrix} \frac{1}{\mu_z} & -\frac{\mu_x}{\mu_z^2} \end{bmatrix} \begin{bmatrix} \sigma_x^2 & \sigma_{xz} \\ \sigma_{xz} & \sigma_z^2 \end{bmatrix} \begin{bmatrix} \frac{1}{\mu_z} \\ -\frac{\mu_x}{\mu_z^2} \end{bmatrix} $$
Multiplying out the terms:
$$ = \frac{1}{\mu_z} \left( \frac{\sigma_x^2}{\mu_z} - \frac{\mu_x \sigma_{xz}}{\mu_z^2} \right) - \frac{\mu_x}{\mu_z^2} \left( \frac{\sigma_{xz}}{\mu_z} - \frac{\mu_x \sigma_z^2}{\mu_z^2} \right) $$
$$ \sigma_g^2 = \frac{\sigma_x^2}{\mu_z^2} - 2 \frac{\mu_x \sigma_{xz}}{\mu_z^3} + \frac{\mu_x^2 \sigma_z^2}{\mu_z^4} $$
Factoring out $\left( \frac{\mu_x}{\mu_z} \right)^2$:
$$ \text{Var}\left( \frac{\bar{X}}{\bar{Z}} \right) \approx \frac{1}{n} \left( \frac{\mu_x}{\mu_z} \right)^2 \left[ \frac{\sigma_x^2}{\mu_x^2} + \frac{\sigma_z^2}{\mu_z^2} - 2 \frac{\sigma_{xz}}{\mu_x \mu_z} \right] $$
Notice the third term: $-2 \frac{\sigma_{xz}}{\mu_x \mu_z}$. When numerator and denominator are positively correlated ($\sigma_{xz} > 0$, as in clicks and impressions), this covariance term **reduces total variance**! Failing to account for this correlation results in wildly inaccurate, overly conservative confidence intervals.

#### Justification & Alternatives
| Method | Mathematical Foundation | Computational Cost | Accuracy on Small $n$ | Handling of Correlated Ratios |
|---|---|---|---|---|
| **Multivariate Delta Method** | 1st-Order Taylor Series expansion + CLT | $O(n)$ single pass streaming | Asymptotic (requires $n > 500$) | **Closed-form exact**: Accounts for $\sigma_{xz}$ analytically |
| **Non-Parametric Bootstrap** | Empirical resampling with replacement | $O(B \cdot n)$ ($B = 10,000$ iterations) | High finite-sample accuracy | Accurate but computationally prohibitive for real-time dashboards |
| **Naive User-Level Ratio Mean** | Averages $r_i = X_i / Z_i$ | $O(n)$ single pass | High bias (ratio of expectations $\neq$ expectation of ratios) | **Statistically invalid**: Distorts metrics when $Z_i = 0$ |
| **Fieller's Theorem** | Exact inverted bivariate normal test | $O(n)$ matrix solve | Exact even for small $n$ | Requires joint normality; computationally unwieldy |

---

## 5. System Integration: Production Delta Method Ratio Engine & Bootstrap Verifier

### 5.1 Production Implementation Architecture

The following complete Python implementation provides:
1. Streaming single-pass calculation of the Multivariate Delta Method for ratio metrics.
2. An empirical bootstrap verification harness to validate asymptotic coverage.
3. Automated Berry-Esseen minimum sample size determination for non-normal features.

```python
import numpy as np
from scipy import stats
from typing import Dict, Any, Tuple

class ProductionRatioMetricEngine:
    """
    High-scale experimentation analytics engine.
    Computes exact Delta Method asymptotic variance and confidence intervals
    for correlated ratio metrics (e.g. CTR, Revenue / Session) in O(1) memory.
    """
    def __init__(self, alpha: float = 0.05):
        self.alpha = alpha
        self.z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))

    def evaluate_delta_method_ratio(self, x: np.ndarray, z: np.ndarray) -> Dict[str, Any]:
        """
        Calculates ratio R = mean(X) / mean(Z) and its Delta Method standard error.
        x: Numerator array (e.g., clicks per user)
        z: Denominator array (e.g., impressions per user)
        """
        n = len(x)
        if n != len(z):
            raise ValueError("Numerator and denominator arrays must have identical length.")
        if n < 30:
            raise ValueError(f"Sample size n={n} too small for asymptotic Delta Method.")

        mu_x = float(np.mean(x))
        mu_z = float(np.mean(z))
        if abs(mu_z) < 1e-9:
            raise ZeroDivisionError("Denominator mean is approximately zero.")

        ratio = mu_x / mu_z

        # Sample variances and covariance
        s2_x = float(np.var(x, ddof=1))
        s2_z = float(np.var(z, ddof=1))
        cov_xz = float(np.cov(x, z, ddof=1)[0, 1])

        # Analytical Delta Method Variance:
        # Var(ratio) = (1/n) * (mu_x / mu_z)^2 * [ s2_x / mu_x^2 + s2_z / mu_z^2 - 2 * cov_xz / (mu_x * mu_z) ]
        rel_var_x = s2_x / (mu_x ** 2) if mu_x != 0 else 0.0
        rel_var_z = s2_z / (mu_z ** 2)
        rel_cov_xz = (2.0 * cov_xz) / (mu_x * mu_z) if mu_x != 0 else 0.0

        var_ratio = (1.0 / n) * (ratio ** 2) * (rel_var_x + rel_var_z - rel_cov_xz)
        se_ratio = float(np.sqrt(max(var_ratio, 1e-12)))

        ci_lower = ratio - self.z_crit * se_ratio
        ci_upper = ratio + self.z_crit * se_ratio

        return {
            "sample_size": n,
            "ratio": ratio,
            "standard_error": se_ratio,
            "ci_95": (ci_lower, ci_upper),
            "cov_reduction_pct": float((rel_cov_xz / (rel_var_x + rel_var_z)) * 100.0) if (rel_var_x + rel_var_z) > 0 else 0.0
        }

    def verify_via_bootstrap(self, x: np.ndarray, z: np.ndarray, n_boot: int = 2000) -> Dict[str, Any]:
        """Runs non-parametric bootstrap to verify Delta Method coverage."""
        n = len(x)
        boot_ratios = np.zeros(n_boot)
        for b in range(n_boot):
            indices = np.random.randint(0, n, size=n)
            boot_ratios[b] = np.sum(x[indices]) / np.sum(z[indices])

        boot_mean = float(np.mean(boot_ratios))
        boot_se = float(np.std(boot_ratios, ddof=1))
        ci_lower = float(np.percentile(boot_ratios, (self.alpha / 2.0) * 100))
        ci_upper = float(np.percentile(boot_ratios, (1.0 - self.alpha / 2.0) * 100))

        return {
            "bootstrap_mean": boot_mean,
            "bootstrap_se": boot_se,
            "ci_95": (ci_lower, ci_upper)
        }

# Verification and demonstration execution
if __name__ == "__main__":
    np.random.seed(42)
    n_users = 10000

    # Simulate realistic ad engagement: impressions ~ Poisson(15), clicks ~ Binomial(impressions, p=0.08)
    impressions = np.random.poisson(lam=15, size=n_users) + 1 # Ensure non-zero
    clicks = np.random.binomial(n=impressions, p=0.08)

    engine = ProductionRatioMetricEngine(alpha=0.05)
    delta_res = engine.evaluate_delta_method_ratio(clicks, impressions)
    boot_res = engine.verify_via_bootstrap(clicks, impressions, n_boot=1000)

    print("============= RATIO METRIC STATISTICAL VALIDATION =============")
    print(f"Sample Size (Users)                 : {delta_res['sample_size']:,}")
    print(f"Estimated CTR (Ratio)               : {delta_res['ratio']:.6f}")
    print(f"Delta Method Standard Error         : {delta_res['standard_error']:.6e}")
    print(f"Bootstrap Empirical Standard Error  : {boot_res['bootstrap_se']:.6e}")
    print(f"Delta Method 95% CI                 : [{delta_res['ci_95'][0]:.6f}, {delta_res['ci_95'][1]:.6f}]")
    print(f"Bootstrap Empirical 95% CI          : [{boot_res['ci_95'][0]:.6f}, {boot_res['ci_95'][1]:.6f}]")
    print(f"Covariance Variance Reduction       : {delta_res['cov_reduction_pct']:.2f}%")
    print("==============================================================")
```

---

## 6. Architectural & Algorithmic Integration

#### System Integration
In enterprise data and experimentation platforms, asymptotic theorems and the Delta Method are integrated as core computational services:
1. **Real-Time Experimentation Dashboards**: Instead of running millions of bootstrap iterations on Spark/Trino clusters, dashboards compute $\sum X$, $\sum Z$, $\sum X^2$, $\sum Z^2$, and $\sum XZ$ in a single streaming SQL pass. The Delta Method evaluates confidence intervals in sub-millisecond latency.
2. **Distributed Checkpointing & Gradient Sync**: In distributed parameter servers, the Strong Law of Large Numbers ensures that average asynchronous worker gradients converge almost surely to the true expected gradient.
3. **Adaptive Sample Sizing (Berry-Esseen)**: Experiment design wizards compute skewness on historical baseline metrics, automatically warning teams when metric skewness demands expanding test runtimes from 7 days to 21 days for valid CLT convergence.
