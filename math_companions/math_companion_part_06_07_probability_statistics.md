# Mathematical Companion to Parts 06 & 07: Unified Estimation Theory, Likelihood Invariance, and Conjugate Inference

This companion provides a rigorous, unified mathematical and systems-engineered bridge between abstract probability theory and applied inferential statistics as covered across Parts 06 and 07. It delves into the foundational mechanics of parametric estimation, establishing the mathematical connections linking likelihood theory, score dynamics, Fisher information geometry, the Cramér-Rao Lower Bound, asymptotic hypothesis testing (the Likelihood Ratio, Wald, and Score triad), and exact Bayesian conjugate updating for real-time streaming production systems.

---

## 1. The Likelihood Principle, Score Function, and Fisher Information Geometry

### 1.1 Likelihood Invariance and Information Curvature

#### Real-World Problem Context
In modern production machine learning architectures—such as real-time click-through rate (CTR) prediction engines, credit risk scoring platforms, and high-frequency automated market making—models operate under stringent latency (sub-10ms) and throughput (tens of thousands of requests per second) constraints. When streaming feature data arrives from distributed event buses (such as Apache Kafka or Apache Pulsar), engineers cannot store infinite history due to memory and cost limits. Instead, parameters $\boldsymbol{\theta} \in \mathbb{R}^p$ governing the conditional probability of events must be estimated continuously under observation noise and potential distribution drift. Understanding the geometrical curvature of the likelihood function allows engineers to quantify the exact precision of these parameter estimates, compute valid confidence intervals, and detect covariate shift before model performance degrades catastrophically in production.

#### Geometric Intuition
Imagine the parameter space as a multi-dimensional topography where the vertical coordinate represents the likelihood of observing our empirical dataset. When our observations contain dense, highly informative signals, the likelihood surface forms a steep, sharp, narrow mountain peak around the true parameter $\boldsymbol{\theta}_0$. A narrow peak means that even a tiny deviation from the peak causes a dramatic collapse in likelihood—hence our estimate has low variance and high certainty. Conversely, if our data is sparse, noisy, or collinear, the likelihood surface resembles a flat, broad plateau. The negative Hessian of the log-likelihood (the curvature) measures how sharply the peak drops off. The Fisher Information is simply the expected curvature of this mountain: steep peaks equal abundant information; flat plateaus equal high uncertainty and statistical instability.

#### Mathematical Mechanism
Let $\mathbf{X} = \{x_1, x_2, \dots, x_n\}$ be an independent and identically distributed (i.i.d.) sample drawn from a probability density or mass function $f(x; \boldsymbol{\theta})$, parameterized by vector $\boldsymbol{\theta} = [\theta_1, \theta_2, \dots, \theta_p]^T \in \Theta \subseteq \mathbb{R}^p$.

The **Likelihood Function** $L(\boldsymbol{\theta}; \mathbf{X})$ reverses the operational perspective of the probability density: it treats the data $\mathbf{X}$ as fixed observations and the parameters $\boldsymbol{\theta}$ as free variables:
$$ L(\boldsymbol{\theta}; \mathbf{X}) = \prod_{i=1}^n f(x_i; \boldsymbol{\theta}) $$

Because products of small probabilities induce numerical underflow in floating-point computation, we monotonically transform the objective to the **Log-Likelihood Function**:
$$ \ell(\boldsymbol{\theta}; \mathbf{X}) = \ln L(\boldsymbol{\theta}; \mathbf{X}) = \sum_{i=1}^n \ln f(x_i; \boldsymbol{\theta}) $$

##### The Score Function and Zero-Mean Expectation
The gradient vector of the log-likelihood with respect to $\boldsymbol{\theta}$ is the **Score Function** $\mathbf{S}(\boldsymbol{\theta}) \in \mathbb{R}^p$:
$$ \mathbf{S}(\boldsymbol{\theta}) = \nabla_{\boldsymbol{\theta}} \ell(\boldsymbol{\theta}; \mathbf{X}) = \sum_{i=1}^n \nabla_{\boldsymbol{\theta}} \ln f(x_i; \boldsymbol{\theta}) $$

*Theorem:* Under standard Fisher regularity conditions (allowing interchange of differentiation and integration), the expected value of the score function evaluated at the true parameter $\boldsymbol{\theta}_0$ is strictly zero:
$$ \mathbb{E}_{\mathbf{X}}\left[ \mathbf{S}(\boldsymbol{\theta}_0) \right] = \mathbf{0} $$

*Analytical Derivation:*
Consider a single observation $X \sim f(x; \boldsymbol{\theta})$. Since $f(x; \boldsymbol{\theta})$ is a valid probability density, its integral across the support $\mathcal{X}$ equals unity:
$$ \int_{\mathcal{X}} f(x; \boldsymbol{\theta}) \, dx = 1 $$
Differentiating both sides with respect to $\boldsymbol{\theta}$:
$$ \nabla_{\boldsymbol{\theta}} \int_{\mathcal{X}} f(x; \boldsymbol{\theta}) \, dx = \nabla_{\boldsymbol{\theta}} (1) = \mathbf{0} $$
Invoking the Leibniz integral rule to pass the gradient operator inside the integral:
$$ \int_{\mathcal{X}} \nabla_{\boldsymbol{\theta}} f(x; \boldsymbol{\theta}) \, dx = \mathbf{0} $$
Applying the logarithmic derivative identity $\nabla_{\boldsymbol{\theta}} f(x; \boldsymbol{\theta}) = f(x; \boldsymbol{\theta}) \nabla_{\boldsymbol{\theta}} \ln f(x; \boldsymbol{\theta})$:
$$ \int_{\mathcal{X}} \left( \nabla_{\boldsymbol{\theta}} \ln f(x; \boldsymbol{\theta}) \right) f(x; \boldsymbol{\theta}) \, dx = \mathbf{0} $$
By definition of mathematical expectation:
$$ \mathbb{E}_X \left[ \nabla_{\boldsymbol{\theta}} \ln f(X; \boldsymbol{\theta}) \right] = \mathbf{0} \implies \mathbb{E}\left[ \mathbf{S}(\boldsymbol{\theta}) \right] = \mathbf{0} $$

##### The Fisher Information Matrix (FIM)
The variance-covariance matrix of the score function is the **Fisher Information Matrix** $\mathbf{I}(\boldsymbol{\theta}) \in \mathbb{R}^{p \times p}$:
$$ \mathbf{I}(\boldsymbol{\theta}) = \text{Cov}(\mathbf{S}(\boldsymbol{\theta})) = \mathbb{E}\left[ \mathbf{S}(\boldsymbol{\theta}) \mathbf{S}(\boldsymbol{\theta})^T \right] - \mathbb{E}\left[ \mathbf{S}(\boldsymbol{\theta}) \right] \mathbb{E}\left[ \mathbf{S}(\boldsymbol{\theta}) \right]^T = \mathbb{E}\left[ \mathbf{S}(\boldsymbol{\theta}) \mathbf{S}(\boldsymbol{\theta})^T \right] $$

*Equivalence to Negative Expected Hessian:*
Under twice-differentiability regularity conditions:
$$ \mathbf{I}(\boldsymbol{\theta}) = -\mathbb{E}\left[ \nabla_{\boldsymbol{\theta}}^2 \ell(\boldsymbol{\theta}; \mathbf{X}) \right] = -\mathbb{E}\left[ \mathbf{H}(\boldsymbol{\theta}) \right] $$

*Proof of Equivalence:*
Start with the identity $\int_{\mathcal{X}} \nabla_{\boldsymbol{\theta}} \ln f(x; \boldsymbol{\theta}) f(x; \boldsymbol{\theta}) dx = \mathbf{0}$. Differentiating once more with respect to $\boldsymbol{\theta}^T$:
$$ \nabla_{\boldsymbol{\theta}} \int_{\mathcal{X}} \left( \nabla_{\boldsymbol{\theta}} \ln f(x; \boldsymbol{\theta}) \right) f(x; \boldsymbol{\theta}) dx = \mathbf{0} $$
Applying the product rule of calculus inside the integral:
$$ \int_{\mathcal{X}} \left[ \nabla_{\boldsymbol{\theta}}^2 \ln f(x; \boldsymbol{\theta}) \cdot f(x; \boldsymbol{\theta}) + \nabla_{\boldsymbol{\theta}} \ln f(x; \boldsymbol{\theta}) \left( \nabla_{\boldsymbol{\theta}} f(x; \boldsymbol{\theta}) \right)^T \right] dx = \mathbf{0} $$
Substituting $\nabla_{\boldsymbol{\theta}} f(x; \boldsymbol{\theta}) = \nabla_{\boldsymbol{\theta}} \ln f(x; \boldsymbol{\theta}) \cdot f(x; \boldsymbol{\theta})$:
$$ \int_{\mathcal{X}} \nabla_{\boldsymbol{\theta}}^2 \ln f(x; \boldsymbol{\theta}) f(x; \boldsymbol{\theta}) dx + \int_{\mathcal{X}} \left( \nabla_{\boldsymbol{\theta}} \ln f(x; \boldsymbol{\theta}) \right) \left( \nabla_{\boldsymbol{\theta}} \ln f(x; \boldsymbol{\theta}) \right)^T f(x; \boldsymbol{\theta}) dx = \mathbf{0} $$
Recognizing expectations:
$$ \mathbb{E}\left[ \nabla_{\boldsymbol{\theta}}^2 \ln f(X; \boldsymbol{\theta}) \right] + \mathbb{E}\left[ \mathbf{S}(\boldsymbol{\theta}) \mathbf{S}(\boldsymbol{\theta})^T \right] = \mathbf{0} $$
$$ \implies \mathbf{I}(\boldsymbol{\theta}) = \mathbb{E}\left[ \mathbf{S}(\boldsymbol{\theta}) \mathbf{S}(\boldsymbol{\theta})^T \right] = -\mathbb{E}\left[ \nabla_{\boldsymbol{\theta}}^2 \ell(\boldsymbol{\theta}) \right] $$
For an i.i.d. sample of size $n$, Fisher Information scales linearly with sample size: $\mathbf{I}_n(\boldsymbol{\theta}) = n \mathbf{I}_1(\boldsymbol{\theta})$.

##### The Cramér-Rao Lower Bound (CRLB)
The Fisher Information defines the absolute physical limit of statistical precision.
*Theorem (Cramér-Rao Inequality):* Let $\hat{\boldsymbol{\theta}}(\mathbf{X})$ be any unbiased estimator of $\boldsymbol{\theta}$ such that $\mathbb{E}[\hat{\boldsymbol{\theta}}] = \boldsymbol{\theta}$. Then the covariance matrix of $\hat{\boldsymbol{\theta}}$ satisfies the matrix inequality:
$$ \text{Cov}(\hat{\boldsymbol{\theta}}) \succeq \mathbf{I}_n(\boldsymbol{\theta})^{-1} $$
meaning that the difference $\text{Cov}(\hat{\boldsymbol{\theta}}) - \mathbf{I}_n(\boldsymbol{\theta})^{-1}$ is positive semi-definite. For a scalar parameter $\theta$:
$$ \text{Var}(\hat{\theta}) \ge \frac{1}{I_n(\theta)} = \frac{1}{n I_1(\theta)} $$

*Proof via Cauchy-Schwarz Inequality:*
Let $\hat{\theta}$ be an unbiased estimator of scalar $\theta$. Since $\mathbb{E}[\hat{\theta}] = \theta$ and $\mathbb{E}[S(\theta)] = 0$:
$$ \text{Cov}(\hat{\theta}, S(\theta)) = \mathbb{E}[(\hat{\theta} - \theta) S(\theta)] = \mathbb{E}\left[ \hat{\theta} \frac{\partial \ell}{\partial \theta} \right] $$
Expanding the expectation:
$$ \mathbb{E}\left[ \hat{\theta} \frac{\partial \ell}{\partial \theta} \right] = \int_{\mathcal{X}^n} \hat{\theta}(\mathbf{x}) \left( \frac{1}{L(\theta; \mathbf{x})} \frac{\partial L(\theta; \mathbf{x})}{\partial \theta} \right) L(\theta; \mathbf{x}) d\mathbf{x} = \int_{\mathcal{X}^n} \hat{\theta}(\mathbf{x}) \frac{\partial L(\theta; \mathbf{x})}{\partial \theta} d\mathbf{x} $$
Interchanging derivative and integral:
$$ = \frac{\partial}{\partial \theta} \int_{\mathcal{X}^n} \hat{\theta}(\mathbf{x}) L(\theta; \mathbf{x}) d\mathbf{x} = \frac{\partial}{\partial \theta} \mathbb{E}[\hat{\theta}] = \frac{\partial}{\partial \theta} (\theta) = 1 $$
By the Cauchy-Schwarz inequality for random variables:
$$ [\text{Cov}(\hat{\theta}, S(\theta))]^2 \le \text{Var}(\hat{\theta}) \text{Var}(S(\theta)) $$
$$ 1^2 \le \text{Var}(\hat{\theta}) \cdot I_n(\theta) \implies \text{Var}(\hat{\theta}) \ge \frac{1}{I_n(\theta)} $$
An estimator that attains the Cramér-Rao Lower Bound is called an **efficient estimator**. Maximum Likelihood Estimators are asymptotically efficient as $n \to \infty$.

#### Justification & Alternatives
Why formulate machine learning parameter optimization around Maximum Likelihood Estimation and Fisher Information versus alternative paradigms like Method of Moments (MoM) or non-parametric empirical risk minimization (ERM)?
- **Statistical Efficiency versus Method of Moments**: Method of Moments estimators equate sample moments to theoretical moments ($\frac{1}{n} \sum X_i^k = \mathbb{E}[X^k]$). While MoM estimators are computationally trivial and require no iterative numerical optimization, they often fail to achieve the Cramér-Rao Lower Bound, resulting in substantially higher estimation variance and wider confidence intervals for identical sample sizes.
- **Asymptotic Optimality**: Under mild regularity conditions, the Maximum Likelihood Estimator is consistent ($\hat{\boldsymbol{\theta}}_{MLE} \xrightarrow{p} \boldsymbol{\theta}_0$), asymptotically normal:
$$ \sqrt{n}(\hat{\boldsymbol{\theta}}_{MLE} - \boldsymbol{\theta}_0) \xrightarrow{d} \mathcal{N}(\mathbf{0}, \mathbf{I}_1(\boldsymbol{\theta}_0)^{-1}) $$
and asymptotically minimax optimal. No other regular estimator can have a smaller asymptotic variance.
- **Functional Invariance**: If $\hat{\boldsymbol{\theta}}$ is the MLE of $\boldsymbol{\theta}$, then for any measurable function $g(\cdot)$, the MLE of $g(\boldsymbol{\theta})$ is simply $g(\hat{\boldsymbol{\theta}})$. Neither least-squares regression nor empirical moment matching possesses this invariance property.
- **Computational Complexity and Trade-offs**: Computing the exact Fisher Information Matrix has an $O(n p^2 + p^3)$ time complexity for sample size $n$ and parameter dimension $p$. In deep neural networks ($p > 10^7$), storing and inverting the full FIM is impossible. Natural Gradient Descent approximates the FIM using Kronecker-factored Approximate Curvature (K-FAC) or diagonal Fisher approximations, trading off second-order geometric precision for $O(p)$ runtime efficiency.

```mermaid
graph TD
    subgraph "The Likelihood-Information Geometry"
        A[Observed Sample Data X_1, ..., X_n] --> B[Log-Likelihood Function ell theta]
        B --> C[Score Function: S theta = grad ell theta]
        C --> D[First Moment: E S theta = 0]
        C --> E[Second Moment: Cov S theta = Fisher Information I theta]
        B --> F[Hessian Curvature: H theta = grad^2 ell theta]
        F --> G[Expected Curvature: -E H theta = I theta]
        E --> H[Cramer-Rao Lower Bound: Var theta_hat >= I theta ^ -1]
        H --> I[Asymptotic Normality of MLE: sqrt n theta_hat - theta -> N 0, I^-1]
    end
```

---

## 2. Maximum Likelihood, Maximum A Posteriori, and Bayesian Updating

### 2.1 The Spectrum of Probabilistic Parameter Estimation

#### Real-World Problem Context
In streaming ad-tech platforms, newly introduced advertisements face the classic "cold start" problem. When an ad has received only 5 impressions and 0 clicks, a pure Maximum Likelihood Estimator calculates a click-through rate of $\hat{p}_{MLE} = 0 / 5 = 0.0$. In an automated second-price auction, bidding algorithms multiplying expected value by $0.0$ will never bid on this ad again, completely freezing exploration and starving potentially lucrative campaigns. Conversely, calculating a full Markov Chain Monte Carlo (MCMC) posterior over millions of candidate ads exceeds latency budgets by three orders of magnitude. Bayesian conjugate updating and Maximum A Posteriori (MAP) estimation resolve this tension by integrating historical baseline priors into closed-form, $O(1)$ analytical parameter updates.

#### Geometric Intuition
Think of Maximum Likelihood Estimation as letting the current observed batch of data shout without restraint. If you toss a coin twice and it lands on heads both times, MLE insists the coin will land on heads 100% of the time. Maximum A Posteriori (MAP) attaches an elastic rubber band to the estimator, anchored at your historical baseline belief (the prior). When data volume is small, the rubber band pulls the parameter back toward the prior mean. As hundreds of data points arrive, the gravitational pull of the likelihood overwhelms the elastic tension of the prior, pulling the estimate toward the empirical truth. Full Bayesian inference does not pick a single point; it maintains the entire probability distribution over all possible universe states.

#### Mathematical Mechanism
Bayes' Theorem for continuous parameter vectors states:
$$ p(\boldsymbol{\theta} \mid \mathbf{X}) = \frac{p(\mathbf{X} \mid \boldsymbol{\theta}) p(\boldsymbol{\theta})}{p(\mathbf{X})} = \frac{L(\boldsymbol{\theta}; \mathbf{X}) p(\boldsymbol{\theta})}{\int_{\Theta} L(\boldsymbol{\theta}'; \mathbf{X}) p(\boldsymbol{\theta}') \, d\boldsymbol{\theta}'} $$
where:
- $p(\boldsymbol{\theta})$ is the **Prior distribution** (beliefs prior to seeing batch $\mathbf{X}$).
- $p(\mathbf{X} \mid \boldsymbol{\theta}) = L(\boldsymbol{\theta}; \mathbf{X})$ is the **Likelihood function**.
- $p(\mathbf{X}) = \int_{\Theta} p(\mathbf{X}, \boldsymbol{\theta}) d\boldsymbol{\theta}$ is the **Marginal Likelihood (Evidence)**.
- $p(\boldsymbol{\theta} \mid \mathbf{X})$ is the **Posterior distribution**.

##### Maximum A Posteriori (MAP) Formulation
The MAP estimator finds the single parameter point maximizing the log-posterior:
$$ \hat{\boldsymbol{\theta}}_{MAP} = \arg\max_{\boldsymbol{\theta}} \ln p(\boldsymbol{\theta} \mid \mathbf{X}) = \arg\max_{\boldsymbol{\theta}} \left[ \ln L(\boldsymbol{\theta}; \mathbf{X}) + \ln p(\boldsymbol{\theta}) - \ln p(\mathbf{X}) \right] $$
Since the evidence $p(\mathbf{X})$ is independent of $\boldsymbol{\theta}$:
$$ \hat{\boldsymbol{\theta}}_{MAP} = \arg\max_{\boldsymbol{\theta}} \left[ \sum_{i=1}^n \ln f(x_i; \boldsymbol{\theta}) + \ln p(\boldsymbol{\theta}) \right] $$

*Regularization Equivalence:*
When parameters are assumed Gaussian distributed $\boldsymbol{\theta} \sim \mathcal{N}(\mathbf{0}, \sigma_0^2 \mathbf{I})$:
$$ \ln p(\boldsymbol{\theta}) = -\frac{p}{2} \ln(2\pi \sigma_0^2) - \frac{1}{2\sigma_0^2} \|\boldsymbol{\theta}\|_2^2 $$
Maximizing the log-posterior is mathematically identical to minimizing negative log-likelihood with an $L_2$ Tikhonov regularization penalty (Ridge) with coefficient $\lambda = \frac{1}{\sigma_0^2}$.
When parameters follow an independent zero-mean Laplace prior $p(\theta_j) = \frac{1}{2b} \exp(-|\theta_j|/b)$, MAP estimation is exactly $L_1$ Lasso regularization with coefficient $\lambda = \frac{1}{b}$.

##### Exact Analytical Conjugate Updating: Beta-Binomial
When the posterior distribution belongs to the same parametric family as the prior distribution, the prior is said to be **conjugate** to the likelihood.

Let $X \sim \text{Binomial}(n, \theta)$ represent the number of successes (clicks) in $n$ trials with conversion probability $\theta \in [0, 1]$.
Assume a conjugate prior $\theta \sim \text{Beta}(\alpha, \beta)$ with probability density:
$$ p(\theta; \alpha, \beta) = \frac{1}{\text{B}(\alpha, \beta)} \theta^{\alpha - 1} (1 - \theta)^{\beta - 1} $$
where $\text{B}(\alpha, \beta) = \frac{\Gamma(\alpha)\Gamma(\beta)}{\Gamma(\alpha + \beta)}$.

The likelihood for observing $k$ successes in $n$ independent trials is:
$$ L(\theta; k, n) = \binom{n}{k} \theta^k (1 - \theta)^{n - k} $$

The posterior density is:
$$ p(\theta \mid k, n) \propto L(\theta; k, n) p(\theta) = \binom{n}{k} \theta^k (1 - \theta)^{n - k} \frac{1}{\text{B}(\alpha, \beta)} \theta^{\alpha - 1} (1 - \theta)^{\beta - 1} $$
Combining exponents of $\theta$ and $(1 - \theta)$:
$$ p(\theta \mid k, n) \propto \theta^{(\alpha + k) - 1} (1 - \theta)^{(\beta + n - k) - 1} $$
Recognizing the kernel of a Beta distribution, the posterior is analytically exact:
$$ \theta \mid k, n \sim \text{Beta}(\alpha' = \alpha + k, \; \beta' = \beta + n - k) $$

*Posterior Moments:*
The expected value of the posterior distribution is:
$$ \mathbb{E}[\theta \mid k, n] = \frac{\alpha + k}{\alpha + \beta + n} $$
This can be rewritten as a convex combination of the prior mean and empirical sample mean:
$$ \mathbb{E}[\theta \mid k, n] = \left( \frac{\alpha + \beta}{\alpha + \beta + n} \right) \left( \frac{\alpha}{\alpha + \beta} \right) + \left( \frac{n}{\alpha + \beta + n} \right) \left( \frac{k}{n} \right) = (1 - w) \mu_{\text{prior}} + w \hat{\theta}_{MLE} $$
where weight $w = \frac{n}{\alpha + \beta + n} \in [0, 1]$.
- As sample size $n \to 0$, $w \to 0$, and the estimator relies 100% on the prior mean.
- As sample size $n \to \infty$, $w \to 1$, and the posterior mean converges to the MLE with zero asymptotic bias.

##### Exact Analytical Conjugate Updating: Normal-Normal
For continuous sensor telemetry $X \sim \mathcal{N}(\mu, \sigma^2)$ with known observation variance $\sigma^2$ and prior $\mu \sim \mathcal{N}(\mu_0, \sigma_0^2)$:
$$ \mu \mid \mathbf{X} \sim \mathcal{N}\left( \mu_n, \sigma_n^2 \right) $$
where precision parameters (inverse variances $\tau = 1/\sigma^2$) update additively:
$$ \frac{1}{\sigma_n^2} = \frac{1}{\sigma_0^2} + \frac{n}{\sigma^2} $$
$$ \mu_n = \sigma_n^2 \left( \frac{\mu_0}{\sigma_0^2} + \frac{\sum_{i=1}^n x_i}{\sigma^2} \right) = \frac{\frac{1}{\sigma_0^2} \mu_0 + \frac{n}{\sigma^2} \bar{x}}{\frac{1}{\sigma_0^2} + \frac{n}{\sigma^2}} $$

#### Justification & Alternatives
| Dimension | Maximum Likelihood Estimation (MLE) | Maximum A Posteriori (MAP) | Full Bayesian Inference |
|---|---|---|---|
| **Objective** | $\arg\max_{\boldsymbol{\theta}} \ell(\boldsymbol{\theta}; \mathbf{X})$ | $\arg\max_{\boldsymbol{\theta}} [\ell(\boldsymbol{\theta}; \mathbf{X}) + \ln p(\boldsymbol{\theta})]$ | $p(\boldsymbol{\theta} \mid \mathbf{X}) = \frac{L(\boldsymbol{\theta})p(\boldsymbol{\theta})}{\int L p d\boldsymbol{\theta}}$ |
| **Output Type** | Single point estimate | Single point estimate | Full probability density function |
| **Small Sample Behavior** | High variance; prone to extreme overfitting (e.g. 0% or 100%) | Regularized by prior; bounded variance | Quantifies full parameter epistemic uncertainty |
| **Computational Cost** | $O(\text{iterations} \cdot \text{grad})$ | $O(\text{iterations} \cdot \text{grad})$ | Intractable in high dimensions; requires MCMC or VI |
| **Invariance** | Invariant under monotonic reparameterization | NOT invariant under reparameterization | Fully invariant under change of variables |
| **Production Fit** | High-throughput batch offline training | Real-time streaming point scoring with priors | High-stakes clinical / risk modeling where uncertainty bounds are critical |

---

## 3. The Hypothesis Testing Trinity: Likelihood Ratio, Wald, and Score Tests

### 3.1 Asymptotic Equivalence and Wilks' Theorem

#### Real-World Problem Context
In automated feature drift detection and Canary deployments, ML platforms must continuously test whether newly arrived live traffic originates from the same distribution as baseline training data ($H_0: \boldsymbol{\theta} = \boldsymbol{\theta}_0$). Re-training or optimizing an entire multi-parameter deep network on incoming production micro-batches is computationally prohibitive and destroys serving throughput. Statistical testing theory provides three fundamentally distinct operational avenues—the Likelihood Ratio Test, the Wald Test, and Rao's Score (Lagrange Multiplier) Test. Choosing the correct test enables zero-overhead drift alerts by evaluating gradients without requiring model re-estimation.

#### Visual Mental Model
Imagine you want to test whether the true summit of a mountain sits at a specific coordinate $\boldsymbol{\theta}_0$.
- **Wald Test**: You hike all the way to the actual mountain peak ($\hat{\boldsymbol{\theta}}_{MLE}$) and measure the horizontal Euclidean/Mahalanobis distance back to $\boldsymbol{\theta}_0$. If the peak is far away, you reject $H_0$. (Requires finding the peak).
- **Likelihood Ratio Test (LRT)**: You measure the vertical elevation difference between the true summit ($L(\hat{\boldsymbol{\theta}})$) and your hypothetical point ($L(\boldsymbol{\theta}_0)$). If the elevation drop is massive, you reject $H_0$. (Requires evaluating height at both points).
- **Score Test (Rao)**: You stand directly at hypothetical point $\boldsymbol{\theta}_0$ without moving an inch. You look down at your feet and measure the steepness of the slope (the gradient/score $\mathbf{S}(\boldsymbol{\theta}_0)$). If you are already at the summit, the ground is completely flat. If the slope is violently steep, you cannot possibly be at the summit, and you reject $H_0$ immediately! (Requires zero hiking; only local slope evaluation).

#### Mathematical Mechanism
Let $H_0: \boldsymbol{\theta} = \boldsymbol{\theta}_0$ versus $H_1: \boldsymbol{\theta} \neq \boldsymbol{\theta}_0$, where $\boldsymbol{\theta} \in \mathbb{R}^p$.

```mermaid
graph LR
    subgraph "The Hypothesis Testing Trinity"
        A[Hypothetical Parameter theta_0 under H_0] -->|Evaluate Local Gradient| B[Score Test R: Requires only theta_0]
        C[Unrestricted MLE theta_hat] -->|Evaluate Distance to theta_0| D[Wald Test W: Requires only theta_hat]
        A -->|Vertical Likelihood Ratio| E[LRT Lambda: Requires both theta_hat and theta_0]
        C -->|Vertical Likelihood Ratio| E
    end
    B --> F[Wilks Theorem: All converge to Chi-Square r degrees of freedom]
    D --> F
    E --> F
```

##### 1. The Likelihood Ratio Test (LRT)
The test statistic compares maximized likelihoods under restricted ($H_0$) and unrestricted parameter spaces:
$$ \Lambda_{LR} = -2 \ln \left( \frac{L(\boldsymbol{\theta}_0; \mathbf{X})}{L(\hat{\boldsymbol{\theta}}_{MLE}; \mathbf{X})} \right) = 2 \left[ \ell(\hat{\boldsymbol{\theta}}_{MLE}) - \ell(\boldsymbol{\theta}_0) \right] $$
*Theorem (Wilks' Theorem):* Under $H_0$, as $n \to \infty$:
$$ \Lambda_{LR} \xrightarrow{d} \chi^2(r) $$
where degrees of freedom $r$ is the number of constrained parameters under $H_0$.

##### 2. The Wald Test
The Wald statistic measures the quadratic distance from $\hat{\boldsymbol{\theta}}_{MLE}$ to $\boldsymbol{\theta}_0$, weighted by the Fisher Information curvature:
$$ W = (\hat{\boldsymbol{\theta}}_{MLE} - \boldsymbol{\theta}_0)^T \mathbf{I}_n(\hat{\boldsymbol{\theta}}_{MLE}) (\hat{\boldsymbol{\theta}}_{MLE} - \boldsymbol{\theta}_0) $$
Asymptotically under $H_0$:
$$ W \xrightarrow{d} \chi^2(r) $$

##### 3. Rao's Score Test (Lagrange Multiplier Test)
The Score statistic evaluates the magnitude of the score vector at the null hypothesis $\boldsymbol{\theta}_0$:
$$ R = \mathbf{S}(\boldsymbol{\theta}_0)^T \mathbf{I}_n(\boldsymbol{\theta}_0)^{-1} \mathbf{S}(\boldsymbol{\theta}_0) $$
Asymptotically under $H_0$:
$$ R \xrightarrow{d} \chi^2(r) $$

*Asymptotic Equivalence Theorem:*
All three test statistics are asymptotically equivalent under the null hypothesis:
$$ \Lambda_{LR} = W + o_p(1) = R + o_p(1) $$
Under local alternatives $\boldsymbol{\theta} = \boldsymbol{\theta}_0 + \frac{\mathbf{h}}{\sqrt{n}}$, all three achieve identical asymptotic statistical power.

#### Justification & Alternatives
In real-world engineering architecture, the choice between LRT, Wald, and Score is strictly dictated by computational complexity and production constraints:
- **Use Rao's Score Test when estimation under the alternative is expensive**: In large language models or deep recommender networks, computing $\hat{\boldsymbol{\theta}}_{MLE}$ on live traffic requires hundreds of gradient descent steps. The Score test requires **zero optimization steps under $H_1$**; we simply pass the production micro-batch through the existing model at $\boldsymbol{\theta}_0$, compute the backward pass gradient $\mathbf{S}(\boldsymbol{\theta}_0)$, and evaluate quadratic form $R$. If $R > \chi^2_{1-\alpha}(r)$, drift is flagged immediately.
- **Use the Wald Test when the unrestricted model is already trained**: If the model is already fully converged and running in production, checking feature significance requires only taking the already computed covariance matrix $\mathbf{I}(\hat{\boldsymbol{\theta}})^{-1}$ and running vector multiplication.
- **Use LRT for structural nested model comparisons**: LRT is the most robust under finite sample sizes because it directly measures log-likelihood ratio drops rather than relying on quadratic Taylor approximations of curvature.

---

## 4. System Integration: Streaming Bayesian Inference and Drift Diagnostics

### 4.1 Production Implementation Architecture

The following complete Python implementation demonstrates:
1. Online conjugate Beta-Binomial updating for streaming click-through rate estimation.
2. Fisher Information calculation and Wald confidence ellipse generation.
3. Automated Rao Score drift testing on incoming streaming batches without model re-training.

```python
import numpy as np
from scipy import stats
from typing import Tuple, Dict, Any

class StreamingBayesianDriftEngine:
    """
    Production-grade streaming estimation and statistical drift detection engine.
    Maintains closed-form Beta-Binomial posterior states and executes Rao Score
    and Wald hypothesis tests on streaming micro-batches.
    """
    def __init__(self, prior_alpha: float = 10.0, prior_beta: float = 90.0):
        # Baseline prior reflecting historical 10% conversion baseline
        self.alpha_0 = float(prior_alpha)
        self.beta_0 = float(prior_beta)
        self.alpha = self.alpha_0
        self.beta = self.beta_0
        self.total_impressions = 0
        self.total_clicks = 0

    def get_posterior_mean(self) -> float:
        """Calculates E[theta | D] analytically in O(1)."""
        return self.alpha / (self.alpha + self.beta)

    def get_posterior_variance(self) -> float:
        """Calculates Var(theta | D) analytically in O(1)."""
        a, b = self.alpha, self.beta
        return (a * b) / ((a + b) ** 2 * (a + b + 1))

    def get_credible_interval(self, coverage: float = 0.95) -> Tuple[float, float]:
        """Computes exact Bayesian credible interval using Beta inverse CDF (PPF)."""
        tail = (1.0 - coverage) / 2.0
        lower = stats.beta.ppf(tail, self.alpha, self.beta)
        upper = stats.beta.ppf(1.0 - tail, self.alpha, self.beta)
        return float(lower), float(upper)

    def update_batch(self, clicks: int, impressions: int) -> None:
        """Executes exact conjugate updating in O(1) time and O(1) memory."""
        if impressions < clicks or impressions < 0 or clicks < 0:
            raise ValueError("Invalid batch observation counts.")
        self.alpha += clicks
        self.beta += (impressions - clicks)
        self.total_impressions += impressions
        self.total_clicks += clicks

    def compute_fisher_information(self, theta: float, n_trials: int) -> float:
        """
        Calculates Fisher Information I_n(theta) = n / (theta * (1 - theta))
        for a Bernoulli/Binomial process.
        """
        theta = np.clip(theta, 1e-6, 1.0 - 1e-6)
        return n_trials / (theta * (1.0 - theta))

    def evaluate_rao_score_test(self, batch_clicks: int, batch_impressions: int, theta_null: float) -> Dict[str, Any]:
        """
        Executes Rao's Score Test against H0: theta = theta_null.
        Crucial: Evaluates gradient strictly under H0 without fitting theta_MLE.
        Score S(theta_0) = (k - n * theta_0) / (theta_0 * (1 - theta_0))
        """
        theta_0 = np.clip(theta_null, 1e-6, 1.0 - 1e-6)
        n = batch_impressions
        k = batch_clicks
        
        # 1. Score function evaluation at null
        score = (k - n * theta_0) / (theta_0 * (1.0 - theta_0))
        
        # 2. Fisher information evaluation at null
        fisher_info = self.compute_fisher_information(theta_0, n)
        
        # 3. Rao Score Test Statistic: R = S(theta_0)^2 / I(theta_0)
        score_stat = (score ** 2) / fisher_info
        
        # 4. Asymptotic P-value from Chi-Square(df=1) distribution
        p_value = 1.0 - stats.chi2.cdf(score_stat, df=1)
        
        return {
            "test": "Rao_Score_Test",
            "score_statistic": float(score_stat),
            "p_value": float(p_value),
            "drift_detected": bool(p_value < 0.01),
            "null_theta": theta_0,
            "sample_n": n,
            "sample_k": k
        }

    def evaluate_wald_test(self, batch_clicks: int, batch_impressions: int, theta_null: float) -> Dict[str, Any]:
        """
        Executes Wald Test against H0: theta = theta_null.
        Computes MLE on batch and checks quadratic distance weighted by Fisher Info.
        """
        n = batch_impressions
        k = batch_clicks
        theta_mle = np.clip(k / max(n, 1), 1e-6, 1.0 - 1e-6)
        fisher_info_mle = self.compute_fisher_information(theta_mle, n)
        
        wald_stat = (theta_mle - theta_null) ** 2 * fisher_info_mle
        p_value = 1.0 - stats.chi2.cdf(wald_stat, df=1)
        
        return {
            "test": "Wald_Test",
            "wald_statistic": float(wald_stat),
            "p_value": float(p_value),
            "drift_detected": bool(p_value < 0.01),
            "theta_mle": float(theta_mle)
        }

# Verification and simulation run
if __name__ == "__main__":
    engine = StreamingBayesianDriftEngine(prior_alpha=20, prior_beta=180) # Prior mean = 10%
    print(f"Initial Prior Mean: {engine.get_posterior_mean():.4f}")
    ci = engine.get_credible_interval(0.95)
    print(f"Initial 95% Credible Interval: [{ci[0]:.4f}, {ci[1]:.4f}]")

    # Ingest baseline traffic (1,000 impressions, 105 clicks)
    engine.update_batch(clicks=105, impressions=1000)
    print(f"Updated Posterior Mean (Normal Traffic): {engine.get_posterior_mean():.4f}")

    # Ingest anomalous batch (500 impressions, 95 clicks -> 19% CTR drift)
    # Test for drift against original 10% null without re-training model
    drift_result = engine.evaluate_rao_score_test(batch_clicks=95, batch_impressions=500, theta_null=0.10)
    print(f"Drift Score Stat: {drift_result['score_statistic']:.3f}, P-Value: {drift_result['p_value']:.4e}")
    print(f"Drift Detected: {drift_result['drift_detected']}")
```

---

## 5. Architectural & Algorithmic Integration

#### System Integration
In an end-to-end enterprise ML platform, estimation theory and hypothesis testing form the core statistical spine across the data and feature serving planes:
1. **Feature Store Ingestion**: Upstream Kafka streaming topics deliver feature micro-batches. Streaming Bayesian filters continuously track moving click rates, latency percentiles, and imputation parameters with $O(1)$ memory consumption.
2. **Online Drift Detection Worker**: Runs lightweight Rao Score tests directly on inference feature vectors against logged training distribution parameters $\boldsymbol{\theta}_0$. When $p < 0.001$, an automated trigger dispatches an alert to pager duty and switches traffic to a fallback shadow model.
3. **Bandit Exploration Policies**: The Beta-Binomial posterior serves directly as the sampling distribution in **Thompson Sampling** multi-armed bandit microservices, naturally balancing exploration of uncertain ads against exploitation of proven high-CTR items.
