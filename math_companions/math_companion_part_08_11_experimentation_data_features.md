# Mathematical Companion to Parts 08–11: Causal Inference, Potential Outcomes, and Feature Information Theory

This companion provides an advanced, unified mathematical foundation bridging observational experimentation, causal inference, and feature information theory as covered across Parts 08 through 11. It delivers a rigorous treatment of the Rubin Causal Model, Stable Unit Treatment Value Assumption (SUTVA) network violations, Pearl's structural causal diagrams and $d$-separation calculus, Inverse Probability Weighting (IPW), the analytical proof of Augmented IPW (AIPW / Doubly Robust) estimation, Shannon entropy, Kullback-Leibler divergence non-negativity, Mutual Information feature selection, and the Information Bottleneck principle.

---

## 1. The Rubin Causal Model, Potential Outcomes, and SUTVA Violations

### 1.1 The Fundamental Problem of Causal Inference and Network Interference

#### Real-World Problem Context
In observational enterprise data (e.g., assessing whether a VIP loyalty program causes customers to spend more, or measuring whether a new drug reduces hospital readmission rates), direct A/B testing is often legally, ethically, or commercially infeasible. If an analytics team simply compares the average revenue of VIP members against non-VIP members, the estimate is deeply confounded: VIP members were already high-income, enthusiastic power users before joining the program. Furthermore, in two-sided ride-sharing and delivery marketplaces (e.g., Uber, DoorDash), assigning a surge pricing algorithm to one driver immediately cannibalizes ride requests from neighboring control drivers. The Rubin Causal Model formalizes potential outcomes and defines the exact conditions under which causal effects can be identified from observational logs.

#### Visual Mental Model
Imagine parallel dimensions in a multiverse. For every customer $i$, there exist two alternate realities:
1. Dimension 1: The customer is given the VIP loyalty status, spending $Y_i(1)$ dollars.
2. Dimension 0: The identical customer is NOT given VIP status, spending $Y_i(0)$ dollars.

The true causal treatment effect for this individual is the difference between these two parallel realities: $\tau_i = Y_i(1) - Y_i(0)$. But in our physical universe, an individual cannot simultaneously be both treated and untreated! We observe only one branch of the multiverse; the other branch is forever lost as a "counterfactual." Causal inference is fundamentally an imputation problem: how do we mathematically infer the missing counterfactual outcomes?

#### Mathematical Mechanism
Let $D_i \in \{0, 1\}$ denote the binary treatment indicator for unit $i$ ($D_i = 1$ for Treatment, $D_i = 0$ for Control).
Let $Y_i(1) \in \mathbb{R}$ denote the **Potential Outcome** if unit $i$ receives treatment.
Let $Y_i(0) \in \mathbb{R}$ denote the **Potential Outcome** if unit $i$ receives control.

##### The Fundamental Equation of Causal Inference
The observed outcome $Y_i$ is a deterministic realization of the potential outcomes gated by treatment assignment:
$$ Y_i = D_i Y_i(1) + (1 - D_i) Y_i(0) $$
The individual treatment effect is $\tau_i = Y_i(1) - Y_i(0)$, which is fundamentally unobservable for any individual.

##### Target Causal Estimands
- **Average Treatment Effect (ATE):**
$$ \tau_{\text{ATE}} = \mathbb{E}\left[ Y(1) - Y(0) \right] $$
- **Average Treatment Effect on the Treated (ATT):**
$$ \tau_{\text{ATT}} = \mathbb{E}\left[ Y(1) - Y(0) \mid D = 1 \right] $$
- **Conditional Average Treatment Effect (CATE / Heterogeneous Treatment Effects):**
$$ \tau(x) = \mathbb{E}\left[ Y(1) - Y(0) \mid X = x \right] $$

##### The Stable Unit Treatment Value Assumption (SUTVA)
Identification of treatment effects requires two fundamental postulates:
1. **No Interference (Individual Isolation):** The potential outcome of unit $i$ is independent of the treatment assigned to any other unit $j \neq i$:
$$ Y_i(D_1, \dots, D_i, \dots, D_N) = Y_i(D_i) $$
2. **No Hidden Variations of Treatment:** The treatment administered to unit $i$ corresponds to an identical, well-defined intervention (no varying versions or dosages).

##### SUTVA Violations in Two-Sided Marketplaces
In physical logistics and social network systems, SUTVA is violated routinely:
- **Supply Spillover (Driver Contention):** If an algorithm gives a bonus to Treatment drivers in Manhattan, they accept rides faster, leaving fewer passengers for Control drivers. The control group is actively harmed by the treatment, creating an artificial negative bias that inflates the perceived treatment lift:
$$ \mathbb{E}[Y_C \mid \text{Spillover}] < Y_C(0) \implies \hat{\tau}_{\text{naive}} = \bar{Y}_T - \bar{Y}_C > \tau_{\text{true}} $$
- **Social Network Spillover:** If an influencer receives a new sharing feature, their friends (in the control group) receive more notifications, altering their control behavior.

*Engineering Mitigations for SUTVA Violations:*
1. **Cluster-Randomized Controlled Trials:** Randomize entire geographic markets (e.g., Treatment = Chicago, Control = Philadelphia) or graph clusters identified via community detection algorithms.
2. **Switchback Experiments:** Alternate treatment and control across sequential time windows (e.g., 30-minute intervals) across the entire city, absorbing network interference into temporal wash-out periods.

---

## 2. Pearl's Structural Causal Models, DAGs, and d-Separation

### 2.1 The Geometry of Causal Graphs and Backdoor Adjustments

#### Real-World Problem Context
In machine learning feature engineering, adding more features is not always better. For example, if a credit scoring model conditions on a post-treatment variable (such as `account_closure_date` when predicting loan default risk), it introduces severe selection bias. Even worse, conditioning on a common effect of two independent variables (a collider) manufactures a fake correlation where none existed (Berkson's paradox). Judea Pearl's do-calculus and Directed Acyclic Graphs (DAGs) provide graph-theoretic criteria ($d$-separation and the Backdoor Criterion) to determine mathematically which features must be controlled for and which features must be strictly excluded.

#### Visual Mental Model
Think of a causal graph as a plumbing system where water flows along directional pipes.
- **Chains ($X \to Z \to Y$)**: Water flows from $X$ through $Z$ into $Y$. If you shut off valve $Z$ (condition on $Z$), the flow is blocked.
- **Forks ($X \leftarrow Z \to Y$)**: A shared reservoir $Z$ pumps water into both $X$ and $Y$, creating a spurious association. Shutting off valve $Z$ blocks the backdoor confounding.
- **Colliders ($X \to Z \leftarrow Y$)**: Two separate pipes pour water into a shared drain $Z$. Normally, the pipes do not communicate. But if the drain gets plugged (you condition on collider $Z$), water backs up between $X$ and $Y$, creating an artificial connection!

```mermaid
graph TD
    subgraph "The Three Fundamental Causal Junctions"
        A[Chain: X -> Z -> Y] -->|Condition on Z| B[Path BLOCKED: X indep Y given Z]
        C[Fork: X <- Z -> Y Confounder] -->|Condition on Z| D[Backdoor BLOCKED: Spurious link removed]
        E[Collider: X -> Z <- Y Collider] -->|Condition on Z| F[Path OPENED: Manufactured Spurious Correlation!]
    end
```

#### Mathematical Mechanism
Let $\mathcal{G} = (\mathcal{V}, \mathcal{E})$ be a Directed Acyclic Graph where nodes $\mathcal{V}$ represent random variables and directed edges $\mathcal{E}$ represent direct causal mechanisms.

##### The d-Separation Criterion
A path $p$ between nodes $X$ and $Y$ is **blocked (d-separated)** by a conditioning set $\mathcal{Z}$ if and only if:
1. $p$ contains a chain ($A \to B \to C$) or a fork ($A \leftarrow B \to C$) such that the middle node $B \in \mathcal{Z}$, OR
2. $p$ contains a collider ($A \to B \leftarrow C$) such that the middle node $B \notin \mathcal{Z}$ and no descendant of $B$ is in $\mathcal{Z}$.

If all paths between $X$ and $Y$ are d-separated by $\mathcal{Z}$, then $X$ and $Y$ are conditionally independent given $\mathcal{Z}$:
$$ (X \perp Y \mid \mathcal{Z})_{\mathcal{G}} \implies P(X, Y \mid \mathcal{Z}) = P(X \mid \mathcal{Z}) P(Y \mid \mathcal{Z}) $$

##### The Backdoor Criterion and Adjustment Formula
*Definition (Backdoor Criterion):* A set of variables $\mathcal{Z}$ satisfies the backdoor criterion relative to ordered pair $(X, Y)$ if:
1. No node in $\mathcal{Z}$ is a descendant of $X$, and
2. $\mathcal{Z}$ blocks every path between $X$ and $Y$ that contains an arrow into $X$ (backdoor paths).

*Theorem (Backdoor Adjustment Formula):* If $\mathcal{Z}$ satisfies the backdoor criterion, the causal effect of an intervention $\text{do}(X = x)$ is identified from observational conditional probabilities:
$$ P(Y = y \mid \text{do}(X = x)) = \sum_{\mathbf{z}} P(Y = y \mid X = x, \mathbf{Z} = \mathbf{z}) P(\mathbf{Z} = \mathbf{z}) $$
Notice that the intervention operator $\text{do}(X = x)$ is completely eliminated on the right-hand side, allowing causal effects to be estimated from purely observational feature stores!

---

## 3. Propensity Scores, IPW, and Doubly Robust (AIPW) Estimation

### 3.1 The Analytical Proof of Double Robustness

#### Real-World Problem Context
In medical AI and ad-tech conversion attribution, observational datasets have severe selection bias: older patients receive the treatment far more frequently than young patients. To eliminate confounding, engineers fit propensity models $e(X) = P(D = 1 \mid X)$. However, standard Inverse Probability Weighting (IPW) suffers from extreme variance when propensities approach 0 or 1. If the propensity model is slightly misspecified, IPW yields wildly inaccurate treatment estimates. The **Augmented Inverse Probability Weighting (AIPW)** estimator combines an outcome regression model with a propensity model, guaranteeing consistent causal estimates if **either** model is correctly specified.

#### Visual Mental Model
Imagine an airplane equipped with two independent flight navigation systems: System A (Outcome Regression Model) and System B (Propensity Score Model). If System A calculates the trajectory perfectly, the plane lands smoothly even if System B fails. If System B calculates wind resistance perfectly, the plane lands smoothly even if System A is completely malfunctioning. The plane only crashes if **both navigation systems fail at the exact same time**. This dual-redundant safety net is the mathematical definition of Double Robustness!

#### Mathematical Mechanism
Assume standard identification conditions:
1. **Unconfoundedness (Conditional Ignorability):** $(Y(1), Y(0)) \perp D \mid X$
2. **Positivity (Overlap):** $0 < e(X) < 1$ for all $X$, where $e(X) = P(D = 1 \mid X)$ is the **Propensity Score**.

##### 1. The Inverse Probability Weighting (IPW) Estimator
$$ \hat{\tau}_{\text{IPW}} = \frac{1}{n} \sum_{i=1}^n \left[ \frac{D_i Y_i}{e(X_i)} - \frac{(1 - D_i) Y_i}{1 - e(X_i)} \right] $$
*Failure Mode:* If a user has propensity $e(X_i) = 0.001$, the weight $\frac{1}{e(X_i)} = 1000$ multiplies their observation by 1,000, exploding the variance of the estimator.

##### 2. The Augmented Inverse Probability Weighting (AIPW) Estimator
Let $\mu_1(X) = \mathbb{E}[Y \mid D = 1, X]$ and $\mu_0(X) = \mathbb{E}[Y \mid D = 0, X]$ be regression models predicting outcomes under treatment and control.
The AIPW estimator is:
$$ \hat{\tau}_{\text{AIPW}} = \frac{1}{n} \sum_{i=1}^n \left[ \hat{\mu}_1(X_i) - \hat{\mu}_0(X_i) + \frac{D_i (Y_i - \hat{\mu}_1(X_i))}{e(X_i)} - \frac{(1 - D_i)(Y_i - \hat{\mu}_0(X_i))}{1 - e(X_i)} \right] $$

##### Rigorous Proof of Double Robustness
We must prove that $\mathbb{E}[\hat{\tau}_{\text{AIPW}}] = \tau_{\text{ATE}}$ if either:
- Case 1: Outcome models $\hat{\mu}_1, \hat{\mu}_0$ are correct (even if $e(X)$ is arbitrary).
- Case 2: Propensity model $e(X)$ is correct (even if outcome models $\hat{\mu}_1, \hat{\mu}_0$ are arbitrary).

*Proof for the Treatment Component $\mathbb{E}\left[ \hat{\mu}_1(X) + \frac{D(Y - \hat{\mu}_1(X))}{e(X)} \right]$:*
Applying the Law of Iterated Expectations, conditioning on features $X$:
$$ \mathbb{E}\left[ \hat{\mu}_1(X) + \frac{D(Y - \hat{\mu}_1(X))}{e(X)} \mathrel{\Big|} X \right] = \hat{\mu}_1(X) + \frac{\mathbb{E}[D(Y - \hat{\mu}_1(X)) \mid X]}{e(X)} $$
Since $Y = Y(1)$ when $D = 1$:
$$ \mathbb{E}[D(Y - \hat{\mu}_1(X)) \mid X] = \mathbb{E}[D(Y(1) - \hat{\mu}_1(X)) \mid X] $$
By conditional unconfoundedness $D \perp Y(1) \mid X$:
$$ = \mathbb{E}[D \mid X] \mathbb{E}[Y(1) - \hat{\mu}_1(X) \mid X] = P(D = 1 \mid X) \left( \mathbb{E}[Y(1) \mid X] - \hat{\mu}_1(X) \right) $$
Let $e^*(X) = P(D = 1 \mid X)$ be the true propensity score, and let $\mu_1^*(X) = \mathbb{E}[Y(1) \mid X]$ be the true outcome function.
The expectation becomes:
$$ \hat{\mu}_1(X) + \frac{e^*(X)}{e(X)} \left( \mu_1^*(X) - \hat{\mu}_1(X) \right) $$

*Case 1: The Outcome Model is Correct ($\hat{\mu}_1(X) = \mu_1^*(X)$)*
$$ \hat{\mu}_1(X) + \frac{e^*(X)}{e(X)} \left( \mu_1^*(X) - \mu_1^*(X) \right) = \mu_1^*(X) + \frac{e^*(X)}{e(X)}(0) = \mu_1^*(X) = \mathbb{E}[Y(1) \mid X] $$
The estimate is exactly unbiased, **regardless of what misspecified function $e(X)$ was used**!

*Case 2: The Propensity Model is Correct ($e(X) = e^*(X)$)*
$$ \hat{\mu}_1(X) + \frac{e^*(X)}{e^*(X)} \left( \mu_1^*(X) - \hat{\mu}_1(X) \right) = \hat{\mu}_1(X) + 1 \cdot \left( \mu_1^*(X) - \hat{\mu}_1(X) \right) = \mu_1^*(X) = \mathbb{E}[Y(1) \mid X] $$
The estimate is exactly unbiased, **regardless of what misspecified function $\hat{\mu}_1(X)$ was used**!

By identical algebra on the control component, $\mathbb{E}[\hat{\tau}_{\text{AIPW}}] = \mathbb{E}[Y(1) - Y(0)] = \tau_{\text{ATE}}$, proving that AIPW is unconditionally **Doubly Robust**.

#### Justification & Alternatives
| Causal Estimator | Unconfoundedness Required | Model Dependencies | Vulnerability to Extreme Propensities | Asymptotic Efficiency |
|---|---|---|---|---|
| **Naive OLS Difference in Means** | Unconfoundedness | Assumes zero selection bias | None | Biased in observational data |
| **Outcome Regression G-Formula** | Unconfoundedness | Relies 100% on $\hat{\mu}(X)$ correctness | None | Highly biased if regression is misspecified |
| **Propensity Score Matching (PSM)** | Unconfoundedness | Relies 100% on $e(X)$ | Moderate | Discards unmatched data; high variance |
| **Inverse Probability Weighting (IPW)** | Unconfoundedness | Relies 100% on $e(X)$ | **Catastrophic variance explosion** | Efficient only if $e(X)$ is perfect |
| **Augmented IPW (Doubly Robust)** | Unconfoundedness | **Doubly Robust**: Requires EITHER $\hat{\mu}$ OR $e(X)$ | **Protected**: Residualized numerators dampen extremes | **Semiparametrically Efficient** (achieves CRLB) |

---

## 4. Information Theory for Feature Selection and Representations

### 4.1 Entropy, Divergence, and the Information Bottleneck

#### Real-World Problem Context
In machine learning pipelines dealing with thousands of sparse, non-linear features (e.g., text token features, user click histories, genomic sequences), linear correlation coefficients (Pearson $r$) fail completely because they detect only linear relationships. A feature with $Y = X^2$ has Pearson correlation $r = 0$, leading naive feature selectors to discard it. Information theory provides non-parametric, non-linear metrics that quantify the exact reduction in uncertainty provided by any feature.

#### Visual Mental Model
Imagine you are playing a game of "20 Questions" to guess an unknown animal.
- **Shannon Entropy $H(X)$**: Measures how fundamentally difficult the game is—how many yes/no questions you must ask on average to guess the answer.
- **Mutual Information $I(X; Y)$**: Measures how many questions the observation of feature $X$ saves you when trying to guess target $Y$. If knowing $X$ saves you 5 questions, $I(X; Y) = 5$ bits.
- **KL-Divergence $D_{\text{KL}}(P \parallel Q)$**: Measures the cost of being wrong. If nature generates events via distribution $P$, but you encoded your communication system using model $Q$, KL-divergence is the number of wasted bits transmitted per message.

#### Mathematical Mechanism

##### 1. Shannon Entropy
For a discrete random variable $X$ with probability mass function $P(X)$:
$$ H(X) = -\sum_{x \in \mathcal{X}} P(x) \log_2 P(x) = \mathbb{E}\left[ \log_2 \frac{1}{P(X)} \right] $$

##### 2. Kullback-Leibler Divergence (Relative Entropy)
$$ D_{\text{KL}}(P \parallel Q) = \sum_{x \in \mathcal{X}} P(x) \ln\left( \frac{P(x)}{Q(x)} \right) = \mathbb{E}_P\left[ \ln \frac{P(X)}{Q(X)} \right] $$

*Proof of Non-Negativity ($D_{\text{KL}}(P \parallel Q) \ge 0$ - Gibbs' Inequality):*
Consider the negative divergence:
$$ -D_{\text{KL}}(P \parallel Q) = -\sum_{x} P(x) \ln\left( \frac{P(x)}{Q(x)} \right) = \sum_{x} P(x) \ln\left( \frac{Q(x)}{P(x)} \right) = \mathbb{E}_P\left[ \ln\left( \frac{Q(X)}{P(X)} \right) \right] $$
Because the natural logarithm $f(t) = \ln(t)$ is strictly concave ($\frac{d^2}{dt^2}\ln(t) = -\frac{1}{t^2} < 0$), **Jensen's Inequality** states that $\mathbb{E}[f(T)] \le f(\mathbb{E}[T])$:
$$ \mathbb{E}_P\left[ \ln\left( \frac{Q(X)}{P(X)} \right) \right] \le \ln\left( \mathbb{E}_P\left[ \frac{Q(X)}{P(X)} \right] \right) $$
Evaluating the expectation inside the logarithm:
$$ \mathbb{E}_P\left[ \frac{Q(X)}{P(X)} \right] = \sum_{x} P(x) \frac{Q(x)}{P(x)} = \sum_{x} Q(x) = 1 $$
Therefore:
$$ -D_{\text{KL}}(P \parallel Q) \le \ln(1) = 0 \implies D_{\text{KL}}(P \parallel Q) \ge 0 $$
Furthermore, $D_{\text{KL}}(P \parallel Q) = 0$ if and only if $\frac{Q(x)}{P(x)} = 1$ almost everywhere ($P = Q$).

##### 3. Mutual Information (MI)
Mutual Information measures the reduction in uncertainty of $Y$ given knowledge of $X$:
$$ I(X; Y) = H(Y) - H(Y \mid X) = \sum_{x \in \mathcal{X}} \sum_{y \in \mathcal{Y}} P(x, y) \log_2 \left( \frac{P(x, y)}{P(x) P(y)} \right) = D_{\text{KL}}(P(X, Y) \parallel P(X)P(Y)) $$
Properties:
- $I(X; Y) \ge 0$ with equality if and only if $X$ and $Y$ are completely independent ($X \perp Y$).
- Symmetry: $I(X; Y) = I(Y; X)$.
- Captures all non-linear, non-monotonic, and higher-order geometric dependencies.

##### 4. The Information Bottleneck Principle (Tishby)
When learning an internal latent representation $Z$ of input $X$ to predict label $Y$, we seek a representation that compresses $X$ while preserving predictive information about $Y$:
$$ \min_{p(z \mid x)} \left[ I(X; Z) - \beta I(Z; Y) \right] $$
where parameter $\beta > 0$ operates as a Lagrange multiplier balancing compression ($I(X; Z)$) against predictive accuracy ($I(Z; Y)$). The Information Bottleneck provides the foundational mathematical objective underlying variational autoencoders (VAEs) and self-supervised contrastive learning.

---

## 5. System Integration: Production AIPW Causal Estimator & Mutual Information Engine

### 5.1 Production Implementation Architecture

The following complete Python implementation provides:
1. An end-to-end Doubly Robust (AIPW) causal inference estimator with propensity trimming and 2-fold cross-fitting.
2. A fast Mutual Information feature selection scanner capturing non-linear relationships.
3. Complete statistical validation comparing naive observational differences against AIPW ground truth.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from typing import Dict, Any, Tuple

class ProductionAIPWCausalEstimator:
    """
    Production-grade Augmented Inverse Probability Weighting (AIPW) causal estimator.
    Implements cross-fitting and propensity trimming to guarantee double robustness
    and semiparametric efficiency in observational studies.
    """
    def __init__(self, propensity_clip: float = 0.02):
        self.clip = propensity_clip
        self.propensity_model = LogisticRegression(penalty='l2', C=1.0, max_iter=500)
        self.outcome_model_trt = Ridge(alpha=1.0)
        self.outcome_model_ctrl = Ridge(alpha=1.0)

    def estimate_ate(self, X: np.ndarray, D: np.ndarray, Y: np.ndarray) -> Dict[str, Any]:
        """
        Estimates Average Treatment Effect (ATE) via 2-fold cross-fitted AIPW.
        X: Confounder matrix (n_samples, p_features)
        D: Binary treatment indicator (n_samples,)
        Y: Observed continuous outcome (n_samples,)
        """
        n = len(Y)
        indices = np.arange(n)
        np.random.shuffle(indices)
        
        split = n // 2
        fold1_idx, fold2_idx = indices[:split], indices[split:]
        
        # Cross-fitting: Train models on Fold 1, predict on Fold 2; and vice-versa
        tau_fold2, se_fold2 = self._fit_and_predict_fold(X[fold1_idx], D[fold1_idx], Y[fold1_idx],
                                                         X[fold2_idx], D[fold2_idx], Y[fold2_idx])
        
        tau_fold1, se_fold1 = self._fit_and_predict_fold(X[fold2_idx], D[fold2_idx], Y[fold2_idx],
                                                         X[fold1_idx], D[fold1_idx], Y[fold1_idx])

        # Aggregate cross-fitted estimates
        ate_estimate = float((tau_fold1 + tau_fold2) / 2.0)
        pooled_se = float(np.sqrt((se_fold1 ** 2 + se_fold2 ** 2) / 4.0))
        
        ci_lower = ate_estimate - 1.96 * pooled_se
        ci_upper = ate_estimate + 1.96 * pooled_se

        # Compute naive observational difference for comparison
        naive_ate = float(np.mean(Y[D == 1]) - np.mean(Y[D == 0]))

        return {
            "naive_observational_diff": naive_ate,
            "aipw_doubly_robust_ate": ate_estimate,
            "standard_error": pooled_se,
            "ci_95": (ci_lower, ci_upper),
            "confounding_bias_removed": naive_ate - ate_estimate
        }

    def _fit_and_predict_fold(self, X_train, D_train, Y_train, X_eval, D_eval, Y_eval) -> Tuple[float, float]:
        # 1. Fit Propensity Model on train fold
        self.propensity_model.fit(X_train, D_train)
        raw_propensity = self.propensity_model.predict_proba(X_eval)[:, 1]
        e_eval = np.clip(raw_propensity, self.clip, 1.0 - self.clip)

        # 2. Fit Outcome Models on train fold
        idx_trt_train = (D_train == 1)
        idx_ctrl_train = (D_train == 0)
        self.outcome_model_trt.fit(X_train[idx_trt_train], Y_train[idx_trt_train])
        self.outcome_model_ctrl.fit(X_train[idx_ctrl_train], Y_train[idx_ctrl_train])

        # 3. Predict counterfactual outcomes on eval fold
        mu1_eval = self.outcome_model_trt.predict(X_eval)
        mu0_eval = self.outcome_model_ctrl.predict(X_eval)

        # 4. Compute AIPW Doubly Robust influence scores per user
        # tau_i = mu1(X_i) - mu0(X_i) + D_i(Y_i - mu1(X_i))/e(X_i) - (1-D_i)(Y_i - mu0(X_i))/(1-e(X_i))
        trt_correction = (D_eval * (Y_eval - mu1_eval)) / e_eval
        ctrl_correction = ((1.0 - D_eval) * (Y_eval - mu0_eval)) / (1.0 - e_eval)
        
        individual_scores = (mu1_eval - mu0_eval) + trt_correction - ctrl_correction
        fold_ate = float(np.mean(individual_scores))
        fold_se = float(np.std(individual_scores, ddof=1) / np.sqrt(len(individual_scores)))

        return fold_ate, fold_se

class ProductionMutualInformationScanner:
    """Computes discrete Mutual Information for non-linear feature screening."""
    @staticmethod
    def calculate_mutual_information(x_discrete: np.ndarray, y_discrete: np.ndarray) -> float:
        """Calculates I(X; Y) = H(X) + H(Y) - H(X, Y) in bits."""
        n = len(x_discrete)
        # Joint probability table
        unique_x, x_inv = np.unique(x_discrete, return_inverse=True)
        unique_y, y_inv = np.unique(y_discrete, return_inverse=True)
        
        joint_counts = np.zeros((len(unique_x), len(unique_y)))
        for xi, yi in zip(x_inv, y_inv):
            joint_counts[xi, yi] += 1
        joint_p = joint_counts / n
        
        px = np.sum(joint_p, axis=1)
        py = np.sum(joint_p, axis=0)
        
        # Non-zero masking for stable log2
        nonzero = joint_p > 0
        mi = np.sum(joint_p[nonzero] * np.log2(joint_p[nonzero] / (px[:, None] * py[None, :])[nonzero]))
        return float(max(0.0, mi))

# Verification and demonstration execution
if __name__ == "__main__":
    np.random.seed(42)
    n_samples = 10000
    
    # Confounders: Age, Income, Past Activity
    age = np.random.normal(45, 12, size=n_samples)
    income = np.random.normal(75, 25, size=n_samples)
    past_activity = np.random.exponential(5, size=n_samples)
    X = np.column_stack([age, income, past_activity])

    # Confounded Treatment: Wealthier and older customers self-select into treatment
    logits = -3.0 + 0.04 * age + 0.02 * income + 0.10 * past_activity
    true_propensity = 1.0 / (1.0 + np.exp(-logits))
    D = (np.random.rand(n_samples) < true_propensity).astype(int)

    # Outcome: TRUE TREATMENT EFFECT IS EXACTLY 5.0 UNITS
    # But observed outcome is confounded by income and age
    true_ate = 5.0
    baseline_spending = 20.0 + 0.5 * age + 0.8 * income + np.random.normal(0, 5, size=n_samples)
    Y = baseline_spending + true_ate * D

    estimator = ProductionAIPWCausalEstimator(propensity_clip=0.01)
    results = estimator.estimate_ate(X, D, Y)

    print("=============== OBSERVATIONAL CAUSAL INFERENCE REPORT ===============")
    print(f"Ground Truth Causal Treatment Effect : {true_ate:.2f}")
    print(f"Naive Observational Difference (Biased): {results['naive_observational_diff']:.2f}")
    print(f"AIPW Doubly Robust Estimated ATE     : {results['aipw_doubly_robust_ate']:.2f}")
    print(f"Estimated Standard Error             : {results['standard_error']:.4f}")
    print(f"AIPW 95% Confidence Interval         : [{results['ci_95'][0]:.2f}, {results['ci_95'][1]:.2f}]")
    print(f"Confounding Bias Removed             : {results['confounding_bias_removed']:.2f}")
    print("---------------------------------------------------------------------")
    
    # Mutual Information Demo on non-linear relationship: Y = X^2
    raw_x = np.random.uniform(-10, 10, size=5000)
    raw_y = (raw_x ** 2) + np.random.normal(0, 1, size=5000)
    
    # Discretize into bins for information calculation
    x_bins = np.digitize(raw_x, np.linspace(-10, 10, 20))
    y_bins = np.digitize(raw_y, np.linspace(0, 100, 20))
    
    linear_corr = float(np.corrcoef(raw_x, raw_y)[0, 1])
    mi_score = ProductionMutualInformationScanner.calculate_mutual_information(x_bins, y_bins)
    print(f"Non-Linear Feature Y = X^2:")
    print(f" Pearson Linear Correlation r        : {linear_corr:.4f} (Completely misses signal!)")
    print(f" Mutual Information I(X; Y)          : {mi_score:.4f} bits (Detects strong non-linear signal!)")
    print("=====================================================================")
```

---

## 6. Architectural & Algorithmic Integration

#### System Integration
Causal inference estimators and mutual information metrics operate at scale across modern data planes:
1. **Automated Feature Selection Services**: Information-theoretic filter stages ingest raw feature streams, evaluating $I(X; Y)$ across thousands of candidate columns to eliminate redundant or uninformative variables before deep model training.
2. **Offline Marketing Attribution Engine**: When marketing teams deploy multi-million dollar ad campaigns across television, search, and social media without randomized holds, offline AIPW estimators cross-fit propensity and outcome models on Snowflake to attribute true incremental customer conversions.
3. **Marketplace Switchback Platform**: Two-sided dispatch algorithms (Uber/Lyft) execute temporal switchback experiments to eliminate SUTVA network interference, using cluster-level causal adjustments to evaluate algorithmic pricing policies.
