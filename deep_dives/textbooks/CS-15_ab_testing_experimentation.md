# CS-15: A/B Testing & Experimentation — Causal Inference, CUPED & Platform Architecture

> **Formal Title:** Modern Online Controlled Experiments: Causal Topologies, Variance Reduction, and Enterprise Experimentation Platforms  
> **Domain Phase:** Phase 2: Mathematics Engine  
> **Target Audience:** Principal Experimentation Scientists, Causal Inference Researchers, and Growth Platform Architects  
> **Estimated Reading Time:** 50 minutes  
> **Companion Notebook:** `curriculum/deep_dives/notebooks/CS-15_ab_testing_experimentation.ipynb`

---

## Executive Summary & High-Level Architecture

### The ELI5 Mental Model
Imagine you own an enormous ice cream parlor. You want to know if playing upbeat jazz music makes customers buy more ice cream. 

If you simply play jazz on sunny Saturdays and play classical music on rainy Tuesdays, and then compare ice cream sales, your data is totally corrupted: people buy ice cream because the sun is shining, not because of the saxophone solos! This is the confounding trap. **A/B Testing (Randomized Controlled Trial)** is the magic coin flipper: every customer who walks through the door is randomly handed either blue headphones (Jazz - Treatment) or red headphones (Silence - Control). Because the coin flip is completely random, the warm weather, the time of day, and the age of the customers are distributed with mathematical equality across both groups. The only difference left in the universe is the music. If the jazz group buys more ice cream, you have proven **causation**, not just correlation.

### The 30,000-Foot System Perspective
In production software engineering and tech giant operations (Meta, Google, Netflix, Uber), online controlled experimentation is the scientific decision backbone governing every algorithm update, UI redesign, and infrastructure migration. At any given second, a production user is enrolled in hundreds of concurrent, overlapping experiments across distinct orthogonal layers.

Operating an enterprise-scale experimentation engine requires rigorous mathematical and systems mastery:
1. **The Potential Outcomes Framework (Rubin Causal Model)**: Formulates the Average Treatment Effect (ATE) as the counterfactual difference between two parallel realities for the same user, proving that unbiased randomization eliminates selection bias.
2. **Advanced Variance Reduction (CUPED)**: Uses historical pre-experiment telemetry to subtract explainable variance, shrinking sample size requirements by $30\% - 50\%$ without altering the point estimate of the treatment effect.
3. **Data Integrity Guards (Sample Ratio Mismatch - SRM)**: Automated statistical sentinels running continuous Chi-square goodness-of-fit monitors to instantly catch traffic routing distortions, bot filter imbalances, and client-side redirect latency drops.

```mermaid
flowchart TD
    subgraph EnrollmentPipeline ["User Traffic & Experiment Assignment"]
        UserRequest["Incoming User Request: user_id = 839210"]
        HashFunction["Deterministic Hashing: MurmurHash3(user_id + salt) % 100"]
        TrafficRouting{"Hash Slot in [0, 49]?"}
        UserRequest --> HashFunction --> TrafficRouting
        TrafficRouting -- Yes --> ControlGroup["Control Cohort (A): Baseline Experience"]
        TrafficRouting -- No --> TreatmentGroup["Treatment Cohort (B): New Variant"]
    end

    subgraph PlatformHealth ["Platform Health & Sanity Diagnostics"]
        SRMCheck["Continuous SRM Monitor: Chi-Square Test on Allocation Split"]
        AACheck["A/A Calibration: Verify Uniform p-value Distribution"]
        ControlGroup --> SRMCheck
        TreatmentGroup --> SRMCheck
        ControlGroup --> AACheck
        TreatmentGroup --> AACheck
    end

    subgraph AnalysisEngine ["Causal Inference & Optimization Engine"]
        RawMetrics["Collect Post-Experiment Metrics: Y_i"]
        PreData["Extract Pre-Experiment Historical Baseline: X_i"]
        CUPED["CUPED Variance Reduction: Y_tilde = Y - theta*(X - E[X])"]
        WelchTest["Welch's Heteroscedastic t-Test on Y_tilde"]
        RawMetrics --> CUPED
        PreData --> CUPED
        CUPED --> WelchTest
    end

    subgraph BusinessDecision ["Executive Decision & Launch Gating"]
        Gate{"Statistically Significant (p < 0.05)<br>AND Guardrail Metrics Healthy<br>AND Delta >= MDE?"}
        WelchTest --> Gate
        SRMCheck -- Valid Split --> Gate
        Gate -- Yes --> Deploy["Ship Variant B to 100%"]
        Gate -- No --> Rollback["Rollback / Iterate"]
    end
```

---

## Motivation & First-Principles Intuition

### The Fundamental Crisis of Observational Analytics
Before randomized experimentation became universal, tech companies relied on observational retrospective data to evaluate feature changes. This led to disastrous false conclusions driven by classical statistical confounding:
1. **Selection Bias & Self-Selection**: Users who adopt a new feature voluntarily (e.g., dark mode or power-user search filters) are already your most engaged users. Comparing their activity to non-users shows a massive lift, but the lift was caused by their intrinsic motivation, not the feature!
2. **Macro Confounds & Seasonality**: Launching a recommendation model right before Black Friday shows huge revenue spikes. In observational data, holiday seasonality masquerades as algorithmic genius.
3. **The Sample Ratio Mismatch (SRM) Blind Spot**: If a new heavy feature crashes older Android phones, those phones drop out of the Treatment group. The remaining Treatment users appear faster and richer, creating the illusion of a successful release while hiding catastrophic user churn.

### The Modern Experimentation Breakthrough: Before vs. After
Controlled experimentation replaced observational guesswork with mathematically sound counterfactual inference.

| Dimension / Metric | Observational Retrospective Analysis | Classical Fixed-Horizon A/B Testing | Modern Enterprise Platform (CUPED + SRM Guards) |
| :--- | :--- | :--- | :--- |
| **Causal Validity** | Highly vulnerable to unobserved confounders ($Z \to T, Z \to Y$). | Eliminates confounding via true random assignment. | Eliminates confounding + continuously validates randomizer health. |
| **Sample Efficiency** | N/A (unreliable effect estimates). | Requires massive sample sizes; tests run 4-6 weeks to reach statistical power. | **CUPED Variance Reduction**: shrinks required sample size by $30\% - 50\%$, cutting runtimes in half. |
| **Traffic Split Integrity**| None; observational selection dominates. | Assumed correct; manual spreadsheet audits after completion. | Real-time automated Chi-square SRM monitors halting corrupted tests within hours. |
| **Interference & Spillovers**| Unmeasured. | Severe failure under network/marketplace spillovers (SUTVA violation). | **Switchback Testing & Cluster Randomization** isolating supply-demand interaction. |
| **Decision Velocity** | Fast but dangerously incorrect. | Slow; locked to multi-week calendar cadences. | Rapid sequential decision gates, multi-armed bandits, and continuous causal telemetry. |

---

## First-Principles Mathematical Formulation

### 1. The Potential Outcomes Framework (Rubin Causal Model)
Let $i \in \{1, \dots, N\}$ index units (users). For each unit $i$, define two **potential outcomes**:
- $Y_i(0)$: The outcome of unit $i$ if assigned to Control ($W_i = 0$).
- $Y_i(1)$: The outcome of unit $i$ if assigned to Treatment ($W_i = 1$).

The **Individual Treatment Effect (ITE)** is:
$$ \tau_i = Y_i(1) - Y_i(0) $$
*The Fundamental Problem of Causal Inference*: For any individual user, we can observe only *one* realized outcome $Y_i$:
$$ Y_i = W_i Y_i(1) + (1 - W_i) Y_i(0) $$
We can never observe both parallel universes for the same person at the same moment.

However, randomized experiments allow us to identify the population **Average Treatment Effect (ATE)**:
$$ \tau = \mathbb{E}[Y(1) - Y(0)] = \mathbb{E}[Y(1)] - \mathbb{E}[Y(0)] $$

Under true random assignment, treatment assignment $W_i$ is statistically independent of potential outcomes:
$$ W_i \perp (Y_i(0), Y_i(1)) $$
This guarantees that:
$$ \mathbb{E}[Y \mid W = 1] = \mathbb{E}[Y(1) \mid W = 1] = \mathbb{E}[Y(1)] $$
$$ \mathbb{E}[Y \mid W = 0] = \mathbb{E}[Y(0) \mid W = 0] = \mathbb{E}[Y(0)] $$
Therefore, the empirical difference in cohort sample means is an **unbiased estimator** of the true causal effect:
$$ \hat{\tau} = \bar{Y}_{\text{Treatment}} - \bar{Y}_{\text{Control}} \implies \mathbb{E}[\hat{\tau}] = \tau $$

### 2. Sample Size and Minimum Detectable Effect (MDE) Sizing
To size an experiment with equal cohort allocation ($N/2$ in Control, $N/2$ in Treatment), false positive rate $\alpha$ (Type I error), and statistical power $1 - \beta$, the required sample size per cohort $n = N/2$ is:
$$ n = \frac{2(z_{1 - \alpha/2} + z_{1 - \beta})^2 \sigma^2}{\delta^2} $$
where:
- $\sigma^2$ is the metric population variance.
- $\delta = \mu_1 - \mu_0$ is the **Minimum Detectable Effect (MDE)**.
- $z_{1 - \alpha/2} \approx 1.96$ for $\alpha = 0.05$.
- $z_{1 - \beta} \approx 0.84$ for power $1 - \beta = 0.80$.

**The Inverse-Square Scaling Law**: Notice that sample size scales as $n \propto \frac{1}{\delta^2}$. Detecting an effect that is half as large requires $4\times$ the traffic!

### 3. Advanced Variance Reduction: CUPED (Deng et al., Microsoft 2013)
Let $Y$ be the primary evaluation metric measured during the experiment window, and let $X$ be a baseline covariate measured for the same user *strictly before* the experiment began (e.g., historical user spend over the prior 30 days).

Define the adjusted CUPED metric:
$$ \tilde{Y}_i = Y_i - \theta (X_i - \mathbb{E}[X]) $$
Taking expectations:
$$ \mathbb{E}[\tilde{Y}_i] = \mathbb{E}[Y_i] - \theta (\mathbb{E}[X_i] - \mathbb{E}[X]) = \mathbb{E}[Y_i] $$
Because pre-experiment covariate $X$ is measured before treatment assignment, $\mathbb{E}[X_{\text{Treatment}}] = \mathbb{E}[X_{\text{Control}}] = \mathbb{E}[X]$, guaranteeing that **CUPED preserves the exact unbiasedness of the treatment effect**:
$$ \mathbb{E}[\bar{\tilde{Y}}_T - \bar{\tilde{Y}}_C] = \mathbb{E}[\bar{Y}_T - \bar{Y}_C] = \tau $$

#### Derivation of the Optimal Scaling Factor $\theta^*$
Compute the variance of the adjusted metric:
$$ \text{Var}(\tilde{Y}) = \text{Var}(Y - \theta X) = \text{Var}(Y) + \theta^2 \text{Var}(X) - 2\theta \text{Cov}(Y, X) $$
To minimize $\text{Var}(\tilde{Y})$, differentiate with respect to $\theta$ and set to zero:
$$ \frac{d}{d\theta}\text{Var}(\tilde{Y}) = 2\theta \text{Var}(X) - 2\text{Cov}(Y, X) = 0 \implies \theta^* = \frac{\text{Cov}(Y, X)}{\text{Var}(X)} $$
Substituting $\theta^*$ back into the variance equation:
$$ \text{Var}(\tilde{Y}) = \text{Var}(Y) - \frac{\text{Cov}(Y, X)^2}{\text{Var}(X)} = \text{Var}(Y) \left( 1 - \frac{\text{Cov}(Y, X)^2}{\text{Var}(Y)\text{Var}(X)} \right) = \text{Var}(Y) (1 - \rho^2) $$
where $\rho = \text{Corr}(Y, X)$ is the Pearson correlation between pre- and post-experiment metrics.

**Impact**: If historical user spend correlates with experiment spend at $\rho = 0.70$:
$$ \text{Var}(\tilde{Y}) = \text{Var}(Y)(1 - 0.70^2) = \text{Var}(Y)(1 - 0.49) = 0.51 \times \text{Var}(Y) $$
Variance is reduced by $49\%$, which is mathematically equivalent to **doubling your available sample size** without routing an extra single user!

### 4. Sample Ratio Mismatch (SRM) and Chi-Square Goodness-of-Fit
If an experiment plans a $50:50$ allocation split ($p = 0.5$), but observed counts are $N_C$ and $N_T$, the **Sample Ratio Mismatch** test computes Pearson's Chi-square statistic:
$$ \chi^2 = \frac{(N_C - E_C)^2}{E_C} + \frac{(N_T - E_T)^2}{E_T} $$
where $E_C = E_T = \frac{N_C + N_T}{2}$.
Under the null hypothesis of valid randomization, $\chi^2 \sim \chi_1^2$ (1 degree of freedom).
If the p-value $P(\chi_1^2 \ge \chi_{\text{obs}}^2) < 0.001$, the experiment has a critical Sample Ratio Mismatch and all downstream conclusions are invalid.

### 5. Mathematical Notation Glossary

| Symbol | Mathematical Definition | Role in Online Experimentation |
| :--- | :--- | :--- |
| $Y_i(0), Y_i(1)$ | Potential outcomes under Rubin model | Unobservable counterfactual realities for unit $i$. |
| $\tau = \mathbb{E}[Y(1) - Y(0)]$ | Average Treatment Effect (ATE) | Primary causal estimand measuring true intervention impact. |
| $\delta \in \mathbb{R}^+$ | Minimum Detectable Effect (MDE) | Smallest lift the test is statistically powered to detect. |
| $\sigma^2 \in \mathbb{R}^+$ | Metric population variance | Inherent noise level governing sample size requirements. |
| $\tilde{Y} = Y - \theta^*(X - \bar{X})$ | CUPED-adjusted metric | Variance-reduced estimator removing pre-experiment fluctuations. |
| $\rho = \text{Corr}(Y, X)$ | Pearson correlation coefficient | Determines CUPED variance shrinkage factor $(1 - \rho^2)$. |
| $\chi^2 = \sum \frac{(O-E)^2}{E}$ | Chi-square goodness-of-fit | Mathematical detector of Sample Ratio Mismatch (SRM). |
| $\text{SUTVA}$ | Stable Unit Treatment Value Assumption | Invariant: unit $i$'s outcome is unaffected by assignments of unit $j$. |

---

## Algorithmic Mechanics & Step-by-Step Computational Workflow

### Complete Enterprise Experimentation Dataflow
The following sequence details the end-to-end data processing lifecycle from raw click logs to variance-reduced causal lift:

```mermaid
flowchart LR
    A["Raw User Logs:<br>Historical Spend X_i,<br>Experiment Spend Y_i"] --> B["Automated SRM Guard:<br>Chi-Square on N_C vs N_T"]
    B -- "p < 0.001 (Fail)" --> C["HALT EXPERIMENT:<br>Alert Engineering of Routing Skew"]
    B -- "p >= 0.001 (Pass)" --> D["Compute Pooled Covariance:<br>theta* = Cov(Y, X) / Var(X)"]
    D --> E["Apply CUPED Transformation:<br>Y_tilde = Y - theta*(X - E[X])"]
    E --> F["Execute Welch's t-Test on Y_tilde"]
    F --> G["Extract Confidence Interval & Power Metric"]

    classDef proc fill:#e0f2fe,stroke:#0284c7,stroke-width:2px;
    classDef alert fill:#fef2f2,stroke:#ef4444,stroke-width:2px;
    class A,B,D,E,F,G proc;
    class C alert;
```

### Pure NumPy Vectorized Implementation of CUPED & SRM Engine
```python
import numpy as np
import scipy.stats as stats

class ExperimentationEngine:
    '''
    Production Experimentation Suite implementing Murmur3-style hash simulation,
    CUPED variance reduction, and Chi-Square SRM verification in pure NumPy.
    '''
    @staticmethod
    def check_srm(n_control: int, n_treatment: int, expected_ratio: float = 0.5) -> dict:
        total = n_control + n_treatment
        e_control = total * expected_ratio
        e_treatment = total * (1.0 - expected_ratio)

        chi2_stat = ((n_control - e_control)**2 / e_control) + ((n_treatment - e_treatment)**2 / e_treatment)
        p_value = 1.0 - stats.chi2.cdf(chi2_stat, df=1)

        return {
            "n_control": n_control,
            "n_treatment": n_treatment,
            "chi2_stat": float(chi2_stat),
            "p_value": float(p_value),
            "srm_detected": bool(p_value < 0.001)
        }

    @staticmethod
    def apply_cuped(y_control: np.ndarray, y_treat: np.ndarray, 
                    x_control: np.ndarray, x_treat: np.ndarray) -> dict:
        # Concatenate pooled baseline to compute unbiased global theta*
        y_all = np.concatenate([y_control, y_treat])
        x_all = np.concatenate([x_control, x_treat])

        cov_xy = np.cov(x_all, y_all)[0, 1]
        var_x = np.var(x_all, ddof=1)
        theta_star = cov_xy / var_x

        mean_x = np.mean(x_all)

        # Apply CUPED transformation
        y_tilde_control = y_control - theta_star * (x_control - mean_x)
        y_tilde_treat = y_treat - theta_star * (x_treat - mean_x)

        # Variance reduction ratio
        raw_var = np.var(y_all, ddof=1)
        cuped_var = np.var(np.concatenate([y_tilde_control, y_tilde_treat]), ddof=1)
        variance_reduction = 1.0 - (cuped_var / raw_var)

        # Welch t-test on CUPED adjusted metric
        welch_res = stats.ttest_ind(y_tilde_treat, y_tilde_control, equal_var=False)

        return {
            "theta_star": float(theta_star),
            "raw_variance": float(raw_var),
            "cuped_variance": float(cuped_var),
            "variance_reduction_pct": float(variance_reduction * 100.0),
            "lift": float(np.mean(y_tilde_treat) - np.mean(y_tilde_control)),
            "p_value": float(welch_res.pvalue)
        }
```

---

## Real-World Architecture & Engineering Implementation

### Deterministic User Hashing & Experiment Layers
In enterprise experimentation infrastructure (e.g., Netflix's *Delphi* or Meta's *Quick Experiment*):
1. **Stateless Deterministic Hashing**:
   Users must be routed consistently without maintaining multi-gigabyte in-memory routing tables. The edge routing gateway hashes the user identifier with an experiment-specific salt:
   $$ \text{bucket} = \text{MurmurHash3}(\text{user\_id} + \text{salt}_{\text{exp}}) \pmod{100} $$
   - Buckets $[0, 49]$ route to Control.
   - Buckets $[50, 99]$ route to Treatment.
   - Deterministic: User 839210 always gets the same experience across repeated app sessions without database queries.
2. **Orthogonal Experimentation Layers**:
   To test search ranking, checkout UI, and pricing simultaneously without mutual interference, traffic is partitioned into orthogonal hashing layers. The user's bucket in Layer 1 is statistically independent of their bucket in Layer 2.

### Switchback Testing for Two-Sided Marketplaces
In ride-hailing (Uber/Lyft) and food delivery (DoorDash), standard user-level randomization violates **SUTVA (Stable Unit Treatment Value Assumption)** due to network interference:
- If Treatment drivers are given an algorithmic bonus, they accept rides faster, cannibalizing ride supply from Control drivers operating on the exact same city street.
- **The Solution (Switchback Testing)**: Randomization occurs over **discrete spatio-temporal clusters** (e.g., Geographic Grid Cell + 30-minute time window). During Time Window $T_1$, all drivers in Manhattan receive Algorithm A; during Window $T_2$, all drivers receive Algorithm B.

---

## Comparative Decision Matrix & Trade-Off Analysis

| Experimentation Design | Randomization Unit | Primary Underlying Strength | Critical Vulnerability / Overhead | Ideal Production Domain |
| :--- | :--- | :--- | :--- | :--- |
| **Standard User A/B** | `user_id` | Gold standard; mathematically clean counterfactual inference. | Vulnerable to network interference; slow sample size accumulation. | Web UI changes, SaaS features, independent user interactions. |
| **CUPED-Augmented A/B**| `user_id` | Cuts variance by $30\% - 50\%$; doubles effective traffic size. | Requires clean pre-experiment telemetry for all participating users. | Core conversion funnels, e-commerce spend, existing user base updates. |
| **Switchback Testing** | Cluster-Time Window | Completely neutralizes market supply-demand spillover. | High autocorrelation between adjacent time windows; requires cluster SEs. | Ride-hailing dispatch, food delivery driver routing, ad auctions. |
| **Multi-Armed Bandits** | `request_id` (dynamic) | Minimizes opportunity cost (regret); routes traffic to winners. | Distorts statistical hypothesis tests; estimates ATE with positive bias. | Short-lived marketing campaigns, headline optimization, flash sales. |
| **Difference-in-Differences (DiD)** | Geopolitical Region | Evaluates macro launches when randomized A/B is impossible. | Relies strictly on the unverifiable **Parallel Trends Assumption**. | City-wide regulatory launches, national television advertising campaigns. |

### When to Use vs. When NOT to Use
- **Use CUPED** on all core conversion and revenue metrics where users have at least 14 days of prior engagement data. It provides free statistical power with zero user-facing trade-offs.
- **Do NOT use standard User-Level A/B testing in shared supply markets**: In peer-to-peer marketplaces (Airbnb, Uber, DoorDash), treating one side directly affects the control side. Always deploy Cluster Randomization or Switchback designs.
- **Use Multi-Armed Bandits for exploitation, NOT for scientific learning**: Bandits maximize cumulative reward during the test, but dynamically shifting allocations makes unbiased estimation of long-term retention or secondary guardrail metrics near-impossible.

---

## Failure Modes, Edge Cases & Antipatterns

### Diagnostic & Remediation Matrix

| Failure Mode | Root Cause | Observable Symptom | Detection Method | Mitigation Strategy |
| :--- | :--- | :--- | :--- | :--- |
| **Sample Ratio Mismatch (SRM)** | Redirect latency, client-side crashes on variant, or bot filters scrubbing one variant. | Observed counts differ significantly from allocation split (e.g., $51,500 : 48,500$). | Chi-square goodness-of-fit test returns $p < 0.001$. | **Immediately invalidate experiment**; debug client performance telemetry, crash logs, and load balancers. |
| **Simpson's Paradox Aggregation Reversal** | Traffic allocation proportions shift unevenly across heterogeneous demographic segments. | Treatment wins on Mobile and Treatment wins on Desktop, but loses overall! | Segment-level subgroup breakdown across key platforms and geographies. | Control for segment stratification via post-stratification or Cochran-Mantel-Haenszel tests. |
| **SUTVA Violation via Marketplace Cannibalization** | Treatment units consume shared resources (inventory, drivers, physical network bandwidth). | Control group performance artificially collapses, creating a spurious positive lift. | Run A/A test with spatial clustering to inspect cross-cluster interference. | Switch to **Switchback Testing** or **Synthetic Controls**. |
| **Novelty and Primacy Effects** | Users react excitedly (or confusedly) to visual UI changes purely because it is unfamiliar. | Massive initial lift during Week 1, followed by slow decay to zero effect by Week 4. | Plot daily treatment effect lift over time across cohorts of new vs. existing users. | Discard first week as burn-in period; evaluate metrics specifically on newly acquired cohorts. |
| **CUPED Overfitting with Endogenous Covariates** | Selecting a covariate $X$ that was partially measured *after* user treatment exposure. | Artificially zeroed p-values; biased, corrupted treatment effect point estimates. | Audit covariate pipeline: guarantee timestamp of $X$ is strictly before user assignment timestamp. | Enforce immutable timestamp validation rules in automated feature stores. |

---

## Senior-Level System Design & Staff Interview Questions

### Scenario 1 (Algorithmic Deep Dive): Proving CUPED Optimality and Asymptotic Variance Reduction
**Question:** Derive the optimal coefficient $\theta^*$ in the CUPED variance reduction formulation $\tilde{Y} = Y - \theta (X - \mathbb{E}[X])$. Prove that the variance reduction factor is identically $1 - \rho^2$, and prove that the estimator remains completely unbiased under randomized assignment.

**Solution:**
1. **Proof of Unbiasedness**:
   Let $W \in \{0, 1\}$ denote treatment assignment. By randomization, $W \perp X$.
   The treatment effect estimator under CUPED is:
   $$ \hat{\tau}_{\text{CUPED}} = \frac{1}{N_T}\sum_{i \in T} \tilde{Y}_i - \frac{1}{N_C}\sum_{j \in C} \tilde{Y}_j $$
   Expanding $\tilde{Y}$:
   $$ \hat{\tau}_{\text{CUPED}} = (\bar{Y}_T - \bar{Y}_C) - \theta (\bar{X}_T - \bar{X}_C) $$
   Taking expectations:
   $$ \mathbb{E}[\hat{\tau}_{\text{CUPED}}] = \mathbb{E}[\bar{Y}_T - \bar{Y}_C] - \theta \mathbb{E}[\bar{X}_T - \bar{X}_C] $$
   Since $X$ is measured prior to experiment assignment, the expected value of $X$ in Treatment is identical to Control: $\mathbb{E}[\bar{X}_T] = \mathbb{E}[\bar{X}_C] = \mathbb{E}[X]$.
   Therefore, $\mathbb{E}[\bar{X}_T - \bar{X}_C] = 0$, proving exact unbiasedness:
   $$ \mathbb{E}[\hat{\tau}_{\text{CUPED}}] = \mathbb{E}[\bar{Y}_T - \bar{Y}_C] = \tau $$
2. **Derivation of Optimal $\theta^*$**:
   The variance of the difference estimator is:
   $$ \text{Var}(\hat{\tau}_{\text{CUPED}}) = \text{Var}(\bar{Y}_T - \bar{Y}_C) + \theta^2 \text{Var}(\bar{X}_T - \bar{X}_C) - 2\theta \text{Cov}(\bar{Y}_T - \bar{Y}_C, \bar{X}_T - \bar{X}_C) $$
   For i.i.d. observations with equal split, this is proportional to:
   $$ g(\theta) = \text{Var}(Y) + \theta^2 \text{Var}(X) - 2\theta \text{Cov}(Y, X) $$
   Differentiating with respect to $\theta$:
   $$ g'(\theta) = 2\theta \text{Var}(X) - 2\text{Cov}(Y, X) = 0 \implies \theta^* = \frac{\text{Cov}(Y, X)}{\text{Var}(X)} $$
3. **Variance Reduction Factor**:
   Substitute $\theta^*$ back into $g(\theta)$:
   $$ g(\theta^*) = \text{Var}(Y) + \left(\frac{\text{Cov}(Y, X)}{\text{Var}(X)}\right)^2 \text{Var}(X) - 2\left(\frac{\text{Cov}(Y, X)}{\text{Var}(X)}\right)\text{Cov}(Y, X) $$
   $$ g(\theta^*) = \text{Var}(Y) - \frac{\text{Cov}(Y, X)^2}{\text{Var}(X)} = \text{Var}(Y) \left[ 1 - \frac{\text{Cov}(Y, X)^2}{\text{Var}(Y)\text{Var}(X)} \right] = \text{Var}(Y)(1 - \rho^2) $$
   **Conclusion**: Variance decreases monotonically with $\rho^2$. The higher the correlation between pre- and post-experiment data, the greater the statistical acceleration.

### Scenario 2 (Large-Scale System Design): Designing an Experimentation Platform for 500 Million Daily Active Users
**Question:** Design an enterprise experimentation platform supporting 2,000 concurrent experiments across 500 million daily users. Address stateless edge routing, automated SRM detection, and real-time metric aggregation under sub-5ms latency requirements.

**Solution:**
1. **Stateless Edge Evaluation Service (Envoy / WebAssembly)**:
   - Client requests carry `user_id`.
   - Routing rules (experiment manifests) are distributed to edge proxies via a control plane every 60 seconds.
   - Assignment executes locally via deterministic hashing:
     $$ \text{slot} = \text{MurmurHash3}(\text{user\_id} + \text{layer\_id} + \text{salt}) \pmod{10{,}000} $$
   - Evaluates in $<0.1\text{ ms}$ with zero network hops or database queries.
2. **Real-Time Automated SRM Sentinel Pipeline**:
   - Edge proxies emit assignment events to Kafka topic `experiment_assignments`.
   - Flink streaming job aggregates hourly bucket counts per experiment $(N_C, N_T)$.
   - Flink executes a Chi-square goodness-of-fit test every 15 minutes.
   - If $p < 0.0001$, Flink pushes an emergency circuit-breaker signal to the configuration control plane, automatically flipping the experiment to 100% Control to prevent user harm.
3. **CUPED Aggregation Engine in Snowflake / BigQuery**:
   - Daily batch job joins post-experiment metric tables with pre-experiment user feature tables.
   - Computes pooled covariance $\theta^*$ across all active users in one SQL aggregation pass.
   - Emits variance-reduced Welch t-statistics and Benjamini-Hochberg corrected p-values to an executive reporting dashboard.

### Staff Candidate Evaluation Rubric
- **Junior Answer**: Explains A/B testing as 50/50 split; knows p-values should be small; unaware of SRM, CUPED, or SUTVA violations.
- **Senior Answer**: Formulates Rubin Potential Outcomes; derives required sample size formula; implements Chi-square test for SRM; explains how CUPED uses pre-experiment data to reduce variance.
- **Staff Answer**: Formulates full mathematical proof of CUPED unbiasedness and $1 - \rho^2$ variance reduction; explains switchback designs to overcome SUTVA in marketplace supply networks; designs fault-tolerant enterprise architecture featuring stateless Murmur3 edge routing and streaming Flink SRM circuit breakers.

---

## Laboratory Walkthrough & Notebook Companion Guide

The companion notebook (`curriculum/deep_dives/notebooks/CS-15_ab_testing_experimentation.ipynb`) provides a 100% self-contained, fully executable computational suite.

### Key Experiments in the Notebook:
1. **Synthetic Experiment Generator with Pre-Experiment Covariates**: Generates Control and Treatment cohorts with correlated pre-experiment historical features ($X$) and post-experiment outcomes ($Y$) with true injected causal lift.
2. **First-Principles CUPED Variance Reduction Engine**: Implements the `ExperimentationEngine` class, calculating optimal $\theta^*$, transforming raw metrics into $\tilde{Y}$, and demonstrating variance reduction of $40\% - 60\%$.
3. **Sample Ratio Mismatch (SRM) Diagnostic Suite**: Simulates balanced vs. corrupted traffic splits (e.g., $5,000 : 5,000$ vs. $5,250 : 4,750$), computing the Chi-square statistic and proving how SRM detects subtle routing bugs.
4. **Statistical Power Curves vs. Sample Size**: Plots statistical power curves ($1 - \beta$) across sample sizes $N$, visually showing the massive leftward shift achieved by CUPED variance reduction.
5. **Senior Stress Test: Simpson's Paradox Reversal**: Simulates an experiment across Mobile and Desktop cohorts where Treatment wins decisively in each individual segment, but aggregates to a negative lift due to unequal segment allocation proportions.
