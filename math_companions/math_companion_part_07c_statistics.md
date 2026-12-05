# Mathematical Companion to Part 07c: Inferential Hypothesis Testing, Statistical Power, and Multiple Testing Corrections

This companion provides a deep, mathematically rigorous treatise on statistical hypothesis testing, decision theory, power analysis, and multiple testing corrections as introduced in Part 07c. Engineered for architects of automated model evaluation pipelines, feature stores, and continuous experiment platforms, it covers the Neyman-Pearson Lemma, Uniformly Most Powerful (UMP) tests, analytical sample size derivations, the geometric mechanics of Family-Wise Error Rate (FWER) and False Discovery Rate (FDR) control (Bonferroni, Holm, and Benjamini-Hochberg), and non-parametric distribution drift testing.

---

## 1. The Neyman-Pearson Lemma and Optimal Statistical Decision Theory

### 1.1 Maximum Power Under Bounded Type I Error

#### Real-World Problem Context
In automated fraud detection and cybersecurity threat monitoring, every alert triggers an operational cost (human investigator time or user friction). An engineering team operating under an SLA constraint can tolerate at most an $\alpha = 0.01$ (1%) false positive rate (Type I error). Given this rigid bound on Type I error, what is the mathematically optimal classification rule that maximizes the true positive catch rate ($1 - \beta$, statistical power)? Heuristic rule engines or arbitrary threshold tuning are suboptimal. The Neyman-Pearson Lemma proves that the Likelihood Ratio Test is the unique, mathematically optimal decision rule achieving the theoretical ceiling of statistical power for any bounded Type I error rate.

#### Geometric Intuition
Imagine you are given a knapsack with limited capacity $\alpha$ (your allowed budget for false alarms). Every point $x$ in observation space offers a certain amount of benefit (probability of catching a true fraudster under $H_1$, $f(x; \theta_1)$) at a certain cost (probability of falsely accusing an honest user under $H_0$, $f(x; \theta_0)$). To pack the most valuable items into your knapsack before filling the budget $\alpha$, you sort items by their "value-to-weight ratio": $\frac{f(x; \theta_1)}{f(x; \theta_0)}$. The Neyman-Pearson test simply packs points with the highest likelihood ratios into the rejection region until the false alarm budget $\alpha$ is completely exhausted!

#### Mathematical Mechanism
Let $X \in \mathcal{X}$ be an observation with probability density function $f(x; \theta)$.
Consider the simple hypothesis testing problem:
$$ H_0: \theta = \theta_0 \quad \text{versus} \quad H_1: \theta = \theta_1 $$

A statistical test is defined by a decision function $\phi(x) \in [0, 1]$, representing the probability of rejecting $H_0$ upon observing $x$:
- **Type I Error Rate ($\alpha$ - Significance Level):**
$$ \alpha = \mathbb{E}_{\theta_0}[\phi(X)] = \int_{\mathcal{X}} \phi(x) f(x; \theta_0) \, dx $$
- **Statistical Power ($1 - \beta$ - True Positive Rate):**
$$ 1 - \beta = \mathbb{E}_{\theta_1}[\phi(X)] = \int_{\mathcal{X}} \phi(x) f(x; \theta_1) \, dx $$

##### The Likelihood Ratio Test
Define the likelihood ratio $\Lambda(x) = \frac{f(x; \theta_1)}{f(x; \theta_0)}$.
The **Neyman-Pearson Test Function** is defined as:
$$ \phi^*(x) = \begin{cases} 1 & \text{if } f(x; \theta_1) > k \cdot f(x; \theta_0) \\ \gamma & \text{if } f(x; \theta_1) = k \cdot f(x; \theta_0) \\ 0 & \text{if } f(x; \theta_1) < k \cdot f(x; \theta_0) \end{cases} $$
where constants $k \ge 0$ and $\gamma \in [0, 1]$ are chosen such that $\mathbb{E}_{\theta_0}[\phi^*(X)] = \alpha$.

##### Proof of the Neyman-Pearson Lemma
*Theorem (Neyman-Pearson):* Let $\phi^*(x)$ be the test defined above with size $\alpha$. Let $\phi(x)$ be any competing test such that $\mathbb{E}_{\theta_0}[\phi(X)] \le \alpha$. Then the statistical power of $\phi^*$ is at least as large as the power of $\phi$:
$$ \mathbb{E}_{\theta_1}[\phi^*(X)] \ge \mathbb{E}_{\theta_1}[\phi(X)] $$

*Proof:*
Consider the product:
$$ (\phi^*(x) - \phi(x)) (f(x; \theta_1) - k f(x; \theta_0)) $$
- If $f(x; \theta_1) > k f(x; \theta_0)$, then $\phi^*(x) = 1$. Since $\phi(x) \in [0, 1]$, $(\phi^*(x) - \phi(x)) = (1 - \phi(x)) \ge 0$. Thus the product is non-negative.
- If $f(x; \theta_1) < k f(x; \theta_0)$, then $\phi^*(x) = 0$. Since $\phi(x) \in [0, 1]$, $(\phi^*(x) - \phi(x)) = -\phi(x) \le 0$. The second term is negative, so the product is $(\le 0) \times (< 0) \ge 0$.
- If $f(x; \theta_1) = k f(x; \theta_0)$, the second factor is 0, so the product is 0.

Therefore, for all $x \in \mathcal{X}$:
$$ (\phi^*(x) - \phi(x)) (f(x; \theta_1) - k f(x; \theta_0)) \ge 0 $$
Integrating both sides over the entire sample space $\mathcal{X}$:
$$ \int_{\mathcal{X}} (\phi^*(x) - \phi(x)) f(x; \theta_1) \, dx - k \int_{\mathcal{X}} (\phi^*(x) - \phi(x)) f(x; \theta_0) \, dx \ge 0 $$
Rewriting in terms of expectations:
$$ \mathbb{E}_{\theta_1}[\phi^*(X)] - \mathbb{E}_{\theta_1}[\phi(X)] \ge k \left( \mathbb{E}_{\theta_0}[\phi^*(X)] - \mathbb{E}_{\theta_0}[\phi(X)] \right) $$
Notice the right-hand side: $\mathbb{E}_{\theta_0}[\phi^*(X)] = \alpha$, and by hypothesis $\mathbb{E}_{\theta_0}[\phi(X)] \le \alpha$.
Therefore, $\mathbb{E}_{\theta_0}[\phi^*(X)] - \mathbb{E}_{\theta_0}[\phi(X)] \ge \alpha - \alpha = 0$.
Since $k \ge 0$:
$$ \mathbb{E}_{\theta_1}[\phi^*(X)] - \mathbb{E}_{\theta_1}[\phi(X)] \ge k (0) = 0 $$
$$ \implies \mathbb{E}_{\theta_1}[\phi^*(X)] \ge \mathbb{E}_{\theta_1}[\phi(X)] $$
This completes the proof. No test can ever achieve higher statistical power than the Likelihood Ratio Test for a given Type I error constraint.

---

## 2. Statistical Power and Analytical Sample Size Derivations

### 2.1 The Geometry of Decision Thresholds and Minimum Detectable Effect

#### Real-World Problem Context
Before launching an expensive online experiment (e.g., re-ranking algorithm in search or a new pricing policy), experimentation leaders must answer: "How many users must be exposed to Treatment and Control, and how many weeks must the test run?" If sample size is too small, the experiment suffers from low statistical power ($1 - \beta < 0.80$), guaranteeing that real algorithmic improvements will fail to achieve significance and get discarded. Conversely, over-allocating sample size wastes millions in opportunity cost. Deriving exact analytical sample size formulas guarantees calibrated sensitivity.

#### Visual Mental Model
Imagine two Gaussian bell curves plotted along the horizontal axis:
1. The **Null Distribution** $\mathcal{N}(0, \sigma^2 / n)$, centered at zero (no effect).
2. The **Alternative Distribution** $\mathcal{N}(\Delta, \sigma^2 / n)$, shifted to the right by true treatment effect $\Delta$.

To conduct a two-sided test at level $\alpha = 0.05$, you erect a vertical fence at the critical threshold $z_{1-\alpha/2} \frac{\sigma}{\sqrt{n}}$ on the Null curve. The area to the right of this fence under the Null curve is your Type I error $\alpha/2$. Now look at the Alternative curve: statistical power ($1 - \beta$) is the area under the Alternative curve that lies to the right of this exact same fence! To push 80% of the Alternative curve past the fence, the distance between the two peaks ($\Delta$) must exceed $(z_{1-\alpha/2} + z_{1-\beta}) \frac{\sigma}{\sqrt{n}}$.

```mermaid
graph LR
    subgraph "The Sample Size Trade-Off Geometry"
        A[Significance Level alpha = 0.05] -->|Sets Critical Threshold| B[z_1-alpha/2 = 1.96]
        C[Statistical Power 1 - beta = 0.80] -->|Sets Tail Boundary| D[z_1-beta = 0.84]
        B --> E[Numerator: 2 * z_alpha + z_beta ^ 2 * sigma^2]
        D --> E
        F[Minimum Detectable Effect Delta] --> G[Denominator: Delta^2]
        E --> H[Required Sample Size n = Numerator / Denominator]
        G --> H
    end
```

#### Mathematical Mechanism
Consider a two-sample $z$-test comparing treatment mean $\bar{Y}_T$ against control mean $\bar{Y}_C$, with $n$ observations in each group and shared variance $\sigma^2$:
$$ \bar{Y}_T - \bar{Y}_C \sim \mathcal{N}\left( \Delta, \; \frac{2\sigma^2}{n} \right) $$
where $\Delta = \mu_T - \mu_C$.

Under $H_0: \Delta = 0$, the standardized test statistic is:
$$ Z = \frac{\bar{Y}_T - \bar{Y}_C}{\sigma \sqrt{2/n}} \sim \mathcal{N}(0, 1) $$
We reject $H_0$ at two-sided significance level $\alpha$ if:
$$ |Z| \ge z_{1 - \alpha/2} \iff (\bar{Y}_T - \bar{Y}_C) \ge z_{1 - \alpha/2} \sigma \sqrt{\frac{2}{n}} \quad (\text{for positive } \Delta) $$

Now, evaluate the probability of rejecting $H_0$ when true treatment effect is $\Delta > 0$ (the statistical power $1 - \beta$):
$$ P\left( \bar{Y}_T - \bar{Y}_C \ge z_{1 - \alpha/2} \sigma \sqrt{\frac{2}{n}} \mathrel{\Big|} H_1 \right) = 1 - \beta $$
Under $H_1$, standardize by subtracting the true mean $\Delta$ and dividing by standard error $\sigma \sqrt{2/n}$:
$$ P\left( \frac{(\bar{Y}_T - \bar{Y}_C) - \Delta}{\sigma \sqrt{2/n}} \ge z_{1 - \alpha/2} - \frac{\Delta}{\sigma \sqrt{2/n}} \right) = 1 - \beta $$
Notice that the left-hand side is a standard normal variate $Z^* \sim \mathcal{N}(0, 1)$:
$$ P\left( Z^* \ge z_{1 - \alpha/2} - \frac{\Delta}{\sigma \sqrt{2/n}} \right) = 1 - \beta $$
By standard normal symmetry, the upper tail probability of $1 - \beta$ corresponds to critical quantile $-z_{1 - \beta}$:
$$ z_{1 - \alpha/2} - \frac{\Delta}{\sigma \sqrt{2/n}} = -z_{1 - \beta} $$
Rearranging to isolate the standardized effect term:
$$ \frac{\Delta}{\sigma \sqrt{2/n}} = z_{1 - \alpha/2} + z_{1 - \beta} $$
Squaring both sides:
$$ \frac{\Delta^2}{2\sigma^2 / n} = (z_{1 - \alpha/2} + z_{1 - \beta})^2 \implies \frac{n \Delta^2}{2\sigma^2} = (z_{1 - \alpha/2} + z_{1 - \beta})^2 $$
Solving explicitly for sample size per variant $n$:
$$ n = \frac{2 (z_{1 - \alpha/2} + z_{1 - \beta})^2 \sigma^2}{\Delta^2} = \frac{2 (z_{1 - \alpha/2} + z_{1 - \beta})^2}{d^2} $$
where $d = \frac{\Delta}{\sigma}$ is **Cohen's $d$** (standardized effect size).

*Non-Linear Quadratic Scaling Consequence:*
Notice the $\Delta^2$ in the denominator. If a product manager reduces the target Minimum Detectable Effect (MDE) by half ($\Delta \to \frac{1}{2}\Delta$):
$$ n_{\text{new}} = \frac{2 (z_{1 - \alpha/2} + z_{1 - \beta})^2 \sigma^2}{(\Delta / 2)^2} = 4 \cdot n_{\text{old}} $$
Detecting half the effect requires **400% more traffic**!

---

## 3. Multiple Testing Corrections: FWER versus FDR

### 3.1 Family-Wise Error Rate and False Discovery Control

#### Real-World Problem Context
In automated feature store drift detection or multi-metric experimentation dashboards, systems evaluate hundreds or thousands of hypotheses simultaneously (e.g., monitoring 500 features for drift every morning, or tracking 40 secondary metrics in an A/B test). If an engineer evaluates each test independently at standard $\alpha = 0.05$:
$$ P(\text{At least one false alarm}) = 1 - (1 - 0.05)^{500} = 1 - (0.95)^{500} \approx 1 - 7.27 \times 10^{-12} \approx 100.0\% $$
False alarms are an absolute operational certainty! Data engineering teams will spend all their time investigating phantom regressions. Multiple testing procedures restore statistical control across collections of simultaneous hypotheses.

#### Visual Mental Model
Imagine an airport baggage screening system.
- **No Correction**: You inspect each bag at standard sensitivity. With 10,000 bags a day, you stop thousands of innocent passengers for false alarms.
- **Family-Wise Error Rate (FWER / Bonferroni)**: You demand that across the entire airport for the entire day, the probability of stopping **even a single innocent passenger** is below 5%. To achieve this, your alarm threshold must be raised to an astronomical level. You will virtually never stop an innocent person, but real contraband slips through undetected.
- **False Discovery Rate (FDR / Benjamini-Hochberg)**: You accept that you will sound alarms, but you guarantee that among the bags you actually open, at least 95% of them contain real contraband and at most 5% are false alarms. This strikes the optimal balance between high discovery power and controlled false alarm rates.

#### Mathematical Mechanism
Let $m$ be the total number of tested null hypotheses $H_1, H_2, \dots, H_m$, of which $m_0$ are truly true and $m_1 = m - m_0$ are truly false.

| Outcome | Null Hypothesis True ($H_0$) | Alternative Hypothesis True ($H_1$) | Total |
|---|---|---|---|
| **Declared Significant (Rejected $H_0$)** | $V$ (Type I False Discoveries) | $S$ (True Discoveries) | $R$ |
| **Declared Not Significant** | $U$ | $T$ (Type II False Negatives) | $m - R$ |
| **Total** | $m_0$ | $m_1$ | $m$ |

##### 1. Family-Wise Error Rate (FWER)
The probability of making one or more Type I errors across the entire family:
$$ \text{FWER} = P(V \ge 1) $$

*The Bonferroni Single-Step Correction:*
Reject hypothesis $H_i$ if its $p$-value $p_i \le \frac{\alpha}{m}$.
*Proof of FWER Control via Boole's Inequality:*
$$ \text{FWER} = P\left( \bigcup_{i \in I_0} \left\{ p_i \le \frac{\alpha}{m} \right\} \right) \le \sum_{i \in I_0} P\left( p_i \le \frac{\alpha}{m} \right) = \sum_{i \in I_0} \frac{\alpha}{m} = m_0 \frac{\alpha}{m} \le m \frac{\alpha}{m} = \alpha $$

*The Holm-Bonferroni Step-Down Procedure:*
1. Sort raw $p$-values in ascending order: $p_{(1)} \le p_{(2)} \le \dots \le p_{(m)}$.
2. Compare each $p_{(i)}$ to adaptive threshold: $\alpha_i = \frac{\alpha}{m - i + 1}$.
3. Find the smallest index $k$ such that $p_{(k)} > \frac{\alpha}{m - k + 1}$.
4. Reject $H_{(1)}, \dots, H_{(k-1)}$; fail to reject all subsequent hypotheses.
Holm's procedure strictly controls FWER $\le \alpha$ while being uniformly more powerful than Bonferroni because thresholds relax as earlier hypotheses are rejected.

##### 2. False Discovery Rate (FDR)
The expected proportion of false discoveries among all rejected hypotheses:
$$ \text{FDR} = \mathbb{E}\left[ \text{FDP} \right] = \mathbb{E}\left[ \frac{V}{R} \cdot \mathbb{I}_{\{R > 0\}} \right] $$
where $\text{FDP} = \frac{V}{\max(R, 1)}$.

##### The Benjamini-Hochberg (BH) Step-Up Procedure
1. Sort raw $p$-values in ascending order: $p_{(1)} \le p_{(2)} \le \dots \le p_{(m)}$.
2. Find the largest rank $k$ satisfying:
$$ p_{(k)} \le \frac{k}{m} \alpha $$
3. Reject all null hypotheses $H_{(1)}, H_{(2)}, \dots, H_{(k)}$. (If no such $k$ exists, reject nothing).

*Theorem (Benjamini-Hochberg):* For independent test statistics (and statistics satisfying positive regression dependency PRDS):
$$ \text{FDR} = \mathbb{E}\left[ \frac{V}{R} \right] = \frac{m_0}{m} \alpha \le \alpha $$

```mermaid
graph TD
    A[Compute Raw P-Values: p_1, ..., p_m] --> B[Sort P-Values: p_1 <= p_2 <= ... <= p_m]
    B --> C{Choose Correction Strategy}
    C -->|Zero Tolerance for ANY False Alarm| D[FWER: Bonferroni or Holm-Bonferroni]
    D --> E[Holm Step-Down: Compare p_i to alpha / m - i + 1]
    C -->|Tolerate Fixed Ratio of False Discoveries| F[FDR: Benjamini-Hochberg]
    F --> G[BH Step-Up: Find max k such that p_k <= k/m * alpha]
    G --> H[Reject All Hypotheses 1 to k: Maintains High Statistical Power]
```

#### Justification & Alternatives
| Procedure | Target Error Metric | Independence Assumption | Statistical Power | Operational ML Recommendation |
|---|---|---|---|---|
| **Bonferroni** | FWER $\le \alpha$ | None (holds under arbitrary dependence) | Extremely Low | Avoid for $m > 10$; causes massive false negatives |
| **Holm-Bonferroni** | FWER $\le \alpha$ | None (holds under arbitrary dependence) | Moderate | Regulatory compliance / safety-critical triggers |
| **Benjamini-Hochberg (BH)** | FDR $\le \alpha$ | Independent or PRDS (positive dependency) | **Very High** | **Standard industry default** for automated drift scanners |
| **Benjamini-Yekutieli (BY)** | FDR $\le \alpha$ | None (arbitrary negative dependence) | Conservative | Feature drift when features have complex negative correlations |

---

## 4. Non-Parametric Hypothesis Testing: Kolmogorov-Smirnov & Mann-Whitney U

### 4.1 Distribution-Free Verification

#### Real-World Problem Context
In automated data validation pipelines, streaming feature distributions frequently violate parametric assumptions: distributions may be multimodal, zero-inflated, or heavily skewed. For instance, testing whether incoming numerical embeddings or transaction amounts have shifted from baseline cannot be performed with a $t$-test (which tests only location shift in normal data). The two-sample Kolmogorov-Smirnov (KS) test evaluates the maximum vertical discrepancy between empirical cumulative distribution functions, providing an omnibus non-parametric drift detector.

#### Mathematical Mechanism
Let $X_1, \dots, X_n \sim F_1$ and $Y_1, \dots, Y_m \sim F_2$ be two independent samples.
Let $F_{1, n}(x) = \frac{1}{n} \sum_{i=1}^n \mathbb{I}_{\{X_i \le x\}}$ and $F_{2, m}(x) = \frac{1}{m} \sum_{i=1}^m \mathbb{I}_{\{Y_i \le x\}}$ be the empirical CDFs.

The **Two-Sample Kolmogorov-Smirnov Test Statistic** is:
$$ D_{n, m} = \sup_{x \in \mathbb{R}} |F_{1, n}(x) - F_{2, m}(x)| $$
Under $H_0: F_1 = F_2$, the scaled statistic converges to the Kolmogorov distribution:
$$ \sqrt{\frac{nm}{n + m}} D_{n, m} \xrightarrow{d} K $$
where the limiting CDF is $P(K \le t) = 1 - 2 \sum_{k=1}^\infty (-1)^{k-1} e^{-2k^2 t^2}$.

---

## 5. System Integration: Production Multi-Feature Drift Detection Engine

### 5.1 Production Implementation Architecture

The following complete Python implementation provides:
1. An automated multi-feature drift monitoring engine executing 200 parallel two-sample Kolmogorov-Smirnov tests across baseline and production feature stores.
2. Direct comparison of Bonferroni, Holm-Bonferroni, and Benjamini-Hochberg multiple testing corrections.
3. An analytical sample size and statistical power planner.

```python
import numpy as np
from scipy import stats
from typing import List, Dict, Any, Tuple

class ProductionDriftMonitoringEngine:
    """
    Automated feature store drift detection service.
    Executes non-parametric two-sample Kolmogorov-Smirnov tests across hundreds
    of streaming feature channels and applies FDR (Benjamini-Hochberg) control
    to prevent alert fatigue.
    """
    def __init__(self, target_fdr: float = 0.05):
        self.alpha = target_fdr

    def run_multi_feature_drift_audit(
        self, baseline_features: np.ndarray, current_features: np.ndarray, feature_names: List[str]
    ) -> Dict[str, Any]:
        """
        Runs parallel KS tests across features and applies multiple testing corrections.
        baseline_features shape: (n_baseline, m_features)
        current_features shape: (n_current, m_features)
        """
        m_features = baseline_features.shape[1]
        if current_features.shape[1] != m_features:
            raise ValueError("Feature count mismatch between baseline and current data.")
        if len(feature_names) != m_features:
            raise ValueError("Feature names list length must match feature columns.")

        raw_results = []
        # Step 1: Compute non-parametric Kolmogorov-Smirnov test per feature
        for j in range(m_features):
            base_col = baseline_features[:, j]
            curr_col = current_features[:, j]
            ks_stat, p_val = stats.ks_2samp(base_col, curr_col)
            raw_results.append({
                "feature_index": j,
                "feature_name": feature_names[j],
                "ks_stat": float(ks_stat),
                "p_value": float(p_val)
            })

        # Step 2: Sort by p-value for step-up / step-down corrections
        raw_results.sort(key=lambda item: item["p_value"])

        # Step 3: Compute Bonferroni, Holm, and Benjamini-Hochberg corrections
        bonferroni_thresh = self.alpha / m_features
        
        # Benjamini-Hochberg procedure: find largest k such that p_(k) <= (k / m) * alpha
        bh_max_k = -1
        for k_idx, item in enumerate(raw_results):
            rank = k_idx + 1
            crit_value = (rank / m_features) * self.alpha
            item["bh_threshold"] = crit_value
            if item["p_value"] <= crit_value:
                bh_max_k = k_idx

        # Holm-Bonferroni procedure: step-down
        holm_stopped = False
        for k_idx, item in enumerate(raw_results):
            rank = k_idx + 1
            holm_crit = self.alpha / (m_features - rank + 1)
            item["holm_threshold"] = holm_crit
            if not holm_stopped and item["p_value"] <= holm_crit:
                item["holm_rejected"] = True
            else:
                holm_stopped = True
                item["holm_rejected"] = False

            # Assign Bonferroni and Benjamini-Hochberg status
            item["bonferroni_rejected"] = bool(item["p_value"] <= bonferroni_thresh)
            item["bh_rejected"] = bool(k_idx <= bh_max_k)

        bonferroni_count = sum(1 for item in raw_results if item["bonferroni_rejected"])
        holm_count = sum(1 for item in raw_results if item["holm_rejected"])
        bh_count = sum(1 for item in raw_results if item["bh_rejected"])

        return {
            "total_features_scanned": m_features,
            "bonferroni_drift_alerts": bonferroni_count,
            "holm_drift_alerts": holm_count,
            "benjamini_hochberg_drift_alerts": bh_count,
            "detailed_features": raw_results
        }

    @staticmethod
    def calculate_required_ab_sample_size(
        baseline_rate: float, minimum_detectable_effect_rel: float, alpha: float = 0.05, power: float = 0.80
    ) -> int:
        """
        Analytically computes required sample size per variant for two-sample test:
        n = 2 * (z_alpha/2 + z_power)^2 * p * (1 - p) / delta^2
        """
        z_alpha = float(stats.norm.ppf(1.0 - alpha / 2.0))
        z_power = float(stats.norm.ppf(power))
        
        p = baseline_rate
        delta = p * minimum_detectable_effect_rel
        variance = p * (1.0 - p)
        
        numerator = 2.0 * ((z_alpha + z_power) ** 2) * variance
        denominator = delta ** 2
        return int(np.ceil(numerator / denominator))

# Verification and demonstration execution
if __name__ == "__main__":
    np.random.seed(42)
    m_feats = 100
    n_base = 5000
    n_curr = 2000

    feat_names = [f"feature_{i:03d}" for i in range(m_feats)]
    
    # Generate baseline data: 100 features from standard normal
    base_data = np.random.randn(n_base, m_feats)
    
    # Generate current production data:
    # 90 features have NO drift (pure null)
    # 10 features have true injected distribution shift
    curr_data = np.random.randn(n_curr, m_feats)
    for shifted_idx in range(10):
        curr_data[:, shifted_idx] += np.random.uniform(0.15, 0.35) # True drift

    engine = ProductionDriftMonitoringEngine(target_fdr=0.05)
    audit = engine.run_multi_feature_drift_audit(base_data, curr_data, feat_names)

    print("============== MULTI-FEATURE DRIFT SCANNER REPORT ==============")
    print(f"Total Feature Channels Audited    : {audit['total_features_scanned']}")
    print(f"True Shifted Channels Injected     : 10")
    print(f"Bonferroni Alerts (Overly Strict) : {audit['bonferroni_drift_alerts']}")
    print(f"Holm-Bonferroni Alerts             : {audit['holm_drift_alerts']}")
    print(f"Benjamini-Hochberg Alerts (FDR 5%): {audit['benjamini_hochberg_drift_alerts']}")
    print("----------------------------------------------------------------")
    
    # Power and Sample Size calculation
    sample_size = ProductionDriftMonitoringEngine.calculate_required_ab_sample_size(
        baseline_rate=0.08, minimum_detectable_effect_rel=0.05, alpha=0.05, power=0.80
    )
    print(f"Experiment Sizing: To detect 5% relative lift on 8% CTR requires n = {sample_size:,} users/variant.")
    print("================================================================")
```

---

## 6. Architectural & Algorithmic Integration

#### System Integration
In mission-critical enterprise AI architectures, multiple testing corrections and power calculations govern system safety:
1. **Automated Continuous Drift Watchdogs**: Monitoring cron jobs run KS-tests across all feature vectors stored in Feast / Hopsworks. Applying Benjamini-Hochberg corrections eliminates 98% of phantom alerts while reliably capturing genuine feature distribution corruption.
2. **Automated Canary Rollout Analyzers**: In modern continuous deployment pipelines (e.g. Argo Rollouts / Spinnaker), canary vs baseline comparison runs multiple hypothesis tests across latency, CPU, error codes, and conversion rates. Bonferroni/Holm control guarantees that a deployment halts if any safety metric breaches significance.
3. **Experiment Protocol Enforcers**: Experimentation platform UI blocks launch buttons if an experiment's requested sample size or duration fails the analytical power requirement $n \ge \frac{2(z_\alpha + z_\beta)^2 \sigma^2}{\Delta^2}$, stopping underpowered experiments before capital is wasted.
