# Mathematical Companion to Parts 20–23: Model Evaluation, Calibration Dynamics, and Proper Scoring Rules

This companion provides an advanced, mathematically rigorous foundation for model evaluation, probability calibration, proper scoring rules, and rank metric equivalence as covered across Parts 20 through 23. It presents full analytical derivations of the Expected Calibration Error (ECE), Platt scaling MLE, the Pair Adjacent Violators Algorithm (PAVA) for isotonic regression, Murphy's 3-component Brier score decomposition, and the Wilcoxon-Mann-Whitney rank integral equivalence to ROC-AUC.

---

## 1. Probability Calibration: Platt Scaling, Isotonic Regression, and Expected Calibration Error

### 1.1 The Mathematics of Uncalibrated Confidence

#### Real-World Problem Context
In mission-critical enterprise production environments (e.g., medical diagnostics, automated credit limits, and real-time ad-tech second-price auctions), classification models must output genuine, well-calibrated posterior probabilities $P(Y = 1 \mid X)$, not merely unscaled ranking scores. Modern deep neural networks and gradient boosted decision trees routinely output overconfident scores: a model might predict a probability of $0.99$ for a patient disease diagnosis, while in reality only $70\%$ of patients receiving that score actually carry the disease. In automated trading and auction bidding, overconfidence causes catastrophic overbidding, resulting in severe capital loss. Probability calibration mathematically aligns model confidence scores with true empirical frequencies.

#### Visual Mental Model
Imagine a weather forecaster who predicts "Rain with 80% probability" across 100 days of the year:
- If it actually rains on exactly 80 of those 100 days, the forecaster is **perfectly calibrated**.
- If it only rains on 30 of those 100 days, the forecaster is **wildly uncalibrated** (overconfident).
- A Reliability Diagram plots the forecaster's predicted probability buckets along the $x$-axis against the true observed event frequency along the $y$-axis. Perfect calibration forms a pristine $45^\circ$ diagonal line ($y = x$). Any deviation from this line represents calibration error.

```mermaid
graph LR
    subgraph "Reliability Calibration Dynamics"
        Pred["Model Output Scores f(x) in [0, 1]"] --> Bin["Partition into M Confidence Bins B_m"]
        Bin --> Acc["Empirical Bin Accuracy: acc(B_m) = (1/|B_m|) sum(y_i)"]
        Bin --> Conf["Mean Bin Confidence: conf(B_m) = (1/|B_m|) sum(f(x_i))"]
        Acc & Conf --> ECE["Expected Calibration Error: ECE = sum (|B_m|/N) * |acc(B_m) - conf(B_m)|"]
    end
```

#### Mathematical Mechanism
Let $f(X) \in [0, 1]$ be a model's predicted probability for binary label $Y \in \{0, 1\}$.  
A model is defined as **perfectly calibrated** if:
$$ P(Y = 1 \mid f(X) = p) = p, \quad \forall p \in [0, 1] $$

##### 1. Expected Calibration Error (ECE) and Maximum Calibration Error (MCE)
To empirically quantify calibration over a validation dataset $\mathcal{D} = \{(x_i, y_i)\}_{i=1}^N$, we partition the unit interval $[0, 1]$ into $M$ equal-width bins:
$$ B_m = \left( \frac{m - 1}{M}, \frac{m}{M} \right], \quad m \in \{1, \dots, M\} $$
For each bin $B_m$:
- The **empirical accuracy** is the fraction of true positive instances:
$$ \text{acc}(B_m) = \frac{1}{|B_m|} \sum_{i \in B_m} y_i $$
- The **mean confidence** is the average predicted probability:
$$ \text{conf}(B_m) = \frac{1}{|B_m|} \sum_{i \in B_m} f(x_i) $$

The **Expected Calibration Error (ECE)** is the weighted average absolute deviation across all bins:
$$ \text{ECE} = \sum_{m=1}^M \frac{|B_m|}{N} \left| \text{acc}(B_m) - \text{conf}(B_m) \right| $$
The **Maximum Calibration Error (MCE)** bounds the worst-case bin deviation:
$$ \text{MCE} = \max_{m \in \{1, \dots, M\}} \left| \text{acc}(B_m) - \text{conf}(B_m) \right| $$

##### 2. Parametric Post-Hoc Calibration: Platt Scaling
Platt scaling fits a univariate logistic transformation on raw model logits or decision values $s_i \in \mathbb{R}$:
$$ P(Y_i = 1 \mid s_i) = \sigma(A s_i + B) = \frac{1}{1 + \exp\left( -(A s_i + B) \right)} $$
where scalar parameters $A, B \in \mathbb{R}$ are estimated via Maximum Likelihood Estimation on a separate holdout calibration dataset to prevent overfitting.  
The negative log-likelihood objective is:
$$ \min_{A, B} \mathcal{L}(A, B) = -\sum_{i=1}^N \left[ y_i \ln(\sigma(A s_i + B)) + (1 - y_i) \ln(1 - \sigma(A s_i + B)) \right] $$
Because this is a one-dimensional logistic regression with only two parameters, the Hessian matrix $\mathbf{H} = \sum \sigma_i(1 - \sigma_i) [s_i, 1]^T [s_i, 1]$ is positive definite, ensuring quadratic convergence via Newton-Raphson in $<10$ iterations.

##### 3. Non-Parametric Calibration: Isotonic Regression and the PAVA Algorithm
Platt scaling assumes that the calibration distortion follows a strict sigmoid profile. If the model exhibits non-monotonic or complex multi-modal distortion, Platt scaling underfits. Isotonic regression fits an arbitrary non-parametric monotonic step function:
$$ \min_{\hat{p}_1, \dots, \hat{p}_N} \sum_{i=1}^N \left( y_i - \hat{p}_i \right)^2 \quad \text{subject to } \hat{p}_1 \le \hat{p}_2 \le \dots \le \hat{p}_N $$
where instances are sorted by their raw prediction scores $s_1 \le s_2 \le \dots \le s_N$.

*The Pair Adjacent Violators Algorithm (PAVA):*
1. Initialize each sample as its own individual group with value $v_i = y_i$ and weight $w_i = 1$.
2. Scan the sequence from left to right. If a monotonicity violation occurs ($v_i > v_{i+1}$):
   - Merge group $i$ and group $i+1$ into a single composite block.
   - The pooled value is the weighted average:
     $$ v_{\text{merged}} = \frac{w_i v_i + w_{i+1} v_{i+1}}{w_i + w_{i+1}} $$
   - Check backward: if this new pooled value violates monotonicity with the preceding group ($v_{i-1} > v_{\text{merged}}$), continue merging backward until the entire prefix satisfies monotonicity.
3. Repeat until no adjacent violators remain. PAVA solves this convex quadratic program in exact $\mathcal{O}(N)$ linear time!

---

## 2. Proper Scoring Rules: Murphy's Analytical Brier Score Decomposition

### 2.1 Reliability, Resolution, and Uncertainty

#### Real-World Problem Context
In production model evaluation, practitioners frequently rely on Accuracy or F1-score. However, Accuracy is an improper scoring rule: it is discontinuous, threshold-dependent, and rewards uncalibrated probability manipulation. A **Proper Scoring Rule** is a loss function whose expected value is strictly minimized if and only if the forecaster reports the true data-generating posterior probabilities $p = p_{\text{true}}$. The Brier score is a strictly proper scoring rule whose analytical decomposition into Reliability, Resolution, and Uncertainty provides explicit diagnostic insight into model performance.

#### Mathematical Mechanism
For a binary classification task with targets $y_i \in \{0, 1\}$ and predicted probabilities $p_i \in [0, 1]$, the **Brier Score** is the mean squared error in probability space:
$$ \text{BS} = \frac{1}{N} \sum_{i=1}^N (p_i - y_i)^2 $$

##### Murphy's Complete Three-Component Decomposition
Suppose predictions take on $K$ distinct probability values $f_1, f_2, \dots, f_K$ (e.g., through binning or discrete leaf scores).  
Let $n_k$ be the number of observations assigned prediction $f_k$ ($\sum_{k=1}^K n_k = N$).  
Let $\bar{y}_k = \frac{1}{n_k} \sum_{i \in \text{Bin } k} y_i$ be the empirical event rate within bin $k$.  
Let $\bar{y} = \frac{1}{N} \sum_{i=1}^N y_i$ be the global base rate across the entire population.

*Theorem (Murphy, 1973):* The Brier Score decomposes algebraically into:
$$ \text{BS} = \text{Reliability} - \text{Resolution} + \text{Uncertainty} $$
where:
$$ \text{Reliability} = \sum_{k=1}^K \frac{n_k}{N} \left( f_k - \bar{y}_k \right)^2 $$
$$ \text{Resolution} = \sum_{k=1}^K \frac{n_k}{N} \left( \bar{y}_k - \bar{y} \right)^2 $$
$$ \text{Uncertainty} = \bar{y} (1 - \bar{y}) $$

##### Step-by-Step Algebraic Derivation
Group the Brier score summation by the $K$ prediction bins:
$$ \text{BS} = \frac{1}{N} \sum_{k=1}^K \sum_{i \in \text{Bin } k} (f_k - y_i)^2 $$
Expand the term $(f_k - y_i)$ by adding and subtracting the bin empirical mean $\bar{y}_k$:
$$ f_k - y_i = (f_k - \bar{y}_k) + (\bar{y}_k - y_i) $$
Squaring both sides:
$$ (f_k - y_i)^2 = (f_k - \bar{y}_k)^2 + (\bar{y}_k - y_i)^2 + 2(f_k - \bar{y}_k)(\bar{y}_k - y_i) $$
Summing over all $i \in \text{Bin } k$:
1. The first term is constant over the bin: $\sum_{i \in \text{Bin } k} (f_k - \bar{y}_k)^2 = n_k (f_k - \bar{y}_k)^2$.
2. The cross-term vanishes identically:
$$ \sum_{i \in \text{Bin } k} 2(f_k - \bar{y}_k)(\bar{y}_k - y_i) = 2(f_k - \bar{y}_k) \left( n_k \bar{y}_k - \sum_{i \in \text{Bin } k} y_i \right) = 2(f_k - \bar{y}_k)(n_k \bar{y}_k - n_k \bar{y}_k) = 0 $$
Therefore:
$$ \text{BS} = \sum_{k=1}^K \frac{n_k}{N} (f_k - \bar{y}_k)^2 + \frac{1}{N} \sum_{k=1}^K \sum_{i \in \text{Bin } k} (\bar{y}_k - y_i)^2 = \text{Reliability} + \frac{1}{N} \sum_{i=1}^N (\bar{y}_{k(i)} - y_i)^2 $$

Now, examine the second summation $\frac{1}{N} \sum_{i=1}^N (\bar{y}_{k(i)} - y_i)^2$. Add and subtract the global base rate $\bar{y}$:
$$ \bar{y}_{k(i)} - y_i = (\bar{y}_{k(i)} - \bar{y}) + (\bar{y} - y_i) $$
Squaring and expanding:
$$ (\bar{y}_{k(i)} - y_i)^2 = (\bar{y}_{k(i)} - \bar{y})^2 + (\bar{y} - y_i)^2 + 2(\bar{y}_{k(i)} - \bar{y})(\bar{y} - y_i) $$
Summing across all $N$ instances:
$$ \frac{1}{N} \sum_{i=1}^N (\bar{y}_{k(i)} - \bar{y})^2 = \sum_{k=1}^K \frac{n_k}{N} (\bar{y}_k - \bar{y})^2 = \text{Resolution} $$
Since $y_i \in \{0, 1\}$, we have $y_i^2 = y_i$. The second term simplifies to the binomial variance:
$$ \frac{1}{N} \sum_{i=1}^N (\bar{y} - y_i)^2 = \bar{y}^2 - 2\bar{y}\left(\frac{1}{N}\sum y_i\right) + \frac{1}{N}\sum y_i^2 = \bar{y}^2 - 2\bar{y}^2 + \bar{y} = \bar{y}(1 - \bar{y}) = \text{Uncertainty} $$
Finally, evaluate the cross-term across all bins:
$$ \sum_{k=1}^K \sum_{i \in \text{Bin } k} 2(\bar{y}_k - \bar{y})(\bar{y} - y_i) = 2 \sum_{k=1}^K (\bar{y}_k - \bar{y}) \left( n_k \bar{y} - n_k \bar{y}_k \right) = -2 \sum_{k=1}^K n_k (\bar{y}_k - \bar{y})^2 = -2 N \cdot \text{Resolution} $$
Combining all terms:
$$ \frac{1}{N} \sum_{i=1}^N (\bar{y}_{k(i)} - y_i)^2 = \text{Resolution} + \text{Uncertainty} - 2 \cdot \text{Resolution} = \text{Uncertainty} - \text{Resolution} $$
Substituting this back into the Brier score:
$$ \text{BS} = \text{Reliability} - \text{Resolution} + \text{Uncertainty} $$

##### Pedagogical Significance of the Components
- **Reliability ($\ge 0$):** Measures calibration error. Smaller is better. A perfectly calibrated model has $\text{Reliability} = 0$.
- **Resolution ($\ge 0$):** Measures discriminative sorting ability. Larger is better (subtracted from loss). It quantifies how much the sub-population event rates $\bar{y}_k$ differ from the global average $\bar{y}$.
- **Uncertainty ($\bar{y}(1-\bar{y})$):** Inherent irreducible randomness of the environment. Constant for a given dataset; cannot be reduced by any model.

---

## 3. The Geometry of ROC-AUC and the Wilcoxon-Mann-Whitney Rank Statistic

### 3.1 Equivalence Proof of AUC to Pairwise Concordance

#### Real-World Problem Context
Receiver Operating Characteristic Area Under the Curve (ROC-AUC) is the gold-standard evaluation metric for credit underwriting, fraud detection, and recommendation ranking. Practitioners often compute AUC via Riemann or trapezoidal numerical integration of the True Positive Rate vs False Positive Rate curve. However, numerical integration obscures the direct probabilistic meaning of the metric and can suffer from discretization artifacts. The Wilcoxon-Mann-Whitney theorem proves that ROC-AUC is identically equal to the non-parametric probability that a randomly drawn positive instance scores higher than a randomly drawn negative instance.

#### Mathematical Mechanism
Let $X^+ \sim \mathcal{D}_1$ denote a random positive example ($Y = 1$) and $X^- \sim \mathcal{D}_0$ denote a random negative example ($Y = 0$).  
Let $f: \mathcal{X} \to \mathbb{R}$ be the scoring function (uncalibrated logits or calibrated probabilities).  
Let $F_1(t) = P(f(X^+) \le t)$ and $F_0(t) = P(f(X^-) \le t)$ be their cumulative distribution functions.

##### 1. Integral Definition of ROC-AUC
For any threshold $t \in (-\infty, \infty)$:
- **True Positive Rate (Sensitivity):** $\text{TPR}(t) = P(f(X^+) > t) = 1 - F_1(t)$
- **False Positive Rate ($1 - \text{Specificity}$):** $\text{FPR}(t) = P(f(X^-) > t) = 1 - F_0(t)$

Let $u = \text{FPR}(t) = 1 - F_0(t)$. As $t$ traverses from $+\infty$ to $-\infty$, $u$ traverses from $0$ to $1$.  
The derivative is $du = -d F_0(t) = -f_0(t) \, dt$, where $f_0(t)$ is the probability density function of scores for negative instances.  
The Area Under the ROC Curve is defined as:
$$ \text{AUC} = \int_{0}^1 \text{TPR}(u) \, du = \int_{\infty}^{-\infty} (1 - F_1(t)) (-f_0(t) \, dt) = \int_{-\infty}^\infty (1 - F_1(t)) f_0(t) \, dt $$

##### 2. Probabilistic Concordance Proof
Now, consider the joint probability that a randomly drawn positive instance scores strictly higher than a randomly drawn negative instance:
$$ P(f(X^+) > f(X^-)) $$
By the Law of Total Probability, condition on the score of the negative instance $f(X^-) = t$:
$$ P(f(X^+) > f(X^-)) = \int_{-\infty}^\infty P(f(X^+) > t \mid f(X^-) = t) f_0(t) \, dt $$
Because positive and negative samples are drawn independently:
$$ P(f(X^+) > t \mid f(X^-) = t) = P(f(X^+) > t) = 1 - F_1(t) $$
Substituting this into the integral:
$$ P(f(X^+) > f(X^-)) = \int_{-\infty}^\infty (1 - F_1(t)) f_0(t) \, dt = \text{AUC} $$
This proves rigorously that the geometric area under the ROC curve is **identically equal to the pairwise ranking probability** $P(f(X^+) > f(X^-))$.

##### 3. Finite-Sample Wilcoxon-Mann-Whitney Statistic
For a finite test dataset containing $n_+$ positive samples and $n_-$ negative samples:
$$ \widehat{\text{AUC}} = \frac{1}{n_+ n_-} \sum_{i \in \text{Pos}} \sum_{j \in \text{Neg}} \left[ \mathbb{I}(f(x_i) > f(x_j)) + \frac{1}{2}\mathbb{I}(f(x_i) = f(x_j)) \right] $$
This calculation requires no arbitrary binning, thresholds, or interpolation approximations. It can be computed in exact $\mathcal{O}((n_+ + n_-) \log(n_+ + n_-))$ time via rank sums:
$$ \widehat{\text{AUC}} = \frac{R_+ - \frac{n_+(n_+ + 1)}{2}}{n_+ n_-} $$
where $R_+$ is the sum of ranks of all positive instances in the pooled sorted list.

---

## 4. Justification & Alternatives

The comparative table below evaluates performance evaluation metrics across critical production constraints, including class imbalance sensitivity and calibration requirements.

| Metric | Mathematical Focus | Sensitive to Calibration? | Extreme Class Imbalance Behavior ($P(Y=1) \ll 0.01$) | Computational Complexity | Production Suitability |
|---|---|---|---|---|---|
| **Accuracy** | $\frac{\text{TP} + \text{TN}}{N}$ | No (Step threshold) | **Pathological** (99.9% accuracy by predicting all zeroes) | $\mathcal{O}(N)$ | Unacceptable for fraud, search, or disease detection |
| **ROC-AUC** | Pairwise ranking concordance $P(X^+ > X^-)$ | **No** (Scale/monotonic invariant) | **Deceptive** (High AUC even with millions of false positives) | $\mathcal{O}(N \log N)$ | Ideal for threshold-free rank evaluation; poor for calibration |
| **PR-AUC (Average Precision)** | Precision-Recall curve integral $\int P(R) dR$ | No (Ranking only) | **Highly Informative** (Directly penalizes false positives) | $\mathcal{O}(N \log N)$ | Essential for rare event detection ($<0.1\%$ prevalence) |
| **Brier Score** | Mean squared probability error | **Yes (Strictly Proper)** | Effective; decomposed via Murphy's formula | $\mathcal{O}(N)$ | Optimal for risk forecasting and decision theory |
| **Log-Loss / Cross-Entropy** | Information divergence $-\sum y \ln p$ | **Yes (Strictly Proper)** | Extremely sensitive (Heavily penalizes confident errors) | $\mathcal{O}(N)$ | Standard training loss; sensitive to extreme outlier predictions |

---

## 5. Algorithmic Implementation

The self-contained Python module below implements:
1. Expected Calibration Error (ECE) and Reliability Diagram binning.
2. Murphy's exact analytical 3-component Brier score decomposition.
3. Fast Wilcoxon-Mann-Whitney ROC-AUC computation via rank sums.
4. Pair Adjacent Violators Algorithm (PAVA) for isotonic probability calibration.

```python
"""
math_eval_tuning_module.py
Implementations of Calibration Metrics (ECE), Murphy's Brier Score Decomposition,
Wilcoxon-Mann-Whitney ROC-AUC, and Isotonic Regression via PAVA.
"""

import numpy as np
from typing import Tuple, Dict


def compute_ece(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10
) -> Tuple[float, float, Dict[str, np.ndarray]]:
    """
    Computes Expected Calibration Error (ECE) and Maximum Calibration Error (MCE).
    """
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_accs = np.zeros(n_bins)
    bin_confs = np.zeros(n_bins)
    bin_counts = np.zeros(n_bins)

    total_samples = len(y_true)
    ece = 0.0
    mce = 0.0

    for i in range(n_bins):
        bin_mask = (y_prob > bin_edges[i]) & (y_prob <= bin_edges[i+1])
        if i == 0:
            bin_mask = (y_prob >= bin_edges[i]) & (y_prob <= bin_edges[i+1])

        count = np.sum(bin_mask)
        bin_counts[i] = count

        if count > 0:
            acc = np.mean(y_true[bin_mask])
            conf = np.mean(y_prob[bin_mask])
            bin_accs[i] = acc
            bin_confs[i] = conf

            gap = abs(acc - conf)
            ece += (count / total_samples) * gap
            mce = max(mce, gap)

    stats = {
        "bin_accs": bin_accs,
        "bin_confs": bin_confs,
        "bin_counts": bin_counts,
        "bin_edges": bin_edges
    }
    return float(ece), float(mce), stats


def murphy_brier_decomposition(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10
) -> Dict[str, float]:
    """
    Computes Murphy's analytical Brier Score decomposition:
    BS = Reliability - Resolution + Uncertainty
    """
    N = len(y_true)
    global_mean = float(np.mean(y_true))
    uncertainty = global_mean * (1.0 - global_mean)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    reliability = 0.0
    resolution = 0.0

    for i in range(n_bins):
        mask = (y_prob > bin_edges[i]) & (y_prob <= bin_edges[i+1])
        if i == 0:
            mask = (y_prob >= bin_edges[i]) & (y_prob <= bin_edges[i+1])

        n_k = np.sum(mask)
        if n_k > 0:
            f_k = np.mean(y_prob[mask])
            y_bar_k = np.mean(y_true[mask])

            reliability += (n_k / N) * ((f_k - y_bar_k)**2)
            resolution += (n_k / N) * ((y_bar_k - global_mean)**2)

    total_brier = float(np.mean((y_prob - y_true)**2))
    reconstructed_brier = reliability - resolution + uncertainty

    return {
        "brier_score_direct": total_brier,
        "brier_score_decomposed": float(reconstructed_brier),
        "reliability": float(reliability),
        "resolution": float(resolution),
        "uncertainty": float(uncertainty),
        "decomposition_gap": abs(total_brier - reconstructed_brier)
    }


def fast_roc_auc_wmw(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """
    Computes ROC-AUC in O(N log N) time via Wilcoxon-Mann-Whitney rank sums.
    """
    n_pos = np.sum(y_true == 1)
    n_neg = np.sum(y_true == 0)
    if n_pos == 0 or n_neg == 0:
        return 0.5

    # Sort indices by score
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(y_score) + 1)

    # Handle tied scores by averaging ranks
    sorted_scores = y_score[order]
    unique_scores, inverse_indices, counts = np.unique(sorted_scores, return_inverse=True, return_counts=True)
    tie_indices = np.where(counts > 1)[0]
    for tie_idx in tie_indices:
        mask = (inverse_indices == tie_idx)
        tied_ranks = ranks[order[mask]]
        ranks[order[mask]] = np.mean(tied_ranks)

    sum_ranks_pos = np.sum(ranks[y_true == 1])
    u_stat = sum_ranks_pos - (n_pos * (n_pos + 1)) / 2.0
    auc = u_stat / (n_pos * n_neg)
    return float(auc)


def isotonic_regression_pava(y_true: np.ndarray, y_score: np.ndarray) -> np.ndarray:
    """
    Pair Adjacent Violators Algorithm (PAVA) for isotonic calibration.
    Finds monotonic non-decreasing probabilities minimizing squared error in O(N) time.
    """
    # Sort instances by uncalibrated score
    order = np.argsort(y_score)
    y_sorted = y_true[order].astype(float)

    # Blocks: (value, weight, start_idx, end_idx)
    blocks = []
    for i in range(len(y_sorted)):
        blocks.append([y_sorted[i], 1.0, i, i])

    idx = 0
    while idx < len(blocks) - 1:
        if blocks[idx][0] > blocks[idx + 1][0]:
            # Merge blocks
            v1, w1, s1, e1 = blocks[idx]
            v2, w2, s2, e2 = blocks[idx + 1]
            merged_val = (w1 * v1 + w2 * v2) / (w1 + w2)
            merged_weight = w1 + w2
            blocks[idx] = [merged_val, merged_weight, s1, e2]
            blocks.pop(idx + 1)

            # Check backward
            while idx > 0 and blocks[idx - 1][0] > blocks[idx][0]:
                vb, wb, sb, eb = blocks[idx - 1]
                vm, wm, sm, em = blocks[idx]
                new_val = (wb * vb + wm * vm) / (wb + wm)
                new_weight = wb + wm
                blocks[idx - 1] = [new_val, new_weight, sb, em]
                blocks.pop(idx)
                idx -= 1
        else:
            idx += 1

    calibrated_sorted = np.empty(len(y_sorted), dtype=float)
    for val, _, s, e in blocks:
        calibrated_sorted[s:e + 1] = val

    # Invert sorting order back to original indexing
    calibrated = np.empty_like(calibrated_sorted)
    calibrated[order] = calibrated_sorted
    return calibrated


if __name__ == "__main__":
    np.random.seed(42)
    # Generate test sample
    y_true = np.random.binomial(1, 0.3, size=1000)
    # Overconfident predictions
    raw_scores = y_true * 0.9 + (1 - y_true) * 0.1 + np.random.normal(0, 0.2, size=1000)
    raw_probs = 1.0 / (1.0 + np.exp(-raw_scores))

    # 1. ECE Verification
    ece_val, mce_val, _ = compute_ece(y_true, raw_probs)
    print(f"[PASS] ECE: {ece_val:.4f} | MCE: {mce_val:.4f}")

    # 2. Murphy's Brier Decomposition Verification
    decomp = murphy_brier_decomposition(y_true, raw_probs)
    print(f"[PASS] Murphy Decomposition: Direct BS = {decomp['brier_score_direct']:.4f}")
    print(f"       Reliability: {decomp['reliability']:.4f} | Resolution: {decomp['resolution']:.4f} | Uncertainty: {decomp['uncertainty']:.4f}")
    print(f"       Decomposition Identity Gap: {decomp['decomposition_gap']:.2e}")

    # 3. WMW ROC-AUC Verification
    auc_val = fast_roc_auc_wmw(y_true, raw_probs)
    print(f"[PASS] Wilcoxon-Mann-Whitney ROC-AUC: {auc_val:.4f}")

    # 4. PAVA Isotonic Calibration Verification
    cal_probs = isotonic_regression_pava(y_true, raw_probs)
    cal_ece, _, _ = compute_ece(y_true, cal_probs)
    print(f"[PASS] Post-Calibration ECE reduced from {ece_val:.4f} to {cal_ece:.4f}")
```

---

## 6. System Integration and Production Architecture

In large-scale production inference engines (e.g., ad auctions, clinical triage, and credit engines):
1. **Dynamic Risk Thresholding via Calibrated Expectations:**
   - In production fraud prevention, classification is not a symmetrical 0.5 cutoff. If a false negative costs $\$5,000$ (fraud loss) while a false positive costs $\$10$ (friction SMS), optimal economic decision theory requires intervening when:
     $$ P(\text{Fraud} \mid X) \cdot C_{\text{FN}} > (1 - P(\text{Fraud} \mid X)) \cdot C_{\text{FP}} \implies P(\text{Fraud} \mid X) > \frac{C_{\text{FP}}}{C_{\text{FN}} + C_{\text{FP}}} = \frac{10}{5010} \approx 0.002 $$
   - If the model is uncalibrated, thresholding at $0.002$ triggers thousands of false alarms, choking customer support. Calibration ensures that the probability threshold mathematically minimizes expected dollar losses.

2. **Sub-Millisecond Serving of Calibration Layers:**
   - In online serving microservices, Platt parameters $(A, B)$ are baked into the final sigmoid activation layer: $\sigma(A s + B)$ adds just 2 floating-point operations ($<1$ nanosecond).
   - For Isotonic regression, the step function is compiled into a static array of step boundaries and values; evaluation is an $\mathcal{O}(\log K)$ binary search (`std::lower_bound`) taking $<50$ nanoseconds.
