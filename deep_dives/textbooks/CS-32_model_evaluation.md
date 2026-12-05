# CS-32: Model Evaluation & Performance Metrics — Diagnostic Mathematics, Calibration & Asymmetric Loss

> **Formal Title:** Statistical Evaluation of Machine Learning Systems: Confusion Contingency Geometry, Calibration Reliability, and Multi-Objective Metrics  
> **Domain Phase:** Phase 4: Classical Machine Learning & XAI  
> **Target Audience:** Staff ML Engineers, Quantitative Model Validators, and System Architects  
> **Estimated Reading Time:** 50 minutes  
> **Companion Notebook:** `curriculum/deep_dives/notebooks/CS-32_model_evaluation.ipynb`  

---

## Executive Summary & High-Level Architecture

### The ELI5 Mental Model
Imagine you are evaluating a student taking an exam with 100 questions.

If the teacher only checks whether the student got an "A" or an "F" (**Overall Accuracy**), they miss crucial diagnostic information. What if 95 questions were trivial and 5 were advanced? A student who guessed "C" on every question might score 95%, yet understand zero advanced concepts!

Now imagine the exam is for a commercial airline pilot. If the student answers a question wrong about in-flight entertainment, no one gets hurt (**False Positive**). But if they answer wrong about engine stall recovery, hundreds of passengers die (**False Negative**). 

A true master evaluator does not look at a single grade:
1. They map errors onto a **Scorecard (Confusion Matrix)** separating harmless errors from fatal disasters.
2. They test the student's confidence (**Calibration**): when the pilot says "I am 99% certain this switch toggles backup oxygen," is it actually backup oxygen 99% of the time, or are they making wild guesses with high confidence?
3. They measure discrimination across all confidence thresholds (**ROC-AUC and PR-AUC**).

This is **Model Evaluation & Performance Metrics**: the rigorous mathematical science of quantifying predictive fidelity, calibration confidence, and economic utility under uncertainty.

### The 30,000-Foot System Perspective
Evaluation is the ground truth of machine learning engineering. A model is only as good as the loss function it minimizes during training and the validation metrics used to audit its production behavior.

The metric universe is stratified into distinct mathematical categories:
1. **Thresholded Binary Classification Metrics**: Contingency counts ($TP, FP, FN, TN$), Precision, Recall, $F_1$, $F_\beta$, and the **Matthews Correlation Coefficient (MCC)**.
2. **Threshold-Agnostic Ranking Curves**: The **ROC Curve** (True Positive Rate vs. False Positive Rate, measuring the Wilcoxon-Mann-Whitney rank statistic) and the **Precision-Recall Curve** (Average Precision / PR-AUC, essential for imbalanced regimes).
3. **Probabilistic Scoring & Calibration**: Strictly proper scoring rules—**Log Loss (Cross-Entropy)** and the **Brier Score**—measuring probabilistic divergence, alongside **Expected Calibration Error (ECE)**.
4. **Continuous Regression Residuals**: Mean Absolute Error ($L_1$), Mean Squared Error ($L_2$), Root Mean Squared Error (RMSE), and the Coefficient of Determination ($R^2$ and Adjusted $R^2$).
5. **Information Retrieval & Ranking**: Discounted Cumulative Gain (**DCG**) and Normalized Discounted Cumulative Gain (**NDCG**).

```mermaid
flowchart TD
    subgraph ModelOutputs ["Model Output Paradigms"]
        ContinuousReg["Continuous Scalar: y_hat in R<br>(Price, Temperature, Latency)"]
        RawLogits["Raw Real Logits: f(x) in (-inf, +inf)<br>(SVM Margin, Boosting Margin)"]
        Probabilities["Posterior Probabilities: p in [0, 1]<br>(Logistic Sigmoid, Softmax)"]
        RankedList["Ranked Retrieval List: [item_1, item_2, ...]<br>(Search Engine, Recommender)"]
    end

    subgraph MetricTaxonomy ["Evaluation Metrics Taxonomy"]
        RegMetrics["Regression Loss Metrics:<br>- MAE (Robust L1)<br>- MSE / RMSE (Penalty L2)<br>- R^2 & Adjusted R^2"]
        RankMetrics["Ranking & Order Metrics:<br>- ROC-AUC (Rank Equivalence)<br>- PR-AUC (Skew Invariant)<br>- NDCG@K (Recommender)"]
        CalibMetrics["Proper Calibration Rules:<br>- Log-Loss (KL Divergence)<br>- Brier Score: (1/N) sum (p - y)^2<br>- ECE: Expected Calibration Error"]
        BinaryMetrics["Threshold Contingency Metrics:<br>- Precision & Recall<br>- F_beta Score<br>- Matthews Correlation (MCC)"]
    end

    subgraph DecisionTier ["Production Gatekeeping & Serving"]
        RegMetrics --> ModelDeploy["Model Registry & Validation Gate"]
        RankMetrics --> ModelDeploy
        CalibMetrics --> ModelDeploy
        BinaryMetrics --> ModelDeploy
    end

    ContinuousReg --> RegMetrics
    RawLogits --> RankMetrics
    Probabilities --> CalibMetrics & BinaryMetrics
    RankedList --> RankMetrics
```

---

## Motivation & First-Principles Intuition

### The Structural Crisis of Accuracy & Uncalibrated Confidence
In production systems, three fundamental failures occur when practitioners rely on naive metrics:
1. **The Base-Rate Fallacy**: On a fraud dataset with $0.05\%$ fraud, a dumb model predicting legitimate 100% of the time achieves **$99.95\%$ accuracy**. Accuracy completely decouples from utility.
2. **The ROC-AUC Negative Inflation Trap**: In search engines with $10,000,000$ negative documents, generating $100,000$ false positives produces an $FPR = 10^5 / 10^7 = 1\%$. The ROC-AUC remains an astonishing $0.98$, masking the fact that **$99\%$ of the search engine's top results are irrelevant junk**!
3. **Overconfident Calibration Drift**: Modern deep networks and boosted tree ensembles frequently output extreme posterior probabilities (e.g. $p = 0.999$) that are wildly uncalibrated. If an autonomous driving vision system claims $99\%$ confidence that an obstacle is a plastic bag, but it is only correct $60\%$ of the time, the vehicle will crash.

### The Breakthrough: Before vs. After
The table below illustrates the diagnostic power of advanced evaluation metrics versus naive baselines.

| Diagnostic Property | Accuracy | $F_1$ Score | Matthews Correlation (MCC) | AUC-ROC | PR-AUC (Average Precision) | Brier Score |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Resistant to Class Skew** | Catastrophic failure. | Moderate (Ignores $TN$). | **Superb** (Symmetric on all 4 quadrants). | Poor (Masks massive $FP$ via large $TN$). | **Superb** (Focuses strictly on positive purity). | Superb (Proper scoring rule). |
| **Symmetry on Class Swapping** | Symmetric. | Asymmetric (Depends on which class is positive). | **Strictly Symmetric** (Invariant to positive/negative flip). | Asymmetric. | Asymmetric. | Symmetric. |
| **Threshold Independence** | Requires fixed threshold $\tau=0.5$. | Requires fixed threshold $\tau=0.5$. | Requires fixed threshold $\tau=0.5$. | **Independent** (Integrates over all $\tau$). | **Independent** (Integrates over all $\tau$). | Evaluates continuous probabilities. |
| **Calibration Sensitivity** | Zero (Rank only). | Zero (Rank only). | Zero (Rank only). | Zero (Rank only; invariant to monotonic transforms). | Zero (Rank only). | **Maximum** (Directly penalizes probability error). |
| **Mathematical Range** | $[0.0, 1.0]$ | $[0.0, 1.0]$ | **$[-1.0, +1.0]$** ($-1$ complete disagreement, $+1$ perfect). | $[0.5, 1.0]$ | $[P(y=1), 1.0]$ | $[0.0, 1.0]$ (Lower is better). |

---

## First-Principles Mathematical Formulation

### 1. The Confusion Matrix & Contingency Geometry
For a binary classification task with true labels $y \in \{0, 1\}$ and thresholded binary predictions $\hat{y} \in \{0, 1\}$, predictions partition into four mutually exclusive quadrants:
$$ N = TP + FP + FN + TN $$

From this contingency table, we derive foundational conditional probabilities:
- **True Positive Rate (TPR / Recall / Sensitivity)**:
  $$ \text{TPR} = P(\hat{y} = 1 \mid y = 1) = \frac{TP}{TP + FN} $$
- **False Positive Rate (FPR / Fall-out)**:
  $$ \text{FPR} = P(\hat{y} = 1 \mid y = 0) = \frac{FP}{FP + TN} $$
- **Positive Predictive Value (PPV / Precision)**:
  $$ \text{PPV} = P(y = 1 \mid \hat{y} = 1) = \frac{TP}{TP + FP} $$
- **Specificity (True Negative Rate / TNR)**:
  $$ \text{TNR} = P(\hat{y} = 0 \mid y = 0) = \frac{TN}{TN + FP} = 1 - \text{FPR} $$

### 2. $F_\beta$ Score: Generalizing the Harmonic Mean
The arithmetic mean $\frac{P + R}{2}$ allows a model with $100\%$ Recall and $0\%$ Precision to score $50\%$. To penalize extreme imbalances, the **$F_1$ Score** employs the **Harmonic Mean**:
$$ \frac{1}{F_1} = \frac{1}{2}\left( \frac{1}{\text{Precision}} + \frac{1}{\text{Recall}} \right) \implies \boxed{F_1 = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}} = \frac{2 TP}{2 TP + FP + FN}} $$

The generalized **$F_\beta$ Score** introduces weighting parameter $\beta \in \mathbb{R}^+$, where $\beta$ specifies how many times more important Recall is compared to Precision:
$$ \boxed{F_\beta = (1 + \beta^2) \frac{\text{Precision} \cdot \text{Recall}}{\beta^2 \text{Precision} + \text{Recall}} = \frac{(1 + \beta^2) TP}{(1 + \beta^2) TP + \beta^2 FN + FP}} $$
- $\beta = 1.0$: Standard $F_1$ (equal weight to Precision and Recall).
- $\beta = 2.0$: $F_2$ Score (weights Recall twice as heavily as Precision; standard in medical screening and fraud).
- $\beta = 0.5$: $F_{0.5}$ Score (weights Precision twice as heavily as Recall; standard in customer spam filters).

### 3. Matthews Correlation Coefficient (MCC): Pearson's $\phi$ on Contingency Tables
The Matthews Correlation Coefficient is the discrete equivalent of **Pearson's Product-Moment Correlation Coefficient** calculated between binary ground truth vector $\mathbf{y}$ and prediction vector $\mathbf{\hat{y}}$:
$$ \boxed{\text{MCC} = \frac{TP \times TN - FP \times FN}{\sqrt{(TP + FP)(TP + FN)(TN + FP)(TN + FN)}}} $$
- $\text{MCC} \in [-1.0, +1.0]$:
  - $+1.0$: Perfect agreement.
  - $0.0$: Equivalent to random guessing.
  - $-1.0$: Total inverse prediction (predicting exact opposite).
Unlike $F_1$, MCC treats True Negatives with equal importance, remaining completely robust even when classes are swapped or heavily skewed.

### 4. AUC-ROC: Wilcoxon-Mann-Whitney Statistic Equivalence
The Receiver Operating Characteristic (ROC) curve traces the parametric trajectory $(\text{FPR}(\tau), \text{TPR}(\tau))$ as threshold $\tau$ sweeps from $1.0$ down to $0.0$.
$$ \text{AUC-ROC} = \int_{0}^1 \text{TPR}(\tau) \, d\text{FPR}(\tau) $$

**The Equivalence Theorem:**
Mathematically, AUC-ROC is identically equal to the normalized **Wilcoxon-Mann-Whitney $U$-statistic**. Given a randomly chosen positive observation $\mathbf{x}^+ \sim \mathcal{D}_1$ and a randomly chosen negative observation $\mathbf{x}^- \sim \mathcal{D}_0$, AUC-ROC is the exact probability that the classifier assigns a higher score to the positive instance:
$$ \boxed{\text{AUC-ROC} = P\left( f(\mathbf{x}^+) > f(\mathbf{x}^-) \right) + \frac{1}{2} P\left( f(\mathbf{x}^+) = f(\mathbf{x}^-) \right)} $$

### 5. Probabilistic Proper Scoring Rules & Calibration: Brier Score & ECE
A scoring rule $S(p, y)$ is **strictly proper** if and only if the expected score is uniquely minimized when the predicted probability $p$ equals the true underlying conditional probability $P(y = 1 \mid \mathbf{x})$.
- **Log Loss (Cross-Entropy)**:
  $$ \mathcal{L}_{\text{log}}(y, p) = -\frac{1}{N}\sum_{i=1}^N \left[ y_i \log p_i + (1 - y_i) \log(1 - p_i) \right] $$
- **Brier Score (Mean Squared Probability Error)**:
  $$ \boxed{\text{BS} = \frac{1}{N}\sum_{i=1}^N (p_i - y_i)^2} $$
  The Brier score decomposes cleanly into three intuitive components (Murphy, 1973):
  $$ \text{BS} = \text{Reliability} - \text{Resolution} + \text{Uncertainty} $$

#### Expected Calibration Error (ECE):
Partition predicted probabilities into $M$ equally spaced bins $B_1, \dots, B_M$ (e.g. $[0.0, 0.1], [0.1, 0.2], \dots$).
$$ \boxed{\text{ECE} = \sum_{m=1}^M \frac{|B_m|}{N} \left| \text{acc}(B_m) - \text{conf}(B_m) \right|} $$
where $\text{acc}(B_m) = \frac{1}{|B_m|}\sum_{i \in B_m} y_i$ is empirical accuracy and $\text{conf}(B_m) = \frac{1}{|B_m|}\sum_{i \in B_m} p_i$ is average confidence.

### 6. Mathematical Notation Glossary

| Notation | Formal Space / Range | Concrete System Meaning |
| :--- | :--- | :--- |
| $\text{TPR}, \text{FPR}$ | $[0.0, 1.0]$ | True Positive Rate (Sensitivity) and False Positive Rate (Fall-out). |
| $F_\beta$ | $[0.0, 1.0]$ | Generalized harmonic mean weighting Recall $\beta$ times more than Precision. |
| $\text{MCC}$ | $[-1.0, +1.0]$ | Matthews Correlation Coefficient; Pearson $\phi$-correlation on $2 \times 2$ table. |
| $\text{BS} \in [0, 1]$ | $\frac{1}{N}\sum (p_i - y_i)^2$ | Brier Score; strictly proper scoring rule quantifying probability calibration. |
| $\text{ECE} \in [0, 1]$ | Expected Calibration Error | Weighted divergence between model confidence and actual empirical accuracy. |
| $R^2, R_{\text{adj}}^2$ | $(-\infty, 1.0]$ | Coefficient of Determination; proportion of variance explained by regression. |
| $\text{NDCG}@K$ | $[0.0, 1.0]$ | Normalized Discounted Cumulative Gain at rank cut-off $K$. |

---

## Algorithmic Mechanics & Computational Workflow

### Step-by-Step Calibration & Threshold Workflow

```mermaid
flowchart TD
    subgraph ModelScoring ["Probability Generation"]
        TestSet["Test Dataset: {x_i, y_i}"] --> Model["Raw Model Forward Pass"]
        Model --> RawProb["Raw Probabilities: p_hat in [0, 1]"]
    end

    subgraph CalibrationAudit ["Reliability & Calibration Audit"]
        RawProb --> Binning["Partition into M Confidence Bins B_1..B_M"]
        Binning --> ECE_Calc["Compute Expected Calibration Error (ECE)"]
        ECE_Calc --> RelDiagram["Plot Reliability Diagram (Calibration Curve)"]
        RelDiagram --> CalibDecision{"ECE > 0.05 (Miscalibrated)?"}
        CalibDecision -- Yes --> PlattScale["Apply Platt Scaling / Isotonic Regression"]
        CalibDecision -- No --> CalibratedProbs["Calibrated Probabilities p*"]
        PlattScale --> CalibratedProbs
    end

    subgraph ThresholdOptimization ["Optimal Decision Thresholding"]
        CalibratedProbs --> CostMatrix["Input Business Cost Matrix: C_FN, C_FP"]
        CostMatrix --> Sweep["Sweep Operating Threshold tau in [0.01, 0.99]"]
        Sweep --> MinRisk["Identify Optimal Threshold tau* Minimizing Cost"]
        MinRisk --> ProdEngine["Deploy Thresholded Production Rule"]
    end
```

### Pure Python/NumPy Implementation: Comprehensive Metric Suite
The following production-ready module computes the complete family of binary classification and calibration metrics from scratch in pure NumPy.

```python
import numpy as np

def compute_confusion_matrix(y_true, y_pred):
    '''Computes 2x2 contingency matrix: TP, FP, FN, TN.'''
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    tn = np.sum((y_true == 0) & (y_pred == 0))
    return tp, fp, fn, tn

def evaluate_metrics(y_true, y_pred, y_prob, beta=1.0, n_bins=10):
    '''Comprehensive first-principles evaluation suite in pure NumPy.'''
    tp, fp, fn, tn = compute_confusion_matrix(y_true, y_pred)
    n = len(y_true)

    # 1. Fundamental Rates
    accuracy = (tp + tn) / n if n > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    # 2. F-beta Score
    denom_f = (1.0 + beta ** 2) * tp + (beta ** 2) * fn + fp
    f_beta = (1.0 + beta ** 2) * tp / denom_f if denom_f > 0 else 0.0

    # 3. Matthews Correlation Coefficient (MCC)
    mcc_denom = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (float(tp * tn) - float(fp * fn)) / mcc_denom if mcc_denom > 0 else 0.0

    # 4. Brier Score
    brier = np.mean((y_prob - y_true) ** 2)

    # 5. Expected Calibration Error (ECE)
    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_accs, bin_confs, bin_counts = [], [], []

    for m in range(n_bins):
        in_bin = (y_prob >= bin_boundaries[m]) & (y_prob < bin_boundaries[m + 1])
        bin_size = np.sum(in_bin)
        bin_counts.append(bin_size)
        if bin_size > 0:
            bin_acc = np.mean(y_true[in_bin])
            bin_conf = np.mean(y_prob[in_bin])
            bin_accs.append(bin_acc)
            bin_confs.append(bin_conf)
            ece += (bin_size / n) * np.abs(bin_acc - bin_conf)
        else:
            bin_accs.append(0.0)
            bin_confs.append((bin_boundaries[m] + bin_boundaries[m + 1]) / 2.0)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f_beta": f_beta,
        "mcc": mcc,
        "brier_score": brier,
        "ece": ece,
        "bin_accs": bin_accs,
        "bin_confs": bin_confs
    }
```

---

## Real-World Architecture & Engineering Implementation

### Probability Calibration Architecture: Platt Scaling vs. Isotonic Regression
Raw predictions from modern machine learning algorithms do not naturally reflect Bayesian posteriors:
1. **Tree Ensembles (Random Forest / GBDT)**: Averaging leaf counts produces squashed probability distributions bounded away from $0.0$ and $1.0$.
2. **Support Vector Machines (SVM)**: Output raw geometric signed distances $f(\mathbf{x}) \in (-\infty, +\infty)$.
3. **Deep Neural Networks**: Suffer from extreme overconfidence due to unregularized cross-entropy minimization on easy examples.

```mermaid
flowchart LR
    RawOutput["Raw Model Score f(x)"] --> Choice{"Calibration Algorithm"}
    Choice -- Parametric (Smooth Sigmoid) --> Platt["Platt Scaling (Logistic Regression)<br>P(y=1|f) = 1 / (1 + exp(A*f + B))<br>Fast, Low Variance, Small Data (N < 1000)"]
    Choice -- Non-Parametric (Piecewise Step) --> Isotonic["Isotonic Regression (PAVA)<br>min sum (y_i - m_i)^2 s.t. m_1 <= ... <= m_N<br>Zero Assumptions, Large Data (N > 10,000)"]
    Platt --> CalibratedOutput["Calibrated True Bayesian Probability p*"]
    Isotonic --> CalibratedOutput
```

### Production Cross-Validation Schemes & Leakage Control
Selecting the wrong cross-validation scheme produces biased validation scores that fail in production:
1. **Stratified K-Fold**: Mandatory for imbalanced datasets; preserves exact class ratio $N_{\text{pos}} / N_{\text{neg}}$ across every fold.
2. **Group K-Fold**: Mandatory when instances are correlated by entity (e.g. multiple transactions from the same `customer_id`, or multiple chest X-rays from the same `patient_id`). Prevents patient-identity leakage.
3. **TimeSeriesSplit (Rolling Origin)**: Mandatory for temporal data. Train folds strictly precede validation folds ($\mathcal{D}_{\text{train}} \le t < \mathcal{D}_{\text{val}}$), preventing future-information lookahead leakage.

---

## Comparative Decision Matrix & Trade-Off Analysis

| Metric | Primary Purpose | Optimal Range | Robust to Class Skew | Evaluates Rank or Probability? | Sensitive to False Positives | Sensitive to False Negatives |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Accuracy** | Balanced sanity checks | $[0.0, 1.0]$ (Higher) | **No (Trivial prior trap)** | Thresholded ($\tau=0.5$) | Symmetric | Symmetric |
| **Precision** | False alarm aversion | $[0.0, 1.0]$ (Higher) | **Yes** | Thresholded | **Maximum** | Zero |
| **Recall** | False negative aversion | $[0.0, 1.0]$ (Higher) | **Yes** | Thresholded | Zero | **Maximum** |
| **$F_1$ Score** | Balanced harmonic precision/recall | $[0.0, 1.0]$ (Higher) | Moderate | Thresholded | High | High |
| **MCC** | Golden standard binary score | $[-1.0, +1.0]$ (Higher) | **Superb** | Thresholded | **High** | **High** |
| **AUC-ROC** | Threshold-free discrimination | $[0.5, 1.0]$ (Higher) | Poor under heavy skew | Rank-Order | Moderate | Moderate |
| **PR-AUC** | Retrieval / Skew discrimination | $[P(y=1), 1.0]$ (Higher) | **Superb** | Rank-Order | **Maximum** | High |
| **Brier Score** | Probabilistic calibration | $[0.0, 1.0]$ (Lower) | **Superb** | Continuous Probability | High | High |

### Prescriptive Guidelines: When to Use vs. When NOT to Use
- **Use PR-AUC** whenever class balance is skewed ($\rho > 10$), such as ad click prediction, anomaly detection, or fraud detection.
- **Use MCC** whenever reporting a single summary scalar for binary classification; MCC exposes when a model is cheating on imbalanced data.
- **Use Brier Score and ECE** whenever model outputs feed into automated decision systems or financial sizing (e.g., betting sizing via the Kelly Criterion).
- **Do NOT use ROC-AUC as the sole metric for rare event detection**: A high ROC-AUC ($0.95$) can co-exist with a disastrously low Precision ($2\%$).

---

## Failure Modes, Edge Cases & Antipatterns

### Diagnostic & Remediation Playbook

| Failure Mode | Root Cause | Observable Symptom | Detection Method | Mitigation Strategy |
| :--- | :--- | :--- | :--- | :--- |
| **ROC-AUC False Security Illusion** | Relying on ROC-AUC when negative class is massive ($TN \gg 10^5$). | ROC-AUC reports $0.97$, but top-ranked predictions are $95\%$ false positives. | Plot Precision-Recall curve alongside ROC curve; compare AP to ROC. | **Deprecate ROC-AUC; enforce PR-AUC as the primary gatekeeping KPI**. |
| **Temporal Data Lookahead Leakage** | Using standard random K-Fold CV on time-series or financial price data. | Validation $R^2$ is $0.85$, but production live trading loses money immediately. | Check if training folds contain timestamps that occur after validation timestamps. | Replace K-Fold with **`TimeSeriesSplit`** or rolling-origin expanding windows. |
| **Optimistic Nested CV Bias** | Tuning hyperparameters and evaluating generalization on the same validation loop. | Selected model underperforms reported validation score by $15\%$. | Compare single CV score against an outer holdout test split. | Implement **Nested Cross-Validation** (Outer 5-fold for eval, Inner 3-fold for tuning). |
| **Overconfident Miscalibration Crash** | Deploying deep neural network logits directly as probabilities without calibration. | Model outputs $99.9\%$ confidence on misclassified edge-case inputs. | Compute Expected Calibration Error (ECE) and plot reliability diagram. | Calibrate outputs via **Temperature Scaling** or **Platt Scaling** (`CalibratedClassifierCV`). |
| **Group Identity Leakage** | Splitting multi-record user sessions randomly across train and test sets. | Validation accuracy is $98\%$, but fails on completely new, unseen users. | Check overlap of `user_id` or `patient_id` between train and test splits. | Use **`GroupKFold`** or **`StratifiedGroupKFold`** partitioned strictly by entity ID. |

---

## Senior-Level System Design & Staff Interview Questions

### Scenario 1 (Mathematical Derivation & Proof): Proof that AUC-ROC Equals the Wilcoxon-Mann-Whitney Statistic
**Question:** Prove mathematically that the Area Under the Receiver Operating Characteristic Curve (AUC-ROC) is identically equal to the probability that a randomly chosen positive observation is scored higher than a randomly chosen negative observation:
$$ \text{AUC-ROC} = P(f(\mathbf{x}^+) > f(\mathbf{x}^-)) $$

**Staff-Level Mathematical Solution:**
1. **Parametric Definition of ROC Curve**:
   Let continuous score $S = f(\mathbf{x})$ have probability density $f_1(s)$ for positive instances ($y = 1$) and $f_0(s)$ for negative instances ($y = 0$).
   For any threshold $\tau \in (-\infty, +\infty)$:
   $$ \text{TPR}(\tau) = P(S > \tau \mid y = 1) = \int_{\tau}^\infty f_1(s) \, ds $$
   $$ \text{FPR}(\tau) = P(S > \tau \mid y = 0) = \int_{\tau}^\infty f_0(s) \, ds $$
2. **Computing Area Under the Curve (AUC)**:
   By definition of integration with respect to $\text{FPR}$:
   $$ \text{AUC} = \int_{0}^1 \text{TPR} \, d(\text{FPR}) $$
   Note that as threshold $\tau$ goes from $+\infty$ to $-\infty$, $\text{FPR}(\tau)$ increases from $0$ to $1$.
   The differential is:
   $$ d(\text{FPR}(\tau)) = d\left( \int_\tau^\infty f_0(t) \, dt \right) = -f_0(\tau) \, d\tau $$
3. **Substituting into the Integral**:
   Substituting $\text{TPR}(\tau)$ and $d(\text{FPR})$ with inverted integration limits:
   $$ \text{AUC} = \int_{+\infty}^{-\infty} \text{TPR}(\tau) \left( -f_0(\tau) \, d\tau \right) = \int_{-\infty}^\infty \text{TPR}(\tau) f_0(\tau) \, d\tau $$
   Substituting the integral definition of $\text{TPR}(\tau)$:
   $$ \text{AUC} = \int_{-\infty}^\infty \left[ \int_\tau^\infty f_1(s) \, ds \right] f_0(\tau) \, d\tau $$
4. **Probabilistic Expectation Formulation**:
   Notice that the outer integral integrates over the distribution of the negative variable $T \sim f_0$, and the inner integral evaluates the probability that an independent positive variable $S \sim f_1$ exceeds $\tau = T$:
   $$ \boxed{\text{AUC} = \mathbb{E}_{T \sim f_0}\left[ P(S > T \mid T) \right] = P(S > T) = P(f(\mathbf{x}^+) > f(\mathbf{x}^-))} $$
   This completes the rigorous mathematical proof.

---

### Scenario 2 (Production System Architecture): Multi-Armed Bandit & A/B Validation Pipeline at 50,000 QPS
**Question:** Design a real-time model evaluation and gatekeeping architecture for an e-commerce personalized search ranking model serving $50,000\text{ QPS}$. 
The platform runs continuous champion/challenger experiments across $15$ candidate models. The evaluation system must compute online NDCG@10, calibration drift, and business revenue metrics with a **maximum feedback lag of 60 seconds**.

```mermaid
flowchart LR
    subgraph ServingCluster ["50,000 QPS Search Serving Tier"]
        Query["Search Request (50k QPS)"] --> Router["Experimentation Traffic Router<br>(Hash User ID -> Variant A/B/C)"]
        Router --> M_Champ["Champion Model (80% Traffic)"]
        Router --> M_Chal1["Challenger 1 (10% Traffic)"]
        Router --> M_Chal2["Challenger 2 (10% Traffic)"]
        M_Champ & M_Chal1 & M_Chal2 --> SearchImp["Log Impressions + Model Scores to Kafka"]
    end

    subgraph FeedbackPipeline ["Real-Time Event Attribution (<60s)"]
        SearchImp --> Kafka["Kafka Impression & Click Topics"]
        UserAction["User Purchases / Clicks"] --> Kafka
        Kafka --> Flink["Apache Flink Streaming Join Engine<br>(60-second Sliding Session Window)"]
    end

    subgraph RealTimeMetrics ["Real-Time Metric Aggregator"]
        Flink --> MetricStore["In-Memory Metric Calculator (ClickHouse)<br>- Online NDCG@10 per variant<br>- Conversion Brier Score & ECE<br>- Revenue per Search Query"]
        MetricStore --> Gatekeeper["Automated Circuit Breaker & Gatekeeper"]
    end

    subgraph ActionTier ["Automated Orchestration"]
        Gatekeeper --> AutoPromote["Auto-Promote Challenger if stat-sig > 99%"]
        Gatekeeper --> CircuitBreaker["Emergency Rollback if ECE > 0.08 or Revenue drops > 2%"]
    end
```

**Staff-Level Solution:**
1. **Traffic Routing & Experimentation Integrity**:
   - Hash `user_id` using MurmurHash3 to assign users deterministically into mutually exclusive variant buckets, preventing cross-model contamination within a user session.
2. **Streaming Event Join Pipeline (Apache Flink)**:
   - Ranker models log query ID, model version, candidate item IDs, and raw predicted scores to a high-throughput Kafka topic.
   - User engagement events (clicks, add-to-carts, purchases) stream into an action topic.
   - Apache Flink performs an in-memory **Point-in-Time Stateful Join** matching impressions to conversions within a 60-second window.
3. **Metric Calculation & Automated Circuit Breaker**:
   - For every 60-second window, Flink calculates:
     a) **Online NDCG@10**: Measuring relevance ranking quality against actual purchased items.
     b) **Calibration ECE & Brier Score**: Ensuring predicted conversion probabilities match empirical buy rates.
     c) **Average Revenue per Query (ARPQ)**.
   - **Automated Circuit Breaker**: If a challenger model exhibits an Expected Calibration Error $\text{ECE} > 0.08$ or revenue drops by $> 2.0\%$ with $p < 0.01$, the router automatically disables traffic allocation in real time, rolling back to the champion model in $< 5\text{ seconds}$.

---

### Candidate Evaluation Rubric
- **Junior Response**: Explains accuracy, precision, and recall. Recommends choosing the model with the highest accuracy. Unaware of the difference between ROC-AUC and PR-AUC.
- **Senior Response**: Proves the mathematical formulation of $F_1$ as the harmonic mean. Contrasts ROC-AUC vs PR-AUC under class skew. Explains Expected Calibration Error and Platt scaling.
- **Staff-Level Response**: Rigorously derives the Wilcoxon-Mann-Whitney equivalence for AUC-ROC. Formulates proper scoring rules and Brier score decomposition. Designs a high-throughput streaming evaluation architecture with Apache Flink, online NDCG tracking, and automated real-time circuit breakers.

---

## Laboratory Walkthrough & Notebook Companion Guide

The companion notebook `curriculum/deep_dives/notebooks/CS-32_model_evaluation.ipynb` provides full executable implementations for this topic:

### Key Computational Experiments:
1. **From-Scratch Metric Engine Benchmark**: Computes precision, recall, $F_\beta$, MCC, Brier score, and ECE in pure NumPy, matching Scikit-Learn output metrics.
2. **The Base-Rate Fallacy Simulation**: Evaluates a model under shifting class imbalances from 50:50 to 99:1, plotting how accuracy deceives while MCC and PR-AUC remain robust.
3. **Empirical Verification of the Wilcoxon-Mann-Whitney Equivalence**: Computes the pairwise rank order probability $P(f(\mathbf{x}^+) > f(\mathbf{x}^-))$ directly, verifying that it matches Scikit-Learn's `roc_auc_score` down to machine precision.
4. **Reliability Curves & Calibration Audit**: Contrasts uncalibrated Random Forest probabilities against calibrated Platt Scaling and Isotonic Regression models, plotting reliability diagrams and ECE bars.
5. **Regression Metric Trade-Offs**: Injects heavy-tailed Cauchy noise into a continuous regression dataset and contrasts MAE ($L_1$) stability against MSE ($L_2$) sensitivity.
