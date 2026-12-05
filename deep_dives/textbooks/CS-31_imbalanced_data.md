# CS-31: Imbalanced Data & Sampling Techniques — Cost-Sensitive Learning, Manifold Synthesis & Boundary Dynamics

> **Formal Title:** Class Distribution Skew: Synthetic Minority Oversampling (SMOTE/ADASYN), Cost-Sensitive Risk, and Data Leakage Prevention  
> **Domain Phase:** Phase 4: Classical Machine Learning & XAI  
> **Target Audience:** Staff ML Engineers, Quantitative Fraud Modelers, and Healthcare AI Specialists  
> **Estimated Reading Time:** 48 minutes  
> **Companion Notebook:** `curriculum/deep_dives/notebooks/CS-31_imbalanced_data.ipynb`  

---

## Executive Summary & High-Level Architecture

### The ELI5 Mental Model
Imagine a rare disease clinic screening 10,000 patients every week. On average, only 10 patients actually have the disease (a 99.9% to 0.1% class imbalance).

A lazy medical intern invents a "miracle" diagnostic algorithm that simply stamps **"HEALTHY"** on every single file without reading a single symptom. On paper, the intern boasts an astonishing **99.9% accuracy**! Yet the hospital fires them immediately because their algorithm has a **0% detection rate (0% recall)** on the sick patients who will now die without treatment.

Standard machine learning algorithms act exactly like that lazy intern: because they are programmed to maximize overall accuracy or minimize aggregate loss, they can score 99% simply by ignoring the minority class entirely. 

To fix this, we have three fundamental strategies:
1. **Rebalance the Patient Files (Resampling)**: Synthesize realistic artificial minority case files (**SMOTE / ADASYN**) or prune uninformative majority files (**Tomek Links**).
2. **Increase the Fine (Cost-Sensitive Learning)**: Impose a $10,000 penalty for missing a sick patient, compared to a $10 penalty for running an extra confirmatory blood test.
3. **Move the Alarm Trigger (Threshold Moving)**: Sound the alarm if the disease probability is just $5\%$ rather than waiting for $50\%$.

This is **Imbalanced Data & Sampling Engineering**: counteracting distributional skew to build robust models when false negatives carry catastrophic real-world costs.

### The 30,000-Foot System Perspective
In real-world applications—such as ad-click prediction ($0.01\%$), credit card fraud ($0.05\%$), cybersecurity network intrusion ($0.1\%$), or rare clinical diagnoses ($0.2\%$)—the class prior distribution $P(y)$ is intensely skewed:
$$ \rho = \frac{N_{\text{majority}}}{N_{\text{minority}}} \gg 10^2 $$

Standard Empirical Risk Minimization (ERM) minimizes the unweighted average loss across all $N$ instances:
$$ \mathcal{R}_{\text{emp}}(f) = \frac{1}{N} \sum_{i=1}^N \mathcal{L}(y_i, f(\mathbf{x}_i)) = \frac{N_{\text{maj}}}{N} \left( \frac{1}{N_{\text{maj}}} \sum_{i \in \text{maj}} \mathcal{L} \right) + \frac{N_{\text{min}}}{N} \left( \frac{1}{N_{\text{min}}} \sum_{i \in \text{min}} \mathcal{L} \right) $$
When $N_{\text{min}} / N \to 0$, the minority term contributes negligibly to the gradient, driving the optimization toward the trivial majority prior.

```mermaid
flowchart TD
    subgraph RawData ["Severely Imbalanced Distribution"]
        Data["Raw Training Data: N_maj >> N_min (e.g. 99.9% vs 0.1%)"]
    end

    subgraph RemediationTaxonomy ["The Three Remediation Pillars"]
        DataLevel["1. Data-Level Resampling<br>- Synthetic Oversampling (SMOTE, ADASYN)<br>- Boundary Cleaning (Tomek Links, ENN)<br>- Hybrid Pipelines (SMOTETomek)"]
        AlgoLevel["2. Algorithm-Level Cost-Sensitive Risk<br>- Weighted Cross-Entropy Loss: w_c = N / (2 * N_c)<br>- Focal Loss: FL(p_t) = -alpha (1 - p_t)^gamma log(p_t)<br>- Balanced Ensembles (BalancedRandomForest)"]
        PostLevel["3. Post-Hoc Threshold Optimization<br>- Cost Matrix Utility Maximization<br>- Optimal Threshold Shift: tau* = C_FP / (C_FP + C_FN)<br>- Precision-Recall Operating Curves"]
    end

    subgraph VerificationGuard ["Production Pipeline Guardrails"]
        NoLeak["Cross-Validation Leakage Prevention:<br>Resampling MUST occur strictly INSIDE CV training folds!"]
        Metrics["Proper Metric Evaluation:<br>PR-AUC, Recall@Precision=k, Cost-Utility Curves<br>(Strictly Ban Accuracy & ROC-AUC under severe skew)"]
    end

    Data --> DataLevel & AlgoLevel & PostLevel
    DataLevel & AlgoLevel & PostLevel --> NoLeak --> Metrics
```

---

## Motivation & First-Principles Intuition

### The Base-Rate Fallacy & The Metric Breakdown
When evaluating skewed distributions, standard statistical metrics collapse:
1. **The Accuracy Paradox**: A classifier predicting the majority class uniformly achieves accuracy $1 - \rho^{-1}$, masking complete model failure.
2. **The ROC-AUC Distortion**: The Receiver Operating Characteristic curve plots True Positive Rate ($TPR = \frac{TP}{TP+FN}$) against False Positive Rate ($FPR = \frac{FP}{FP+TN}$). When the negative class is massive ($TN = 1,000,000$), generating $5,000$ false positives yields an $FPR = \frac{5000}{1005000} \approx 0.0049$. The ROC curve barely budges, presenting a deceptively stellar curve even though **precision has collapsed to single digits**!
3. **The PR-AUC Remedy**: The Precision-Recall curve plots Precision ($\frac{TP}{TP+FP}$) against Recall ($\frac{TP}{TP+FN}$). Because True Negatives ($TN$) never enter either axis, PR-AUC directly exposes false positive inflation under severe class skew.

### The Breakthrough: Before vs. After
The table below illustrates the structural progression of imbalanced data remediation techniques.

| Method / Approach | Random Oversampling (ROS) | Random Undersampling (RUS) | SMOTE (Chawla 2002) | ADASYN (He 2008) | Balanced Random Forest (Chen 2004) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Resampling Mechanism** | Duplicates existing minority samples with replacement. | Discards majority class samples uniformly at random. | **Interpolates synthetic points** along $k$-NN line segments. | **Density-weighted interpolation** focused on borderline points. | **Bootstrap sampling with replacement** balanced to 1:1 per tree. |
| **Overfitting Risk** | **Extreme** (Exact sample replication causes memorization). | Minimal (Reduces model complexity). | Low to Moderate (Expands minority convex hull). | Low (Distributes points according to boundary difficulty). | **Minimal** (Ensemble averaging dampens variance). |
| **Information Loss** | Zero information lost. | **Catastrophic** (Discards valuable majority boundary info). | Zero information lost. | Zero information lost. | Zero information lost across the full forest. |
| **Boundary Geometry** | Shrunken, tight decision islands around duplicate points. | Broad, imprecise boundaries with high variance. | Continuous, convex feature-space bridges. | Focused, high-density minority margins. | Smooth, multi-tree aggregated boundary cuts. |
| **Computational Footprint** | Increases training dataset size. | **Radical speedup** (Reduces training size). | Increases dataset size moderately. | Increases dataset size moderately. | Fast multi-threaded parallel training. |

---

## First-Principles Mathematical Formulation

### 1. Cost-Sensitive Empirical Risk Minimization
In commercial and medical decision systems, different classification errors carry drastically asymmetric costs. We define the **Cost Matrix** $\mathbf{C} \in \mathbb{R}^{2 \times 2}$:
$$ \mathbf{C} = \begin{pmatrix} C(0, 0) & C(0, 1) \\ C(1, 0) & C(1, 1) \end{pmatrix} $$
where $C(y, \hat{y})$ is the cost of predicting class $\hat{y}$ when the true label is $y$.
Typically, correct decisions incur zero cost ($C(0, 0) = C(1, 1) = 0$), while a False Negative (missing fraud or disease) costs orders of magnitude more than a False Positive (a false alarm):
$$ C(1, 0) \gg C(0, 1) > 0 $$

The conditional risk $\mathcal{R}(\hat{y} \mid \mathbf{x})$ of predicting class $\hat{y} \in \{0, 1\}$ given posterior probability $p = P(y=1 \mid \mathbf{x})$ is:
$$ \mathcal{R}(\hat{y}=1 \mid \mathbf{x}) = (1 - p) C(0, 1) + p \cdot C(1, 1) = (1 - p) C(0, 1) $$
$$ \mathcal{R}(\hat{y}=0 \mid \mathbf{x}) = (1 - p) C(0, 0) + p \cdot C(1, 0) = p \cdot C(1, 0) $$

By Bayes decision theory, the optimal decision minimizes conditional risk: predict $\hat{y} = 1$ if and only if $\mathcal{R}(\hat{y}=1 \mid \mathbf{x}) < \mathcal{R}(\hat{y}=0 \mid \mathbf{x})$:
$$ (1 - p) C(0, 1) < p \cdot C(1, 0) $$
$$ C(0, 1) < p \left( C(1, 0) + C(0, 1) \right) $$
$$ \boxed{p > \tau^* \equiv \frac{C(0, 1)}{C(1, 0) + C(0, 1)}} $$

#### Architectural Implication:
If missing a cancer diagnosis costs $C(1, 0) = \$10,000$ and a false positive biopsy costs $C(0, 1) = \$100$:
$$ \tau^* = \frac{100}{10000 + 100} = \frac{100}{10100} \approx 0.0099 $$
The optimal decision rule classifies any patient with **$P(y=1 \mid \mathbf{x}) > 0.99\%$ as positive**, rather than the standard naive default threshold $\tau = 0.50$!

### 2. Weighted Cross-Entropy Loss
Instead of shifting decision thresholds post-hoc, algorithm-level cost-sensitive learning weights the loss function directly during gradient descent. For binary cross-entropy:
$$ \boxed{\mathcal{L}_{\text{weighted}}(y, \hat{p}) = - \left[ w_1 y \log \hat{p} + w_0 (1 - y) \log (1 - \hat{p}) \right]} $$
In Scikit-Learn's `class_weight='balanced'`, weights are set inversely proportional to class frequencies:
$$ \boxed{w_c = \frac{N}{K \cdot N_c}} $$
where $N$ is the total sample count, $K$ is the number of classes (2), and $N_c$ is the frequency of class $c$. This guarantees that total gradient magnitude contributed by minority samples equals that of majority samples.

### 3. SMOTE: Mathematical Chord Interpolation
Chawla, Bowyer, Hall, and Kegelmeyer (2002) invented the **Synthetic Minority Over-sampling Technique (SMOTE)**:
1. For each minority observation $\mathbf{x}_i \in \mathcal{S}_{\text{min}}$, identify its $k$-nearest neighbors within $\mathcal{S}_{\text{min}}$ using Euclidean distance:
   $$ \mathcal{N}_k(\mathbf{x}_i) = \arg\min_{\mathcal{S} \subset \mathcal{S}_{\text{min}}, |\mathcal{S}|=k} \sum_{\mathbf{z} \in \mathcal{S}} \|\mathbf{x}_i - \mathbf{z}\|_2 $$
2. Depending on the desired oversampling ratio, select a neighbor $\mathbf{x}_{zi} \in \mathcal{N}_k(\mathbf{x}_i)$ at random.
3. Generate a synthetic observation $\mathbf{x}_{\text{new}}$ by convex combination along the linear segment connecting $\mathbf{x}_i$ and $\mathbf{x}_{zi}$:
   $$ \boxed{\mathbf{x}_{\text{new}} = \mathbf{x}_i + \lambda (\mathbf{x}_{zi} - \mathbf{x}_i), \quad \lambda \sim \text{Uniform}(0, 1)} $$

```mermaid
flowchart LR
    subgraph SMOTE_Interpolation ["SMOTE Convex Chord Generation"]
        A["Minority Sample x_i"] --- Line["Linear Chord in R^D<br>lambda ~ Uniform(0, 1)"]
        Line --- B["k-NN Minority Neighbor x_zi"]
        Line -.-> Syn["Generated Synthetic Point:<br>x_new = x_i + lambda * (x_zi - x_i)"]
    end
```

### 4. ADASYN: Adaptive Density Weighting
He, Bai, Garcia, and Li (2008) introduced **ADASYN (Adaptive Synthetic Sampling)** to resolve SMOTE's limitation of generating synthetic points uniformly across all minority instances. ADASYN concentrates synthesis where the minority class is surrounded by majority instances (the classification boundary):
1. For each $\mathbf{x}_i \in \mathcal{S}_{\text{min}}$, find its $k$-nearest neighbors across the **entire dataset** (both majority and minority).
2. Calculate the local majority ratio $r_i$:
   $$ r_i = \frac{\Delta_i}{k} $$
   where $\Delta_i \in \{0, \dots, k\}$ is the count of majority class neighbors surrounding $\mathbf{x}_i$.
3. Normalize $r_i$ into a valid probability distribution:
   $$ \hat{r}_i = \frac{r_i}{\sum_{j=1}^{|\mathcal{S}_{\text{min}}|} r_j} $$
4. Given total synthetic samples $G$ required to achieve balance, the number of synthetic samples allocated to instance $\mathbf{x}_i$ is:
   $$ \boxed{g_i = G \cdot \hat{r}_i} $$
Minority instances surrounded entirely by minority points ($r_i = 0$) receive zero synthetic samples. Minority instances in difficult borderline territory ($r_i \approx 0.7$) receive the highest density of synthetic points!

### 5. Tomek Links: Boundary Cleaning
A **Tomek Link** (Tomek, 1976) is a pair of opposing-class samples $(\mathbf{x}_i, \mathbf{x}_j)$ with $\mathbf{x}_i \in \text{maj}$ and $\mathbf{x}_j \in \text{min}$ such that:
$$ d(\mathbf{x}_i, \mathbf{x}_j) < d(\mathbf{x}_i, \mathbf{x}_k) \quad \forall k \neq j $$
$$ d(\mathbf{x}_i, \mathbf{x}_j) < d(\mathbf{x}_j, \mathbf{x}_k) \quad \forall k \neq i $$
That is, each observation is the other's absolute nearest neighbor. 

Tomek links identify points lying in the overlapping borderline zone or noise points. In **SMOTETomek**, SMOTE is executed first to expand minority representation, followed by identifying and pruning all Tomek Links to create a wide, clear decision boundary margin.

### 6. Mathematical Notation Glossary

| Notation | Formal Range / Space | Architectural Meaning |
| :--- | :--- | :--- |
| $\rho = \frac{N_{\text{maj}}}{N_{\text{min}}}$ | $\rho \gg 1$ | Class imbalance ratio; ratios $> 20$ require cost-sensitive intervention. |
| $C(y, \hat{y})$ | $\mathbb{R}^+$ | Cost incurred by predicting $\hat{y}$ when ground truth is $y$. |
| $\tau^* \in [0, 1]$ | $\frac{C(0, 1)}{C(1, 0) + C(0, 1)}$ | Optimal Bayes decision threshold under asymmetric economic costs. |
| $w_c \in \mathbb{R}^+$ | $\frac{N}{K \cdot N_c}$ | Class balancing loss multiplier in weighted cross-entropy. |
| $\lambda \in [0, 1]$ | $\text{Uniform}(0, 1)$ | Random interpolation scalar along the minority feature chord in SMOTE. |
| $r_i \in [0, 1]$ | $\frac{\Delta_i}{k}$ | Difficulty ratio in ADASYN measuring fraction of majority neighbors. |
| $g_i \in \mathbb{N}$ | $G \cdot \hat{r}_i$ | Number of synthetic samples allocated to minority instance $i$ in ADASYN. |

---

## Algorithmic Mechanics & Computational Workflow

### Step-by-Step Imbalanced Learning Pipeline

```mermaid
flowchart TD
    subgraph DataPartition ["Proper Cross-Validation Separation"]
        Raw["Raw Imbalanced Dataset D"] --> CV["K-Fold Stratified Splitter"]
        CV --> TrainFold["Train Fold (Fold k)"]
        CV --> TestFold["Test Fold (Fold k) - UNTOUCHED"]
    end

    subgraph ResamplingPhase ["Resampling Inside Training Fold Only"]
        TrainFold --> SMOTE_Step["Apply SMOTE / ADASYN Oversampling:<br>Synthesize x_new along k-NN chords"]
        SMOTE_Step --> Cleaning_Step["Apply Tomek Links / ENN Cleaning:<br>Prune overlapping boundary samples"]
        Cleaning_Step --> BalancedTrain["Balanced Augmented Training Set"]
    end

    subgraph ModelInduction ["Model Training & Thresholding"]
        BalancedTrain --> ModelFit["Train Estimator (GBDT / Balanced Random Forest)"]
        ModelFit --> ScoreTest["Score Unseen Test Fold Instances: P(y=1 | x)"]
        ScoreTest --> ThresholdOpt["Evaluate Threshold Sweep tau in [0.01, 0.99]"]
        ThresholdOpt --> CostMin["Select tau* Minimizing Cost Matrix Risk"]
    end
```

### Pure Python/NumPy Implementation: First-Principles SMOTE
The following class implements the foundational SMOTE algorithm in pure NumPy, utilizing pairwise Euclidean distance calculations to extract $k$-nearest minority neighbors and synthesizing new feature vectors along random chords.

```python
import numpy as np

class ScratchSMOTE:
    '''Synthetic Minority Over-sampling Technique implemented in pure NumPy.'''
    def __init__(self, sampling_ratio=1.0, k_neighbors=5, seed=42):
        self.sampling_ratio = sampling_ratio  # Target ratio: N_min_new / N_maj
        self.k_neighbors = k_neighbors
        self.seed = seed

    def fit_resample(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        rng = np.random.default_rng(self.seed)

        # Separate majority and minority samples
        minority_class = 1 if np.sum(y == 1) < np.sum(y == 0) else 0
        majority_class = 1 - minority_class

        X_min = X[y == minority_class]
        X_maj = X[y == majority_class]
        n_min, n_features = X_min.shape
        n_maj = X_maj.shape[0]

        target_min_samples = int(n_maj * self.sampling_ratio)
        n_synthetic_needed = max(0, target_min_samples - n_min)

        if n_synthetic_needed == 0:
            return X, y

        # 1. Compute pairwise distance matrix among minority samples
        diffs = X_min[:, None, :] - X_min[None, :, :]
        dists = np.sum(diffs ** 2, axis=2)
        # Exclude self-distance by filling diagonal with infinity
        np.fill_diagonal(dists, np.inf)

        # 2. Extract k-nearest neighbors for each minority point
        k = min(self.k_neighbors, n_min - 1)
        knn_indices = np.argsort(dists, axis=1)[:, :k]

        # 3. Synthesize points along linear chords
        synthetic_points = np.zeros((n_synthetic_needed, n_features))
        for i in range(n_synthetic_needed):
            # Pick a random minority base index
            base_idx = rng.choice(n_min)
            base_point = X_min[base_idx]

            # Pick a random neighbor from its k-NN pool
            neighbor_idx = rng.choice(knn_indices[base_idx])
            neighbor_point = X_min[neighbor_idx]

            # Linear interpolation: x_new = x_base + lambda * (x_neighbor - x_base)
            lam = rng.uniform(0.0, 1.0)
            synthetic_points[i] = base_point + lam * (neighbor_point - base_point)

        # Combine original data with synthetic samples
        X_resampled = np.vstack([X, synthetic_points])
        y_resampled = np.hstack([y, np.full(n_synthetic_needed, minority_class, dtype=int)])
        return X_resampled, y_resampled
```

---

## Real-World Architecture & Engineering Implementation

### The Catastrophic Antipattern: Resampling Data Leakage
The single most prevalent failure mode in enterprise imbalanced machine learning is **Data Leakage via Pre-Validation Resampling**:

```mermaid
flowchart TD
    subgraph WrongWay ["CRITICAL BUG: Pre-Validation Resampling Leakage"]
        Raw1["Full Raw Dataset (10,000 samples)"] --> SMOTE1["Apply SMOTE to Full Dataset<br>(Synthetic samples span entire space)"]
        SMOTE1 --> Split1["Train / Test Split (80/20)"]
        Split1 --> Train1["Train Set (Contains Synthetic Duplicates)"]
        Split1 --> Test1["Test Set (Contains Neighbor Clones of Train)"]
        Train1 --> Overfit["Model Memorizes Synthetic Clones<br>Reported PR-AUC = 99.8% (Completely Fake!)"]
    end

    subgraph RightWay ["CORRECT: Strict Inside-Fold Resampling"]
        Raw2["Full Raw Dataset"] --> Split2["Train / Test Split (80/20)"]
        Split2 --> Train2["Train Set (Raw Imbalanced)"]
        Split2 --> Test2["Test Set (Real-World Distribution - UNTOUCHED)"]
        Train2 --> SMOTE2["Apply SMOTE to Train Set ONLY"]
        SMOTE2 --> ValidModel["Model Evaluated on Unseen Natural Skew<br>True Production Performance Guaranteed"]
    end
```

If SMOTE is executed on the entire dataset *before* splitting into cross-validation folds:
1. Synthetic points in the test fold are linear interpolations of training points.
2. The test fold no longer reflects the true underlying marginal feature distribution $\mathcal{P}(\mathbf{x})$.
3. Reported test metrics show $99.8\%$ ROC-AUC, but upon deploying to production, the model fails catastrophically because it learned to recognize synthetic artifacts.

**Architectural Rule:** Resampling transforms must be encapsulated inside an **`imblearn.pipeline.Pipeline`**, guaranteeing that synthesis occurs strictly on the training partition of each CV fold.

---

## Comparative Decision Matrix & Trade-Off Analysis

| Remediation Strategy | Implementation Level | Effect on Dataset Size | Risk of Overfitting | Computational Overhead | Robustness to High Dimensionality ($D > 100$) | Best Applied When |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Random Undersampling (RUS)** | Data Level | **Shrinks ($N \to 2 N_{\text{min}}$)** | Very Low | **Negative (Speeds up training)** | High | Massive big data ($N > 10^7$) with redundant majority rows. |
| **SMOTE** | Data Level | Expands ($N \to 2 N_{\text{maj}}$) | Moderate | Moderate ($\mathcal{O}(N_{\text{min}}^2)$ $k$-NN) | Poor (Chord interpolation fails in empty high-dim space) | Continuous tabular data with balanced feature variances. |
| **ADASYN** | Data Level | Expands | Moderate to High | High (Boundary density estimation) | Poor | Complex non-linear decision boundaries with noisy borders. |
| **Cost-Sensitive Class Weights** | Algorithm Level | **Unchanged ($N$)** | Low | **Zero (Scales loss gradients only)** | **Superb** | High-dimensional data ($D > 1000$) where distance metrics break down. |
| **Balanced Random Forest** | Ensemble Level | Unchanged ($N$) | **Minimal** | Fast (Parallel CPU) | Superb | Tabular fraud/risk scoring requiring competitive out-of-the-box accuracy. |
| **Threshold Moving** | Post-Processing | Unchanged ($N$) | Zero | Zero (Evaluates predicted probabilities) | Superb | Explicit business cost matrix available ($C_{\text{FN}}$ vs $C_{\text{FP}}$). |

### Prescriptive Guidelines: When to Use vs. When NOT to Use
- **Use Cost-Sensitive Loss Weights (`class_weight='balanced'`)** as the first-line defense: it requires zero synthetic generation, preserves exact natural sample geometry, and incurs zero additional training latency.
- **Use Balanced Random Forest** when training GBDTs or Random Forests on tabular datasets with moderate to severe skew ($10 \le \rho \le 1000$).
- **Use Threshold Moving** whenever explicit economic loss metrics exist (e.g., fraud cost vs customer friction cost).
- **Do NOT use SMOTE on High-Dimensional Sparse Data (Text / Genomics)**: In $D = 10,000$, Euclidean nearest neighbors are meaningless; linear chords pass through empty, unrealistic feature space, creating garbage synthetic samples. Use class weighting instead.

---

## Failure Modes, Edge Cases & Antipatterns

### Diagnostic & Remediation Playbook

| Failure Mode | Root Cause | Observable Symptom | Detection Method | Mitigation Strategy |
| :--- | :--- | :--- | :--- | :--- |
| **SMOTE Noise Amplification** | Running standard SMOTE when minority class contains extreme outliers or labeling noise. | Synthetic instances populate deep inside majority cluster territory; precision drops to $5\%$. | Visualize 2D projection or inspect $k$-NN class composition around synthetic points. | Switch to **Borderline-SMOTE** or clean synthetic points using **SMOTETomek** or **SMOTEENN**. |
| **Pre-Validation Leakage Trap** | Applying oversampling to the entire dataset before executing cross-validation. | Validation PR-AUC is $99.9\%$, but production deployment drops to $42\%$. | Audit codebase: check if `fit_resample` is called outside Scikit-Learn `Pipeline`. | **Strictly wrap resampling inside `imblearn.pipeline.Pipeline`**. |
| **Uncalibrated Threshold Collapse** | Using threshold moving on uncalibrated models (e.g., raw SVM or uncalibrated boosting). | Optimal threshold calculated from cost formula yields erratic precision/recall swings. | Generate calibration curve (reliability diagram); compute Brier score. | Precede threshold moving with **Isotonic Regression** or **Platt Scaling** (`CalibratedClassifierCV`). |
| **Categorical SMOTE Distance Corruption** | Applying standard Euclidean SMOTE to one-hot encoded categorical columns. | Synthetic records contain fractional dummy variables (e.g., `Gender_M = 0.43`). | Inspect categorical column unique values in augmented dataset. | Use **SMOTE-NC (Nominal & Continuous)**, which uses Hamming distance for categorical features. |
| **Extreme Undersampling Variance** | Discarding $99.9\%$ of majority data in RUS on small datasets ($N_{\text{min}} = 50$). | High variance; test set performance fluctuates by $\pm 30\%$ depending on random seed. | Measure score variance across 10 random seeds. | Switch to an ensemble: **EasyEnsembleClassifier** or **BalancedRandomForest**. |

---

## Senior-Level System Design & Staff Interview Questions

### Scenario 1 (Mathematical Derivation & Proof): Derivation of Optimal Bayes Decision Threshold under Asymmetric Costs
**Question:** Consider a binary classification system predicting loan defaults. Let the cost of an undetected default (False Negative) be $C_{\text{FN}} = \$50,000$. The cost of rejecting a creditworthy applicant (False Positive) is the lost interest revenue $C_{\text{FP}} = \$2,000$. Correct decisions carry zero cost ($C_{\text{TP}} = C_{\text{TN}} = 0$). 
Prove mathematically what predicted default probability threshold $\tau^*$ minimizes expected financial loss.

**Staff-Level Solution:**
1. **Expected Loss Formulation**:
   Let predicted probability of default be $p = P(y=1 \mid \mathbf{x})$.
   The model must choose action $a \in \{0, 1\}$ (where $a=1$ declines the loan, $a=0$ approves the loan).
   The expected financial loss for each action is:
   $$ \mathbb{E}[\text{Loss} \mid a=1, \mathbf{x}] = P(y=0 \mid \mathbf{x}) \cdot C_{\text{FP}} + P(y=1 \mid \mathbf{x}) \cdot C_{\text{TN}} = (1 - p) C_{\text{FP}} $$
   $$ \mathbb{E}[\text{Loss} \mid a=0, \mathbf{x}] = P(y=0 \mid \mathbf{x}) \cdot C_{\text{FN}} + P(y=1 \mid \mathbf{x}) \cdot C_{\text{TP}} = p \cdot C_{\text{FN}} $$
2. **Minimizing Expected Loss (Bayes Risk)**:
   The optimal policy declines the loan ($a = 1$) whenever the expected cost of declining is strictly less than the expected cost of approving:
   $$ \mathbb{E}[\text{Loss} \mid a=1, \mathbf{x}] < \mathbb{E}[\text{Loss} \mid a=0, \mathbf{x}] $$
   $$ (1 - p) C_{\text{FP}} < p \cdot C_{\text{FN}} $$
   $$ C_{\text{FP}} - p C_{\text{FP}} < p C_{\text{FN}} $$
   $$ C_{\text{FP}} < p (C_{\text{FN}} + C_{\text{FP}}) $$
   $$ \boxed{p > \tau^* \equiv \frac{C_{\text{FP}}}{C_{\text{FN}} + C_{\text{FP}}}} $$
3. **Numerical Computation**:
   Substituting the financial figures:
   $$ \tau^* = \frac{2000}{50000 + 2000} = \frac{2000}{52000} = \frac{1}{26} \approx \mathbf{0.03846} \; (3.85\%) $$
   To maximize economic utility, the credit scoring engine must decline any applicant whose estimated default probability exceeds **$3.85\%$**, proving why standard $50\%$ probability thresholds cause catastrophic financial losses in lending.

---

### Scenario 2 (Large-Scale System Architecture): Real-Time High-Throughput Wire Fraud Scoring at 10,000 QPS
**Question:** Design an end-to-end fraud scoring architecture for an international wire transfer network processing $10,000$ transactions per second ($N = 8.6 \times 10^8$ daily). 
The historical fraud rate is $0.02\%$ (1 fraudulent transaction per 5,000 legitimate wires). The business requires a **False Positive Rate below $0.1\%$** while catching at least **$80\%$ of all fraudulent dollars**. Latency SLA is **$< 10\text{ ms}$ p99**. 
Design the training data balancing pipeline, online inference scoring tier, and real-time calibration monitoring system.

```mermaid
flowchart LR
    subgraph DataLake ["Offline Feature Store & Ingestion"]
        TxStream["860M Daily Wires (0.02% Fraud Skew)"] --> S3["Delta Lake / Apache Iceberg Storage"]
        S3 --> Sampler["Stratified Hybrid Sampler:<br>100% Frauds (172k) + 1% Subsampled Legits (8.6M)<br>(Skew reduced from 1:5000 to 1:50)"]
    end

    subgraph TrainingPipeline ["Model Training & Leakage Guard"]
        Sampler --> Pipe["Imbalanced Training Pipeline:<br>Class-Weighted XGBoost + Focal Loss"]
        Pipe --> Calib["Isotonic Probability Calibration<br>(Held-Out Validation Fold)"]
        Calib --> Artifact["Serialized C++ Inference Model + Calibrator"]
    end

    subgraph OnlineServing ["Online Wire Gateway (<10 ms SLA)"]
        WireReq["Wire Auth Request (10,000 QPS)"] --> Redis["In-Memory Redis Cluster (Velocity Features)"]
        Redis --> ScoringPod["Golang Inference Microservice (Compiled GBDT)"]
        Artifact --> ScoringPod
        ScoringPod --> Prob["Calibrated P(Fraud)"]
        Prob --> DynamicGate{"P(Fraud) > Dynamic tau*?"}
        DynamicGate -- No --> Pass["Approve Wire (<3.2 ms p99)"]
        DynamicGate -- Yes --> Escrow["Hold in Risk Escrow / SecOps Alert"]
    end
```

**Staff-Level Solution:**
1. **Training Data Pipeline & Negative Subsampling**:
   - Training on 860M rows daily is computationally wasteful and redundant.
   - Retain **$100\%$ of fraudulent transactions** ($172,000$ events) and downsample legitimate transactions by $100\times$ down to $8.6\text{M}$ rows, reducing imbalance from $1:5000$ down to $1:50$.
   - Apply **prior correction (Bayes odds adjustment)** to recover natural probabilities from downsampled posteriors:
     $$ \text{odds}_{\text{true}} = \text{odds}_{\text{sample}} \times \frac{P_{\text{true}}(y=1)}{P_{\text{sample}}(y=1)} \times \frac{P_{\text{sample}}(y=0)}{P_{\text{true}}(y=0)} $$
2. **Model Training & Loss Function**:
   - Train an XGBoost model using **Focal Loss** $\mathcal{L}(p_t) = -\alpha_t (1 - p_t)^\gamma \log(p_t)$ with $\gamma = 2.0$. Focal loss dynamically down-weights easy legitimate examples, forcing the gradient to focus on hard ambiguous fraud patterns.
   - Wrap training inside `imblearn.pipeline.Pipeline` with 5-fold Stratified cross-validation.
3. **Online Calibration & Dynamic Thresholding**:
   - Calibrate output scores via **Platt Scaling** to ensure $P(\text{fraud})$ represents true Bayesian probabilities.
   - Maintain a real-time sliding window cost optimization that dynamically adjusts $\tau^*$ to guarantee $\text{FPR} \le 0.1\%$ while maximizing dollar recall.
   - Serving via compiled C++ kernels achieves **$3.2\text{ ms}$ p99 inference latency**, well within the $10\text{ ms}$ SLA at 10,000 QPS.

---

### Candidate Evaluation Rubric
- **Junior Response**: Suggests using SMOTE to balance the dataset 50/50. Evaluates using accuracy or ROC-AUC. Does not consider data leakage during cross-validation.
- **Senior Response**: Identifies why PR-AUC is superior to ROC-AUC under class skew. Derives the optimal Bayes threshold formula $\tau^* = C_{\text{FP}} / (C_{\text{FN}} + C_{\text{FP}})$. Explains that SMOTE must be performed strictly inside CV folds.
- **Staff-Level Response**: Derives exact cost-sensitive risk equations and prior odds adjustments for downsampled training data. Explains geometric breakdown of SMOTE in high-dimensional sparse spaces. Designs an end-to-end production architecture with negative downsampling, Focal Loss optimization, Isotonic probability calibration, and sub-10ms serving at 10,000 QPS.

---

## Laboratory Walkthrough & Notebook Companion Guide

The companion notebook `curriculum/deep_dives/notebooks/CS-31_imbalanced_data.ipynb` provides full executable implementations for this topic:

### Key Computational Experiments:
1. **Synthetic Severe Imbalance Dataset**: Generates a 99:1 skewed classification dataset with controlled feature overlap.
2. **First-Principles SMOTE Implementation**: Builds `ScratchSMOTE` in pure NumPy, inspecting synthesized convex feature chords.
3. **The Accuracy Paradox vs. PR-AUC Benchmark**: Trains a naive majority predictor vs. standard classifier vs. SMOTE classifier, illustrating the breakdown of accuracy and ROC-AUC compared to Precision-Recall curves.
4. **Data Leakage Proof**: Implements the incorrect pre-validation SMOTE leakage bug versus proper inside-pipeline resampling, measuring the massive artificial metric inflation.
5. **Cost-Utility Threshold Optimization**: Sweeps decision thresholds $\tau \in [0.01, 0.99]$ against an asymmetric cost matrix, identifying the exact operating threshold that minimizes financial loss.
