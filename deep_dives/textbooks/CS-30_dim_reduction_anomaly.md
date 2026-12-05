# CS-30: Dimensionality Reduction & Anomaly Detection — Spectral Manifolds, Random Partitions & Outlier Geometry

> **Formal Title:** Latent Manifold Projection and Anomaly Scoring: SVD, t-SNE/UMAP Embeddings, and Isolation Forests  
> **Domain Phase:** Phase 4: Classical Machine Learning & XAI  
> **Target Audience:** Staff ML Engineers, Quantitative Researchers, and Security Intelligence Specialists  
> **Estimated Reading Time:** 48 minutes  
> **Companion Notebook:** `curriculum/deep_dives/notebooks/CS-30_dim_reduction_anomaly.ipynb`  

---

## Executive Summary & High-Level Architecture

### The ELI5 Mental Model
Imagine you are inspecting thousands of identical glass marbles coming off a factory conveyor belt. 

Occasionally, a defective marble rolls by that contains an internal air bubble, or an alien cube of scrap metal falls onto the belt. How do you spot the oddities when you cannot program every possible defect in advance?
1. **The Shadow Projection (PCA)**: You shine a bright spotlight on the marbles and look at their shadows on the wall. If thousands of marbles are arranged along a flat tilted plank, their 3D coordinates can be captured almost perfectly by their 2D shadows (**Principal Components**). Any marble whose shadow deviates wildly from the plank is suspicious.
2. **The Manifold Map (t-SNE / UMAP)**: When data lives on a curved, crumpled sheet of paper, a flat shadow tears the relationships apart. Non-linear manifold learning gently uncrumples the sheet, preserving which points are close neighbors.
3. **The Isolation Maze (Isolation Forest)**: To catch an alien cube among spherical marbles, you start slicing the conveyor belt with random cardboard dividers. Because standard marbles are densely packed together, it takes dozens of random cuts to isolate a single normal marble. But the isolated cube sitting off in the corner gets completely separated from everything else after just **two or three cuts**. The fewer cuts required to isolate a point, the more anomalous it is!

This is **Dimensionality Reduction & Anomaly Detection**: extracting the low-dimensional latent manifold where normal data concentrates, and quantifying geometric or topological divergence to catch rare, unlabelled anomalies.

### The 30,000-Foot System Perspective
Real-world high-dimensional datasets suffer from the **Curse of Dimensionality** (Bellman, 1957): as feature count $D$ expands, volume grows exponentially, points become equidistant, and metric-based algorithms degrade. Dimensionality reduction compresses inputs $\mathbf{X} \in \mathbb{R}^{N \times D}$ into $\mathbf{Z} \in \mathbb{R}^{N \times d}$ ($d \ll D$), preserving either maximal variance (PCA via SVD) or local topological neighbor probabilities (t-SNE / UMAP).

Simultaneously, **Anomaly Detection** solves the unsupervised identification of rare observations $\mathbf{x} \in \mathcal{X}$ that differ significantly from the nominal data generating distribution $\mathcal{P}_{\text{nominal}}$. Unlike classification, anomalies lack consistent labels and exhibit extreme class rarity ($< 0.1\%$).

Modern architectures combine both paradigms:
1. **Linear Spectral Compression (PCA)**: Decomposes sample covariance via Singular Value Decomposition: $\mathbf{X} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^T$.
2. **Probabilistic Neighbor Manifolds (t-SNE / UMAP)**: Preserves local affine geodesic metrics via Student-t and fuzzy simplicial graph representations.
3. **Partition Isolation (Isolation Forest)**: Exploits anomaly sparsity via recursive random axis-aligned bisections, quantifying anomaly score through expected tree path length $\mathbb{E}[h(\mathbf{x})]$.
4. **Local Density Divergence (LOF)**: Measures density contrast relative to $k$-nearest neighbors via Local Reachability Density.

```mermaid
flowchart TD
    subgraph RawData ["High-Dimensional Input Space"]
        X["Input Data Matrix: X in R^{N x D}<br>(Sparse, Multicollinear, Noise)"]
    end

    subgraph ReductionEngine ["Dimensionality Reduction Paradigms"]
        LinearPCA["Linear Projection: PCA / SVD<br>X = U Sigma V^T<br>Max Variance, Orthogonal Axes"]
        NonLinearManifold["Non-Linear Manifold: t-SNE / UMAP<br>Local Neighborhood Graph Embedding<br>KL-Divergence / Fuzzy Simplicial Complex"]
    end

    subgraph AnomalyEngine ["Anomaly Detection Paradigms"]
        IsoForest["Tree-Based Isolation: Isolation Forest<br>Recursive Random Splitting<br>Anomaly Score s(x, n) = 2^{-E[h(x)] / c(n)}"]
        DensityLOF["Density Ratio: Local Outlier Factor (LOF)<br>Local Reachability Density (LRD) vs Neighbors"]
        BoundaryOCSVM["Kernel Margin: One-Class SVM<br>Max-margin hyperplane separating data from origin"]
        Reconstruct["Reconstruction Error: PCA Residuals / Autoencoders<br>Anomaly Score = ||x - x_hat||^2"]
    end

    subgraph OperationalTier ["Production Serving & Threat Scoring"]
        LowDim["Low-Dimensional Embeddings: Z in R^{N x d}<br>(Visualization, Denoising, Preprocessing)"]
        ScoredAlerts["Anomaly Alert Priority Queue<br>(Fraud Scoring, Intrusion Alarms, Hardware Failure)"]
    end

    X --> LinearPCA & NonLinearManifold
    X --> IsoForest & DensityLOF & BoundaryOCSVM & Reconstruct
    LinearPCA & NonLinearManifold --> LowDim
    IsoForest & DensityLOF & BoundaryOCSVM & Reconstruct --> ScoredAlerts
```

---

## Motivation & First-Principles Intuition

### The Curse of Dimensionality & Space Emptiness
In high-dimensional Euclidean space $\mathbb{R}^D$, human geometric intuition fails completely:
1. **Volume Concentration**: The volume of a $D$-dimensional hypersphere of radius $r$ relative to a bounding hypercube of side length $2r$ is:
   $$ \frac{\text{Vol}(\mathcal{S}^D)}{\text{Vol}(\mathcal{C}^D)} = \frac{\pi^{D/2}}{2^D \Gamma\left(\frac{D}{2} + 1\right)} \xrightarrow{D \to \infty} 0 $$
   In 50 dimensions, the volume of the sphere is less than $0.000001\%$ of the cube! Data points live exclusively in the extreme corners of the space.
2. **Distance Concentration**: The ratio of the distance to the nearest neighbor versus the farthest neighbor converges to 1:
   $$ \lim_{D \to \infty} \frac{d_{\max} - d_{\min}}{d_{\min}} = 0 $$
   Euclidean distance loses discrimination; every pair of points becomes approximately equidistant.

### The Breakthrough: Before vs. After
The table below illustrates how modern dimensionality reduction and anomaly detection techniques overcome Euclidean breakdown.

| Capability / Method | Univariate $Z$-Score / IQR | Classical PCA (Pearson 1901) | t-SNE (van der Maaten 2008) | UMAP (McInnes 2018) | Isolation Forest (Liu 2008) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Relationship Model** | Independent 1D columns. | Linear global orthogonal projections. | Non-linear local probabilistic neighbors. | Non-linear fuzzy simplicial topological complexes. | **Recursive axis-aligned random cuts**. |
| **Distance Metric** | 1D Standard deviations. | Global Euclidean variance. | Student-$t$ heavy-tailed probabilities. | Local adaptive Riemannian geodesic metric. | Tree depth / Path length $h(\mathbf{x})$. |
| **Computational Scaling** | $\mathcal{O}(N \cdot D)$ (Ultra-fast). | $\mathcal{O}(N \cdot D^2 + D^3)$ via SVD. | $\mathcal{O}(N^2)$ (or $\mathcal{O}(N \log N)$ Barnes-Hut). | $\mathcal{O}(N \log N)$ via Nearest Neighbor Descent. | **$\mathcal{O}(B \cdot \psi \log \psi)$** (Sub-linear in $N$). |
| **Out-of-Sample Transform** | Instantaneous. | Instantaneous ($\mathbf{X}\mathbf{V}_k$). | Unavailable (Requires retraining). | Fast projection via learned fuzzy simplicial metric. | Instantaneous tree traversal $\mathcal{O}(B \cdot \text{Depth})$. |
| **Anomaly Scoring Mechanism** | Column-wise thresholding. | Reconstruction error $\|\mathbf{x} - \hat{\mathbf{x}}\|^2$. | Visual cluster separation only. | Visual cluster separation only. | **Normalized path length $s(\mathbf{x}, n) \in [0, 1]$**. |

---

## First-Principles Mathematical Formulation

### 1. Principal Component Analysis (PCA): Maximal Variance Derivation
Let $\mathbf{X} \in \mathbb{R}^{N \times D}$ be a centered data matrix ($\frac{1}{N}\sum_{i=1}^N \mathbf{x}_i = \mathbf{0}$). We seek a unit direction vector $\mathbf{v}_1 \in \mathbb{R}^D$ ($\|\mathbf{v}_1\|_2 = 1$) such that the variance of the projected data $\mathbf{z}_1 = \mathbf{X}\mathbf{v}_1$ is maximized:
$$ \text{Var}(\mathbf{z}_1) = \frac{1}{N-1} \mathbf{z}_1^T \mathbf{z}_1 = \frac{1}{N-1} \mathbf{v}_1^T \mathbf{X}^T \mathbf{X} \mathbf{v}_1 = \mathbf{v}_1^T \mathbf{C} \mathbf{v}_1 $$
where $\mathbf{C} = \frac{1}{N-1}\mathbf{X}^T\mathbf{X} \in \mathbb{R}^{D \times D}$ is the sample covariance matrix.

Formulating the optimization problem using a Lagrange multiplier $\lambda_1$:
$$ \mathcal{L}(\mathbf{v}_1, \lambda_1) = \mathbf{v}_1^T \mathbf{C} \mathbf{v}_1 - \lambda_1 (\mathbf{v}_1^T \mathbf{v}_1 - 1) $$
Taking the gradient with respect to $\mathbf{v}_1$ and setting it to zero:
$$ \nabla_{\mathbf{v}_1} \mathcal{L} = 2 \mathbf{C} \mathbf{v}_1 - 2 \lambda_1 \mathbf{v}_1 = \mathbf{0} \implies \boxed{\mathbf{C} \mathbf{v}_1 = \lambda_1 \mathbf{v}_1} $$

The optimal projection vector $\mathbf{v}_1$ is the **eigenvector** of covariance matrix $\mathbf{C}$ corresponding to the largest eigenvalue $\lambda_1$. The variance of the first principal component is exactly $\lambda_1$:
$$ \text{Var}(\mathbf{X}\mathbf{v}_1) = \mathbf{v}_1^T \mathbf{C} \mathbf{v}_1 = \mathbf{v}_1^T (\lambda_1 \mathbf{v}_1) = \lambda_1 \|\mathbf{v}_1\|_2^2 = \lambda_1 $$

#### Singular Value Decomposition (SVD) Connection:
In production, materializing $\mathbf{C} = \frac{1}{N-1}\mathbf{X}^T\mathbf{X}$ is numerically unstable and memory-prohibitive when $D$ is large. We apply thin SVD directly to centered matrix $\mathbf{X}$:
$$ \mathbf{X} = \mathbf{U} \boldsymbol{\Sigma} \mathbf{V}^T $$
where $\mathbf{U} \in \mathbb{R}^{N \times D}$ and $\mathbf{V} \in \mathbb{R}^{D \times D}$ have orthonormal columns, and $\boldsymbol{\Sigma} = \text{diag}(\sigma_1, \dots, \sigma_D)$ contains singular values.
The covariance matrix becomes:
$$ \mathbf{C} = \frac{1}{N-1} \mathbf{X}^T \mathbf{X} = \frac{1}{N-1} \mathbf{V} \boldsymbol{\Sigma} \mathbf{U}^T \mathbf{U} \boldsymbol{\Sigma} \mathbf{V}^T = \mathbf{V} \left( \frac{\boldsymbol{\Sigma}^2}{N-1} \right) \mathbf{V}^T $$
Therefore, the right singular vectors $\mathbf{V}$ are the exact principal component axes, and the eigenvalues are $\lambda_k = \frac{\sigma_k^2}{N-1}$. The low-dimensional projection is:
$$ \boxed{\mathbf{Z}_d = \mathbf{X} \mathbf{V}_d = \mathbf{U}_d \boldsymbol{\Sigma}_d} $$

### 2. t-SNE: Perplexity & Student-t Heavy-Tailed Solution
t-Distributed Stochastic Neighbor Embedding converts Euclidean distances into conditional probabilities representing neighbor similarities.

In high-dimensional space, the probability that point $\mathbf{x}_i$ picks $\mathbf{x}_j$ as its neighbor is Gaussian:
$$ p_{j|i} = \frac{\exp\left( -\|\mathbf{x}_i - \mathbf{x}_j\|^2 / 2\sigma_i^2 \right)}{\sum_{k \neq i} \exp\left( -\|\mathbf{x}_i - \mathbf{x}_k\|^2 / 2\sigma_i^2 \right)}, \quad p_{ii} = 0 $$
The bandwidth $\sigma_i$ is determined by setting the Shannon entropy of $P_i$ to match user-defined **Perplexity**:
$$ \text{Perp}(P_i) = 2^{H(P_i)} = 2^{-\sum_j p_{j|i} \log_2 p_{j|i}} $$
Symmetric probabilities are defined as $p_{ij} = \frac{p_{j|i} + p_{i|j}}{2N}$.

In low-dimensional embedding space $\mathbf{y}_i, \mathbf{y}_j \in \mathbb{R}^2$, using a Gaussian distribution causes the **Crowding Problem** (the volume of 2D space is too small to accommodate intermediate distances). van der Maaten & Hinton solved this by adopting the heavy-tailed **Student-t distribution (1 degree of freedom / Cauchy)**:
$$ \boxed{q_{ij} = \frac{\left( 1 + \|\mathbf{y}_i - \mathbf{y}_j\|^2 \right)^{-1}}{\sum_{k} \sum_{l \neq k} \left( 1 + \|\mathbf{y}_k - \mathbf{y}_l\|^2 \right)^{-1}}, \quad q_{ii} = 0} $$

The objective function minimizes the Kullback-Leibler (KL) divergence between $P$ and $Q$:
$$ \mathcal{L}_{\text{t-SNE}} = \text{KL}(P \parallel Q) = \sum_{i \neq j} p_{ij} \log \frac{p_{ij}}{q_{ij}} $$
The heavy tails of the Student-t distribution allow distant clusters to separate cleanly without compressing into a dense ball.

### 3. Isolation Forest: Path Length & Anomaly Score Derivation
Fei Tony Liu, Kai Ming Ting, and Zhi-Hua Zhou (2008) introduced Isolation Forest based on two fundamental observations:
1. Anomalies are **few in number**.
2. Anomalies have **attribute values functionally different from nominal points**.

In an Isolation Tree (iTree), data is recursively partitioned using random axis-aligned splits: choose a random feature $q$ and a random split threshold $p \in [\min(X_{\cdot, q}), \max(X_{\cdot, q})]$. 

Because an iTree has an equivalent structure to a **Binary Search Tree (BST)**, the average path length of an unsuccessful search in a BST constructed over $n$ instances provides the exact theoretical normalization constant:
$$ \boxed{c(n) = 2 \left( \ln(n - 1) + \gamma_{\text{Euler}} \right) - \frac{2(n - 1)}{n}} $$
where $\gamma_{\text{Euler}} \approx 0.5772156649$ is the Euler-Mascheroni constant.

Given an ensemble of $B$ isolation trees, let $h(\mathbf{x})$ be the path length (number of edges traversed from root to terminal leaf) for instance $\mathbf{x}$. The **Anomaly Score** $s(\mathbf{x}, n)$ is:
$$ \boxed{s(\mathbf{x}, n) = 2^{-\frac{\mathbb{E}[h(\mathbf{x})]}{c(n)}}} $$

#### Asymptotic Scoring Thresholds:
- If $\mathbb{E}[h(\mathbf{x})] \to 0$: $s \to 2^0 = 1.0 \implies$ **Definite Anomaly** (isolated near the root).
- If $\mathbb{E}[h(\mathbf{x})] \to c(n)$: $s \to 2^{-1} = 0.5 \implies$ **Normal Nominal Point** (exhibits average BST search depth).
- If $\mathbb{E}[h(\mathbf{x})] \to n - 1$: $s \to 2^{-\frac{n-1}{c(n)}} \to 0.0 \implies$ **Ultra-Dense Core Point**.

### 4. Local Outlier Factor (LOF) Formulations
Breunig et al. (2000) defined anomaly scoring based on relative spatial density:
1. **$k$-distance of $p$**: Distance $d(p, o)$ between $p$ and its $k$-th nearest neighbor $o$.
2. **Reachability Distance**:
   $$ \text{reach-dist}_k(p, o) = \max\{ k\text{-distance}(o), \; d(p, o) \} $$
3. **Local Reachability Density (LRD)**:
   $$ \text{lrd}_k(p) = \frac{|N_k(p)|}{\sum_{o \in N_k(p)} \text{reach-dist}_k(p, o)} $$
4. **Local Outlier Factor (LOF)**:
   $$ \boxed{\text{LOF}_k(p) = \frac{\sum_{o \in N_k(p)} \frac{\text{lrd}_k(o)}{\text{lrd}_k(p)}}{|N_k(p)|}} $$
- $\text{LOF} \approx 1.0$: Point has density comparable to its neighbors (nominal inlier).
- $\text{LOF} > 1.5$: Point has significantly lower density than its neighbors (local anomaly).

### 5. Mathematical Notation Glossary

| Notation | Mathematical Definition | Concrete System Meaning |
| :--- | :--- | :--- |
| $\mathbf{X} \in \mathbb{R}^{N \times D}$ | Centered input feature matrix | $N$ multi-dimensional observations across $D$ raw dimensions. |
| $\mathbf{V}_d \in \mathbb{R}^{D \times d}$ | Top $d$ right singular vectors | Projection matrix spanning the subspace of maximum variance. |
| $\lambda_k = \frac{\sigma_k^2}{N-1}$ | Eigenvalue of covariance matrix | Amount of total variance explained by the $k$-th principal component. |
| $p_{ij}, q_{ij}$ | High- and low-dim probabilities | Joint neighbor probabilities in t-SNE embedding space. |
| $h(\mathbf{x}) \in \mathbb{N}$ | Tree path traversal depth | Number of edges required to isolate sample $\mathbf{x}$ in an iTree. |
| $c(n) \in \mathbb{R}^+$ | $2(\ln(n-1) + \gamma) - \frac{2(n-1)}{n}$ | Average path length of unsuccessful search in a BST of size $n$. |
| $s(\mathbf{x}, n) \in [0, 1]$ | $2^{-\mathbb{E}[h(\mathbf{x})]/c(n)}$ | Isolation Forest anomaly score; values $> 0.6$ flag strong anomalies. |

---

## Algorithmic Mechanics & Computational Workflow

### Step-by-Step Isolation Forest Construction

```mermaid
flowchart TD
    subgraph ForestBuild ["Isolation Forest Induction (b = 1 .. B)"]
        D["Training Matrix X (N samples)"] --> Subsample["Subsample psi instances uniformly without replacement<br>(Default psi = 256)"]
        Subsample --> NodeInit["Create Root Node"]
        NodeInit --> SplitCheck{"Node depth < max_depth (log2 psi)<br>and node sample size > 1?"}
        SplitCheck -- Yes --> RandFeat["Pick random feature q in {1..D}"]
        RandFeat --> RandThresh["Pick split threshold p ~ Uniform(min(X_q), max(X_q))"]
        RandThresh --> Partition["Split into left (X_q < p) and right (X_q >= p)"]
        Partition --> NodeInit
        SplitCheck -- No --> LeafNode["Terminal Leaf: record sample size e"]
    end

    subgraph ForestScoring ["Inference & Scoring Engine"]
        Query["Query Sample x"] --> Traverse["Traverse x down all B iTrees"]
        Traverse --> PathCalc["h_b(x) = depth + c(e) if terminated in multi-sample leaf"]
        PathCalc --> MeanDepth["Compute Expected Depth E[h(x)] = (1/B) sum h_b(x)"]
        MeanDepth --> FinalScore["Compute Anomaly Score s(x, n) = 2^{-E[h(x)] / c(n)}"]
        FinalScore --> Flag{"s(x, n) > Threshold (e.g. 0.6)?"}
        Flag -- Yes --> Alert["Anomaly Alert Flagged"]
        Flag -- No --> Pass["Nominal Inlier Passed"]
    end
```

### Pure Python/NumPy Implementation: First-Principles Isolation Forest
The following complete class implements an Isolation Tree and Forest in pure NumPy, featuring recursive random cuts, BST path length compensation, and anomaly score computation.

```python
import numpy as np

def c_factor(n):
    '''Average path length of unsuccessful search in a Binary Search Tree.'''
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    euler_mascheroni = 0.5772156649
    return 2.0 * (np.log(n - 1) + euler_mascheroni) - (2.0 * (n - 1) / n)

class ScratchIsolationTree:
    def __init__(self, depth=0, max_depth=8):
        self.depth = depth
        self.max_depth = max_depth
        self.split_feat = None
        self.split_val = None
        self.left = None
        self.right = None
        self.size = 0

    def fit(self, X, rng):
        self.size = X.shape[0]
        if self.depth >= self.max_depth or self.size <= 1:
            return self

        n_features = X.shape[1]
        self.split_feat = rng.choice(n_features)
        feat_min = np.min(X[:, self.split_feat])
        feat_max = np.max(X[:, self.split_feat])

        if feat_min == feat_max:
            return self

        self.split_val = rng.uniform(feat_min, feat_max)
        left_mask = X[:, self.split_feat] < self.split_val
        right_mask = ~left_mask

        self.left = ScratchIsolationTree(self.depth + 1, self.max_depth)
        self.right = ScratchIsolationTree(self.depth + 1, self.max_depth)
        self.left.fit(X[left_mask], rng)
        self.right.fit(X[right_mask], rng)
        return self

    def path_length(self, x):
        if self.split_feat is None or self.left is None:
            return self.depth + c_factor(self.size)
        if x[self.split_feat] < self.split_val:
            return self.left.path_length(x)
        return self.right.path_length(x)


class ScratchIsolationForest:
    '''Vectorized Isolation Forest implemented from first principles in NumPy.'''
    def __init__(self, n_estimators=100, max_samples=256, seed=42):
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.seed = seed
        self.trees = []
        self.c_n = 0.0

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        n_samples = X.shape[0]
        psi = min(self.max_samples, n_samples)
        max_depth = int(np.ceil(np.log2(max(psi, 2))))
        self.c_n = c_factor(psi)
        rng = np.random.default_rng(self.seed)

        self.trees = []
        for _ in range(self.n_estimators):
            subsample_idx = rng.choice(n_samples, size=psi, replace=False)
            tree = ScratchIsolationTree(depth=0, max_depth=max_depth)
            tree.fit(X[subsample_idx], rng)
            self.trees.append(tree)
        return self

    def compute_anomaly_score(self, X):
        X = np.asarray(X, dtype=float)
        depths = np.zeros((self.n_estimators, X.shape[0]))
        for b, tree in enumerate(self.trees):
            depths[b] = [tree.path_length(x) for x in X]

        mean_depth = np.mean(depths, axis=0)
        # Anomaly score: s = 2^(-E[h(x)] / c(psi))
        scores = 2.0 ** (-mean_depth / self.c_n)
        return scores
```

---

## Real-World Architecture & Engineering Implementation

### The Subsampling Advantage in Isolation Forest
A naive intuition suggests training trees on the entire dataset ($N = 1,000,000$). However, Liu et al. proved that **subsampling to $\psi = 256$ samples per tree is fundamentally superior**:
1. **Swamping Mitigation**: In massive datasets, normal instances cluster so densely around anomalies that the separation between normal and anomalous points becomes blurred. Subsampling isolates anomalies from the dense core.
2. **Masking Elimination**: When multiple anomalies cluster together, they mask one another by creating artificial local density. Subsampling separates them into different tree draws.
3. **Sub-Linear Compute Complexity**: Training 100 trees of size $\psi = 256$ requires $\mathcal{O}(100 \times 256 \times 8) \approx 2 \times 10^5$ operations, completing in **under 50 milliseconds** even when $N = 10,000,000$!

```mermaid
flowchart LR
    subgraph FullDataset ["Full Dataset (N = 10,000,000)"]
        Dense["Dense Normal Cluster"]
        ClusterAnomaly["Cluster of 10 Anomalies (Masking Trap)"]
    end

    subgraph SubsampleDraw ["Subsample Draw (psi = 256)"]
        SparseNormal["Sparse Representation of Normals"]
        IsolatedAnomaly["Single Anomaly Isolated (Masking Destroyed)"]
    end

    FullDataset -->|Uniform Draw without replacement| SubsampleDraw
    SubsampleDraw --> FastTree["iTree Construction: Depth <= 8 (Instantaneous Fit)"]
```

### PCA Reconstruction Residuals for Structural Fault Detection
In industrial telemetry (turbines, server clusters), PCA operates as an anomaly detector via **Reconstruction Error**:
1. Center test instance: $\tilde{\mathbf{x}} = \mathbf{x} - \boldsymbol{\mu}$.
2. Project to $d$-dimensional principal subspace: $\mathbf{z} = \tilde{\mathbf{x}} \mathbf{V}_d$.
3. Reconstruct full $D$-dimensional coordinates: $\hat{\mathbf{x}} = \mathbf{z} \mathbf{V}_d^T + \boldsymbol{\mu}$.
4. Compute squared reconstruction error (Residual Sum of Squares):
   $$ \boxed{\text{SPE}(\mathbf{x}) = \|\mathbf{x} - \hat{\mathbf{x}}\|_2^2 = \sum_{j=d+1}^D (\mathbf{v}_j^T \tilde{\mathbf{x}})^2} $$
Any observation that violates the learned correlation structure among sensors causes a massive spike in $\text{SPE}$, alerting engineers to structural hardware degradation.

---

## Comparative Decision Matrix & Trade-Off Analysis

| Algorithm | Computational Complexity | Memory Footprint | Primary Purpose | High-Dim Scaling ($D > 10^3$) | Out-of-Sample Transform | Output Type |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **PCA (Truncated SVD)** | $\mathcal{O}(N \cdot D \cdot d)$ | $\mathcal{O}(D \cdot d)$ (Minimal) | Global Linear Compression | **Superb** (Arpack / Randomized SVD) | **Yes** ($\mathbf{X}\mathbf{V}_d$) | Continuous coordinates |
| **t-SNE** | $\mathcal{O}(N^2)$ or $\mathcal{O}(N \log N)$ | $\mathcal{O}(N)$ | Non-linear 2D/3D Visualization | Poor (Must pre-reduce with PCA to $D=50$) | No (Transductive embedding) | 2D/3D Visual coordinates |
| **UMAP** | $\mathcal{O}(N \log N)$ | $\mathcal{O}(N \cdot k)$ | Manifold Compression & Viz | Good (via ANN descent) | **Yes** (Fuzzy simplicial projection) | Continuous coordinates |
| **Isolation Forest** | $\mathcal{O}(B \cdot \psi \log \psi)$ | $\mathcal{O}(B \cdot \psi)$ (Minimal) | Tabular Point Anomaly Scoring | Moderate (Subsamples features) | **Yes** (Fast tree traversal) | Anomaly score $\in [0, 1]$ |
| **Local Outlier Factor (LOF)** | $\mathcal{O}(N^2)$ (Brute-force) | $\mathcal{O}(N \cdot k)$ | Local Density Anomaly Scoring | Catastrophic without spatial trees | Partial (`novelty=True`) | Density ratio score |
| **One-Class SVM** | $\mathcal{O}(N^2 D)$ to $\mathcal{O}(N^3)$ | $\mathcal{O}(N_{\text{sv}} D)$ | High-Dimensional Envelopes | Good with Linear kernel | **Yes** ($\mathbf{w}^T \phi(\mathbf{x}) + b$) | Margin distance |

### Prescriptive Guidelines: When to Use vs. When NOT to Use
- **Use PCA when**: You have wide tabular data ($D = 500$), strong multicollinearity among sensors or financial instruments, and require fast, linear, invertible dimensionality reduction.
- **Use UMAP instead of t-SNE when**: You need to compress non-linear manifolds into $d \in [5, 20]$ for downstream clustering, preserve global structure alongside local neighbors, and require out-of-sample projection on new test points.
- **Use Isolation Forest when**: You need an ultra-fast, robust, unlabelled anomaly scoring engine for tabular data that handles arbitrary feature distributions without requiring distance normalization.
- **Do NOT use t-SNE for Feature Engineering**: t-SNE does not preserve global pairwise distances or density scale; distances between distant clusters in t-SNE space are arbitrary and cannot be used as features for downstream linear models.

---

## Failure Modes, Edge Cases & Antipatterns

### Diagnostic & Remediation Matrix

| Failure Mode | Root Cause | Observable Symptom | Detection Method | Mitigation Strategy |
| :--- | :--- | :--- | :--- | :--- |
| **PCA Unscaled Variance Distortion** | Running PCA on raw features with disparate units (e.g. Revenue in millions vs Age in years). | PC1 aligns 99.9% with Revenue; all other informative features discarded. | Inspect PCA singular values; check if singular value 1 accounts for $>98\%$ variance. | **Always precede PCA with `StandardScaler()`**. |
| **t-SNE Perplexity Misinterpretation** | Setting perplexity too small ($\text{Perp} = 2$) or too large ($\text{Perp} = 500$). | Fragmented artificial micro-clusters appear (small Perp) or clusters merge into a ball (large Perp). | Sweep perplexity across $\text{Perp} \in [10, 50]$; verify cluster stability. | Keep perplexity proportional to expected cluster size ($\approx N / 50$). |
| **Isolation Forest Axis-Aligned Ghost Split** | True anomalies lie along a diagonal correlation line ($\mathbf{x}_1 + \mathbf{x}_2 = c$). | Axis-aligned splits require many cuts to isolate diagonal points; anomaly score false negative. | Plot 2D scatter of scores; observe low anomaly scores along diagonal tails. | Use **Extended Isolation Forest (EIF)**, which selects random hyperplanes with arbitrary slopes. |
| **Swamping via Giant Subsample Size** | Setting `max_samples=N` ($N = 100,000$) in Isolation Forest. | Training latency jumps $1000\times$; anomaly scores degrade due to dense clutter. | Benchmark scoring ROC-AUC against sample size $\psi$. | **Enforce `max_samples=256`** regardless of total dataset size $N$. |
| **High-Dimensional LOF Collapse** | Running LOF in $D > 100$ without reduction; distance concentration flattens reachability density. | All data points receive identical $\text{LOF} \approx 1.0$; zero anomalies flagged. | Compute ratio of $\max \text{LRD} / \min \text{LRD}$; check if ratio approaches 1.0. | Project data to $d = 15$ using PCA or Autoencoders before computing LOF. |

---

## Senior-Level System Design & Staff Interview Questions

### Scenario 1 (Mathematical Theory & Proof): Derivation of PCA as Minimal Reconstruction Error
**Question:** Prove mathematically that finding the orthogonal projection subspace that **maximizes variance** is equivalent to finding the subspace that **minimizes the reconstruction error** (mean squared distance between original points and their low-dimensional projections).

**Staff-Level Mathematical Solution:**
1. **Geometric Projection Decomposition**:
   Let centered observation $\mathbf{x}_i \in \mathbb{R}^D$ be projected onto an orthonormal basis $\mathbf{V} = [\mathbf{v}_1, \dots, \mathbf{v}_D] \in \mathbb{R}^{D \times D}$.
   Because $\mathbf{V}$ forms a complete orthonormal basis of $\mathbb{R}^D$, $\mathbf{V}\mathbf{V}^T = \mathbf{I}$, and $\mathbf{x}_i$ can be written exactly as:
   $$ \mathbf{x}_i = \sum_{j=1}^D (\mathbf{x}_i^T \mathbf{v}_j) \mathbf{v}_j $$
2. **Reconstruction onto $d < D$ Dimensions**:
   Let the truncated reconstruction using the first $d$ basis vectors be:
   $$ \hat{\mathbf{x}}_i = \sum_{j=1}^d (\mathbf{x}_i^T \mathbf{v}_j) \mathbf{v}_j $$
   The reconstruction error vector is the residual lying in the orthogonal complement space:
   $$ \mathbf{x}_i - \hat{\mathbf{x}}_i = \sum_{j=d+1}^D (\mathbf{x}_i^T \mathbf{v}_j) \mathbf{v}_j $$
3. **Squaring the Euclidean Norm**:
   By the Pythagorean theorem (orthonormality of $\mathbf{v}_j$ where $\mathbf{v}_j^T \mathbf{v}_k = \delta_{jk}$):
   $$ \|\mathbf{x}_i - \hat{\mathbf{x}}_i\|_2^2 = \sum_{j=d+1}^D (\mathbf{x}_i^T \mathbf{v}_j)^2 $$
   The total squared norm of the original point is:
   $$ \|\mathbf{x}_i\|_2^2 = \sum_{j=1}^d (\mathbf{x}_i^T \mathbf{v}_j)^2 + \sum_{j=d+1}^D (\mathbf{x}_i^T \mathbf{v}_j)^2 = \|\hat{\mathbf{x}}_i\|_2^2 + \|\mathbf{x}_i - \hat{\mathbf{x}}_i\|_2^2 $$
4. **Summing Over All $N$ Data Points**:
   Summing across the entire dataset and dividing by $N-1$:
   $$ \frac{1}{N-1}\sum_{i=1}^N \|\mathbf{x}_i\|_2^2 = \frac{1}{N-1}\sum_{i=1}^N \|\hat{\mathbf{x}}_i\|_2^2 + \frac{1}{N-1}\sum_{i=1}^N \|\mathbf{x}_i - \hat{\mathbf{x}}_i\|_2^2 $$
   $$ \text{Total Variance} = \text{Projected Variance in } \mathbb{R}^d + \text{Mean Squared Reconstruction Error} $$
5. **Conclusion**:
   Because the left side $\frac{1}{N-1}\sum \|\mathbf{x}_i\|_2^2 = \text{Tr}(\mathbf{C})$ is a fixed constant independent of the choice of basis vectors $\mathbf{v}_j$:
   $$ \boxed{\min_{\mathbf{V}_d} \frac{1}{N-1}\sum_{i=1}^N \|\mathbf{x}_i - \hat{\mathbf{x}}_i\|_2^2 \iff \max_{\mathbf{V}_d} \frac{1}{N-1}\sum_{i=1}^N \|\hat{\mathbf{x}}_i\|_2^2} $$
   Minimizing reconstruction error is **strictly equivalent** to maximizing projected variance.

---

### Scenario 2 (Large-Scale System Architecture): Real-Time Credit Card Fraud Gateway at 20,000 QPS
**Question:** Design an unsupervised real-time anomaly detection engine inspecting $20,000$ payment transactions per second under a strict **$4\text{ ms}$ p99 latency SLA**. 
Historical fraud labels are unavailable for the first 30 days of market launch. The feature vector consists of $180$ real-time behavioral features (spending velocity, IP distance, device risk). Design the offline learning pipeline, online feature scoring engine, and automated thresholding system.

```mermaid
flowchart LR
    subgraph IngestGateway ["Payment Gateway Tier"]
        Tx["20,000 QPS Payment Auth"] --> Gateway["API Gateway (Golang)"]
        Gateway --> FStore["Low-Latency Redis Feature Cache<br>(Customer History & Velocity)"]
    end

    subgraph ScoringCore ["In-Memory C++ Anomaly Core (<2 ms)"]
        FStore --> Vec["Construct 180-D Feature Vector"]
        Vec --> Model1["Model 1: Truncated PCA (d=12)<br>Reconstruction Residual SPE (0.3 ms)"]
        Vec --> Model2["Model 2: Compiled Isolation Forest<br>(100 trees, psi=256) via C-FFI (1.1 ms)"]
        Model1 & Model2 --> EnsembleScore["Composite Threat Index = 0.6*s_iso + 0.4*SPE_norm"]
    end

    subgraph DecisionEngine ["Automated Dynamic Threshold Tier"]
        EnsembleScore --> Check{"Threat Score > Dynamic Tau?"}
        Check -- Low (<0.45) --> Approve["Instant Approve (98.2%)"]
        Check -- Mid (0.45-0.70) --> StepUp["Step-Up MFA Challenge (1.5%)"]
        Check -- High (>0.70) --> Block["Block / High-Risk Fraud Queue (0.3%)"]
    end
```

**Staff-Level Solution:**
1. **Algorithmic Selection for Sub-4ms SLA**:
   - High-complexity algorithms like Kernel SVM or LOF ($\mathcal{O}(N^2)$) are physically impossible under $4\text{ ms}$ at 20,000 QPS.
   - We deploy an ensemble of two complementary models:
     a) **Truncated PCA Reconstruction**: Evaluates matrix vector multiplication $\mathbf{z} = \mathbf{x} \mathbf{V}_{12}$ and computes $\text{SPE} = \|\mathbf{x} - \hat{\mathbf{x}}\|^2$ in **$0.3\text{ ms}$**.
     b) **Compiled Isolation Forest**: 100 trees trained on subsamples of $\psi = 256$ (depth $\le 8$). Compiled to native C arrays with branchless bitwise operations, evaluating in **$1.1\text{ ms}$**.
2. **Serving & Pipeline Architecture**:
   - Pre-warm user behavioral aggregations in a Redis cluster; feature extraction takes $1.0\text{ ms}$.
   - Model inference executes in parallel via C-FFI inside the Golang gateway service. Total scoring latency is **$2.4\text{ ms}$ p99**, beating the $4\text{ ms}$ SLA.
3. **Dynamic Percentile Thresholding**:
   - Because anomaly scores drift with changing macro payment volumes, do not use static thresholds.
   - Maintain a sliding 1-hour t-digest histogram of composite anomaly scores. Set step-up challenge threshold at the **99.5-th percentile** and automatic decline at the **99.9-th percentile**.

---

### Candidate Evaluation Rubric
- **Junior Response**: Suggests looking for transactions with high dollar amounts. Recommends running DBSCAN or a deep neural network on AWS. Confuses t-SNE with a predictive model.
- **Senior Response**: Derives PCA via covariance eigen-decomposition. Explains the Isolation Forest path length formula and advantages of $\psi = 256$ subsampling. Implements a dual-model scoring engine for the 20,000 QPS system.
- **Staff-Level Response**: Proves the mathematical duality between maximum variance and minimum reconstruction error. Derives the Cauchy distribution solution for t-SNE crowding. Proposes an industrial low-latency architecture using compiled C-FFI tree structures, dynamic t-digest sliding percentile thresholds, and sub-4ms SLAs at scale.

---

## Laboratory Walkthrough & Notebook Companion Guide

The companion notebook `curriculum/deep_dives/notebooks/CS-30_dim_reduction_anomaly.ipynb` provides full executable implementations for this topic:

### Key Computational Experiments:
1. **PCA Spectral Decomposition from Scratch**: Computes sample covariance, right singular vectors via SVD, and visualizes scree plots of explained variance ratio.
2. **First-Principles Isolation Forest**: Builds `ScratchIsolationForest` in pure NumPy with BST path length compensation, matching Scikit-Learn's `IsolationForest` anomaly ranking.
3. **Manifold Visualization Benchmark**: Compares PCA vs. t-SNE on a complex synthetic dataset, demonstrating how t-SNE disentangles non-linear manifold structures.
4. **PCA Reconstruction Error vs. Isolation Forest Anomaly Detection**: Injects synthetic point anomalies into a correlated multi-sensor stream and contrasts PCA residual error against tree path length scores.
5. **Subsample Parameter ($\psi$) Sensitivity**: Audits why subsampling to $\psi = 256$ outperforms training on the full dataset by eliminating swamping and masking effects.
