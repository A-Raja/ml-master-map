# CS-06: Seaborn Architecture, Statistical Estimators & Faceted Data Exploration

> **Topic Index:** CS-06  
> **Formal Title:** Statistical Data Visualization, Estimators, Facet Pipelines & High-Dimensional Graphics  
> **Domain Phase:** Phase 1: CS & Mathematical Computing Foundations  
> **Target Audience:** Quantitative Researchers, Senior Data Scientists, Machine Learning Engineers, Staff Infrastructure Architects  
> **Companion Notebook:** `../notebooks/CS-06_seaborn.ipynb`  
> **Prerequisites:** Python Core (`CS-01`), NumPy Vectorization (`CS-03`), Pandas Data Manipulation (`CS-04`), Matplotlib Architecture (`CS-05`)

---

## 1. Executive Summary & High-Level Architecture

### 1.1 The Mental Model: The Semantic Grammar of Statistical Graphics
While Matplotlib operates as an imperative scene graph of geometric primitives (lines, polygons, and pixels), **Seaborn is a declarative statistical graphics compiler**. It translates tidy tabular data structures (Pandas DataFrames) directly into statistical visual representations by automating parameter estimation, uncertainty quantification, and coordinate facet partitioning.

Consider the mental model:
1. **The Semantic Mapping:** In Seaborn, visual aesthetics ($x$, $y$, hue color, marker size, line style) are bound to DataFrame column names, not raw coordinate arrays.
2. **The Statistical Engine:** Behind every plot call, Seaborn automatically fits statistical models—computing Gaussian kernel densities, non-parametric bootstrap confidence intervals, linear regressions, or agglomerative dendrogram hierarchies.
3. **The Dual API Hierarchy:** Seaborn strictly divides operations into **Axes-level functions** (which draw onto an existing Matplotlib `Axes`) and **Figure-level dispatchers** (which instantiate and manage an ensemble `FacetGrid` container).

### 1.2 System Architecture Diagram

```mermaid
flowchart TD
    subgraph DataInput [Tidy Tabular Data Input]
        DF[Pandas DataFrame: Tidy Long-Form Records]
    end

    subgraph APIArchitecture [Seaborn Dual API Architecture]
        DF --> Dispatcher{Figure-Level vs. Axes-Level Dispatcher}
        
        Dispatcher -->|Figure-Level Facet Controllers| FL[relplot / catplot / displot]
        Dispatcher -->|Direct Axes Targets| AL[scatterplot / histplot / boxplot / heatmap]
        
        FL --> FG[FacetGrid / PairGrid / JointGrid Canvas Manager]
        FG --> AL
    end

    subgraph StatisticalEngine [Statistical Inference Engine]
        AL --> SE1[KDE: Gaussian Kernel Convolutions]
        AL --> SE2[Bootstrap Resampling: 1000 Iterations for CI]
        AL --> SE3[Linear Regression: OLS & Polynomial Fits]
        AL --> SE4[Hierarchical Linkage: SciPy Dendrogram Matrix]
    end

    subgraph MatplotlibRender [Matplotlib Hardware Scene Graph]
        SE1 --> AGG[Artists: Line2D, Collections, PolyCollection]
        SE2 --> AGG
        SE3 --> AGG
        SE4 --> AGG
        AGG --> RENDER[FigureCanvas & Renderer: Agg / PDF / SVG]
    end
```

---

## 2. Motivation & First-Principles Intuition

### 2.1 The Crisis of Imperative Visualization in High-Dimensional EDA
In exploratory data analysis (EDA), real-world datasets are inherently multi-dimensional, containing continuous measurements conditioned on multiple categorical strata (e.g. customer demographic, experimental cohort, geographic region, and temporal regime).

When attempting to build multi-dimensional conditioned plots in raw Matplotlib:
1. **Boilerplate Explosion:** The developer must write nested for-loops, manually subsetting DataFrames, tracking subplot indices, configuring independent legends, and synchronizing axis scales.
2. **Manual Statistical Bootstrapping:** To visualize a 95% confidence interval on a time series or bar chart, one must manually execute thousands of bootstrap resampling loops and polygon patch constructions (`ax.fill_between`).
3. **Color Incoherence:** Manual colormap selection frequently introduces perceptual distortions (e.g. non-monotonic luminance gradients that create false visual artifacts).

The **Declarative Statistical Paradigm** decouples *what* to visualize from *how* to draw it:

```python
# Declarative Paradigm: Multi-Conditioned Statistical Faceting
import seaborn as sns
g = sns.relplot(
    data=df,
    x="runtime_ms",
    y="throughput_qps",
    hue="cluster_region",
    size="memory_gb",
    col="workload_type",
    row="deployment_zone",
    kind="scatter",
    palette="viridis"
)
```

In a single statement, Seaborn:
1. Slices the DataFrame across rows and columns.
2. Formulates normalized Cartesian coordinate grids.
3. Automatically computes categorical color and size legends.
4. Synchronizes axis limits and typography across all subplots.

### 2.2 Paradigm Comparison Matrix

| Architectural Feature | Imperative Primitive Rendering (Raw Matplotlib) | Declarative Statistical Engine (Seaborn) |
|---|---|---|
| **Data Structure Requirement** | Raw 1D/2D NumPy arrays; unstructured lists | Labeled Pandas DataFrames in tidy (long) format |
| **Statistical Computations** | None; draws raw numbers directly | Automated KDE, bootstrap intervals, OLS regressions |
| **Conditioned Faceting** | Requires manual `GridSpec` and nested loop logic | Native 1-line faceting via `row` and `col` arguments |
| **Uncertainty Quantification** | Manual calculation and `fill_between` polygon calls | Automatic 95% bootstrap confidence bands by default |
| **Color Theory & Palettes** | Basic colormaps; perceptual non-uniformity risks | Perceptually uniform palettes (Cubehelix, Mako, Rocket) |
| **Custom Graphic Hacking** | Infinite flexibility at individual Artist level | Restricted to statistical schemas (requires `ax` escape) |

---

## 3. First-Principles Mathematical Formulation

### 3.1 Non-Parametric Kernel Density Estimation (KDE)
In `sns.kdeplot()` and `sns.displot(kind="kde")`, Seaborn models continuous probability density functions non-parametrically without assuming an underlying Gaussian or Poisson distribution.

Given an independent and identically distributed (i.i.d.) sample $\mathbf{x} = \{x_1, x_2, \dots, x_n\} \subset \mathbb{R}$, the kernel density estimator $\hat{f}_h(x)$ at any evaluation point $x$ is defined as:

$$\hat{f}_h(x) = \frac{1}{n \cdot h} \sum_{i=1}^{n} K\left( \frac{x - x_i}{h} \right)$$

Where:
- $K(u)$ is a symmetric, non-negative smoothing kernel integrating to unity: $\int_{-\infty}^{\infty} K(u) \, du = 1$.
- $h > 0$ is the smoothing parameter (bandwidth).

Seaborn standardly uses the standard **Gaussian Kernel**:

$$K(u) = \frac{1}{\sqrt{2\pi}} \exp\left( -\frac{1}{2} u^2 \right)$$

Substituting the Gaussian kernel into the density equation yields:

$$\hat{f}_h(x) = \frac{1}{n \cdot h \sqrt{2\pi}} \sum_{i=1}^{n} \exp\left( -\frac{(x - x_i)^2}{2h^2} \right)$$

#### Optimal Bandwidth Selection: Silverman's Rule of Thumb
The choice of bandwidth $h$ governs the bias-variance trade-off: an overly large $h$ over-smooths the density (high bias, masking multimodality), while an overly small $h$ under-smooths (high variance, fitting sample noise). Seaborn computes default bandwidths using **Silverman's Rule of Thumb**:

$$h_{\text{opt}} = 0.9 \cdot \min\left( \hat{\sigma}, \; \frac{\text{IQR}}{1.34} \right) \cdot n^{-1/5}$$

Where:
- $\hat{\sigma}$ is the sample standard deviation: $\hat{\sigma} = \sqrt{\frac{1}{n-1} \sum (x_i - \bar{x})^2}$.
- $\text{IQR} = Q_3 - Q_1$ is the sample interquartile range.

### 3.2 Empirical Cumulative Distribution Functions (ECDF)
Unlike histograms (which depend on bin width and boundary placement) and KDEs (which depend on kernel shape and bandwidth), the Empirical CDF in `sns.ecdfplot()` is completely parameter-free and exact:

$$F_n(x) = \frac{1}{n} \sum_{i=1}^{n} \mathbf{1}_{x_i \le x}$$

Where $\mathbf{1}_{A}$ is the indicator function.

By the **Glivenko-Cantelli Theorem**, the empirical distribution converges uniformly almost surely to the true continuous population distribution $F(x)$:

$$\lim_{n \to \infty} \sup_{x \in \mathbb{R}} |F_n(x) - F(x)| \xrightarrow{\text{a.s.}} 0$$

Furthermore, the **Dvoretzky-Kiefer-Wolfowitz (DKW) Inequality** provides non-asymptotic distribution-free confidence bounds for any $\varepsilon > 0$:

$$\mathbb{P}\left( \sup_{x \in \mathbb{R}} |F_n(x) - F(x)| > \varepsilon \right) \le 2 \exp(-2n\varepsilon^2)$$

### 3.3 Bootstrap Uncertainty Quantification
In `sns.barplot()`, `sns.pointplot()`, and `sns.lineplot()`, error intervals represent non-parametric bootstrap confidence intervals for the population parameter $\theta$ (e.g. mean $\mu$).

#### Algorithmic Formulation:
1. Given original dataset $\mathcal{D} = \{x_1, \dots, x_n\}$.
2. Generate $B = 1000$ resampled datasets $\mathcal{D}^*_1, \dots, \mathcal{D}^*_B$ by drawing $n$ elements uniformly at random with replacement:

$$\mathbb{P}(x^*_j = x_i) = \frac{1}{n}, \quad \forall i, j \in \{1, \dots, n\}$$

3. For each bootstrap iteration $b \in \{1, \dots, B\}$, compute the sample statistic:

$$\hat{\theta}^*_b = g(\mathcal{D}^*_b) = \frac{1}{n} \sum_{j=1}^n x^*_{b, j}$$

4. Sort the $B$ bootstrap estimates in ascending order: $\hat{\theta}^*_{(1)} \le \hat{\theta}^*_{(2)} \le \dots \le \hat{\theta}^*_{(B)}$.
5. The $(1 - \alpha)$ percentile confidence interval is bounded by the corresponding sample quantiles:

$$\text{CI}_{1-\alpha} = \left[ \hat{\theta}^*_{\left( \lfloor \frac{\alpha}{2} B \rfloor \right)}, \; \hat{\theta}^*_{\left( \lceil (1 - \frac{\alpha}{2}) B \rceil \right)} \right]$$

For a standard $95\%$ interval ($\alpha = 0.05, B = 1000$), the lower bound is the 25th sorted estimate, and the upper bound is the 975th sorted estimate.

### 3.4 Agglomerative Hierarchical Matrix Clustering
In `sns.clustermap()`, rows and columns of a matrix $\mathbf{M} \in \mathbb{R}^{m \times p}$ are systematically permuted to group correlated profiles together via agglomerative clustering.

Using **Ward's Minimum Variance Criterion**, at each step the algorithm merges the two clusters $u$ and $v$ that minimize the increase in total within-cluster sum of squares:

$$\Delta d(u, v) = \frac{n_u n_v}{n_u + n_v} \|\mathbf{m}_u - \mathbf{m}_v\|_2^2$$

Where $\mathbf{m}_u, \mathbf{m}_v$ are cluster centroids and $n_u, n_v$ are cluster cardinalities.

---

## 4. Algorithmic Mechanics & Computational Workflow

### 4.1 The Dual API Dispatch Architecture
A fundamental point of confusion in production Seaborn is the distinction between **Axes-Level** and **Figure-Level** functions:

```mermaid
flowchart TD
    subgraph ClientSelection [Developer Selection]
        CallType{Choose Function Type}
    end

    subgraph AxesLevelAPI [Axes-Level API: Returns ax]
        CallType -->|Targeting Existing Axes| ALFunc[ax-level: scatterplot, histplot, boxplot, heatmap]
        ALFunc --> Ingest[Draw directly into provided ax=ax]
        Ingest --> MatplotlibChain[Standard ax.set_title, ax.set_xlim]
    end

    subgraph FigureLevelAPI [Figure-Level API: Returns FacetGrid]
        CallType -->|Autonomous Composite Grid| FLFunc[fig-level: relplot, catplot, displot]
        FLFunc --> InitGrid[Instantiate FacetGrid Container]
        InitGrid --> Partition[Partition DataFrame across row/col factors]
        Partition --> IterateAxes[Loop through Subplot Axes]
        IterateAxes --> CallAL[Delegate to underlying Axes-level artist]
        CallAL --> PostFormat[Synchronize Ticks, Margins & Figure Legend]
    end
```

### 4.2 Data Transformation: Long-Form (Tidy) vs. Wide-Form Mechanics
Seaborn is designed around **Tidy Data Principles**:
- Every variable is a column.
- Every observation is a row.
- Every type of observational unit forms a table.

```
Tidy (Long) Format: Optimal for Seaborn
┌───────┬────────────┬───────────┬──────────────┐
│ Trial │ Algorithm  │ Dimension │ Execution_ms │
├───────┼────────────┼───────────┼──────────────┤
│ 1     │ QuickSort  │ 1000      │ 1.24         │
│ 1     │ MergeSort  │ 1000      │ 1.82         │
│ 2     │ QuickSort  │ 5000      │ 6.45         │
│ 2     │ MergeSort  │ 5000      │ 8.91         │
└───────┴────────────┴───────────┴──────────────┘
```

When wide-form matrices (e.g. raw correlation matrices or pivot tables) are passed, Seaborn either treats each column as an independent variable or requires explicit `melt()` normalization.

---

## 5. Real-World Architecture & Production Systems

### 5.1 Perceptual Color Theory & Uniform Color Spaces
Human color perception is highly non-linear. Classic rainbow colormaps (e.g. `jet`) introduce artificial visual edges where luminance oscillates non-monotonically, causing analysts to hallucinate patterns that do not exist in the underlying data.

Seaborn integrates **Perceptually Uniform Color Palettes**:
1. **Qualitative Palettes (`deep`, `muted`, `Set2`):** Maximally distinguishable hues with balanced lightness for unordered categorical variables.
2. **Sequential Palettes (`mako`, `rocket`, `viridis`):** Monotonically increasing luminance trajectories ideal for non-negative continuous intensities.
3. **Diverging Palettes (`vlag`, `icefire`, `coolwarm`):** Dual-hue gradients meeting at a neutral, light midpoint for variables centered around zero (e.g. log-fold change, financial returns, correlation coefficients).

### 5.2 Thread Contention and Headless Server Configurations
Because Seaborn sits on top of Matplotlib's `pyplot` module, un-managed calls to `sns.clustermap()` or `sns.pairplot()` in multi-threaded web microservices (FastAPI, Celery workers) trigger severe race conditions on global figure locks.

**Production Rules:**
1. Configure `matplotlib.use('Agg')` at the application entrypoint.
2. For high-volume headless rendering, strictly avoid Figure-level dispatchers (`sns.pairplot`, `sns.jointplot`) if custom Matplotlib figure management is in place. Instead, instantiate an explicit `Figure` and pass individual subplots to Axes-level functions:
   ```python
   fig = Figure(figsize=(8, 6), dpi=150)
   canvas = FigureCanvasAgg(fig)
   ax = fig.add_subplot(1, 1, 1)
   sns.scatterplot(data=df, x="cpu_util", y="latency_ms", ax=ax)
   ```

---

## 6. Comparative Decision Matrix & Trade-Off Analysis

### 6.1 Framework Trade-Off Table

| Visual Engine | Core Paradigm | Data Ingestion Model | Uncertainty Modeling | Latency (10k records) | Web Interactivity | Primary Failure Mode |
|---|---|---|---|---|---|---|
| **Seaborn** | Statistical Declarative Grammar | Tidy DataFrame (Long-form) | Built-in (Bootstrap, KDE, OLS) | Medium ($\approx 350\text{ ms}$) | Low (Static Image Output) | High CPU latency during bootstrap/KDE on large $N$ |
| **Matplotlib** | Imperative Primitive Scene Graph | Raw Arrays / Primitives | Manual (Custom math implementation) | Fast ($\approx 50\text{ ms}$) | Low (Static Image Output) | Excessive boilerplate; unclosed figure memory leaks |
| **Plotly Express** | Declarative JSON / WebGL | Tidy DataFrame / Dicts | Limited (Basic OLS/Error bars) | Medium ($\approx 200\text{ ms}$) | High (Native D3/WebGL) | Massive HTML/JSON payload serialization overhead |
| **Altair** | Vega-Lite Grammar of Graphics | Tidy DataFrame (Arrow/JSON) | Aggregation transforms in JSON | High ($\approx 600\text{ ms}$) | High (Native Vega client) | Browser crashes on $>5,000$ points without Altair Server |
| **Bokeh** | Declarative Web Glyphs | ColumnDataSource / Dicts | Manual calculation | Fast ($\approx 80\text{ ms}$) | High (Native HTML5 Canvas) | Complex server-client websocket management |

### 6.2 When to Use Seaborn
- Performing automated statistical hypothesis exploration (comparing distributions across cohorts via split violin plots or faceted histograms).
- Visualizing complex correlation and covariance matrices with automated agglomerative hierarchical dendrograms (`clustermap`).
- Publishing academic papers or regulatory reports requiring formal uncertainty quantification (bootstrap confidence intervals).

### 6.3 When NOT to Use Seaborn
- High-frequency streaming or live real-time telemetry monitors ($>10\text{ FPS}$).
- Datasets with $>100,000$ rows where automated bootstrap estimation introduces prohibitive CPU lag (use raw Matplotlib with pre-aggregated statistics).
- Interactive client-facing web dashboards requiring custom tooltip callbacks and drill-down filters (use Plotly or Superset).

---

## 7. Failure Modes, Edge Cases & Antipatterns

### 7.1 Diagnostic and Remediation Matrix

| Failure Mode | Root Cause | Observable Symptom | Detection Method | Mitigation Strategy |
|---|---|---|---|---|
| **Bootstrap CPU Lockup** | Passing high-cardinality groups ($N > 10^5$) to `sns.lineplot` or `sns.barplot` | Process hangs for seconds/minutes consuming 100% CPU on single core | Profiler highlights `scipy.stats.bootstrap` or Seaborn `_bootstrap` | Set `errorbar=None` or pass pre-computed summary statistics directly |
| **KDE Boundary Leakage** | Gaussian kernels assign non-zero probability beyond physical bounds (e.g. negative prices) | Density curve extends into negative domain for strictly positive quantities | Visual check: non-zero density at $x < 0$ | Use `cut=0` in `sns.kdeplot()`, or log-transform data prior to density estimation |
| **Figure-Level Subplot Collision** | Passing `ax=ax` to a figure-level function (`relplot`, `catplot`, `displot`) | `TypeError: got an unexpected keyword argument 'ax'` | Python exception stack trace | Use corresponding Axes-level function (`scatterplot`, `boxplot`, `histplot`) when targeting subplots |
| **Pairplot Combinatorial Explosion** | Running `sns.pairplot()` on DataFrame with $>30$ continuous columns | Hundreds of subplots generated; memory balloons; kernel terminates | Process memory exhaustion | Explicitly select subsets via `vars=['col1', 'col2', 'col3']` |
| **Upper Triangle Redundancy** | Correlation matrix heatmap displays duplicate symmetric information | Visual clutter; reader fatigue | Visual inspection: matrix is symmetric across diagonal | Apply upper-triangle mask: `mask = np.triu(np.ones_like(corr, dtype=bool))` |
| **Clustermap Global Canvas Hijack** | `sns.clustermap()` allocates its own non-standard `Figure` architecture | Ignores external subplots; crashes when nested in existing figures | Layout overlap or `AttributeError` | Render `clustermap` into dedicated standalone figure, or extract dendrogram coordinates manually |

---

## 8. Senior-Level System Design & Staff Interview Questions

### Scenario 1: Automated Model Validation & Drift Detection Suite
**Question:** Design an automated visual validation pipeline that analyzes 50 continuous features across daily production inference data ($1,000,000$ records/day), detects distribution drift against training baselines, and generates a compact visual audit report without timing out in CI/CD.

**Solution Architecture:**
1. **Pre-Compute Statistics via In-Memory Streaming:** Do NOT pass raw $10^6$ rows directly to Seaborn! Pre-calculate empirical percentiles ($p_{0.01}, p_{0.05}, \dots, p_{0.99}$) and bin histograms using NumPy/Pandas.
2. **K-S Statistic Pre-Filter:** Compute the two-sample Kolmogorov-Smirnov test $D_{\text{stat}}$ for all 50 features. Rank features by drift severity and select only the top-6 drifted features for visual deep dives.
3. **Faceted Empirical CDF & Density Comparison:**
   - Instantiate a fixed $3 \times 2$ subplot grid.
   - For the top drifted features, render overlaid empirical CDF curves comparing baseline vs. current batch (`ecdfplot`). Because ECDFs have zero binning bias, distribution shifts are immediately apparent without smoothing artifacts.
4. **Export Bounded Artifact:** Render headlessly using `FigureCanvasAgg` to a compressed multi-page PDF under $2\text{ MB}$. Total pipeline runtime remains under 3 seconds.

### Scenario 2: High-Dimensional Genomics/Cheminformatics Clustermap Service
**Question:** You need to cluster a $5,000 \times 2,000$ gene expression matrix and render a publication-grade clustermap with row/column dendrograms. Running `sns.clustermap()` naively causes process OOM and takes $>4$ minutes. How do you re-architect this?

**Solution Architecture:**
1. **Decouple Linkage Computation from Rendering:** Compute hierarchical clustering out-of-core or via optimized C++/SciPy linkage routines using Fastcluster:
   ```python
   import fastcluster
   import scipy.spatial.distance as ssd
   row_dist = ssd.pdist(matrix, metric='correlation')
   row_linkage = fastcluster.linkage(row_dist, method='ward')
   ```
2. **Re-Order Matrix Indices Directly:** Permute matrix rows and columns using `scipy.cluster.hierarchy.leaves_list(row_linkage)`.
3. **Rasterized Heatmap Surface:** Standard vector rendering for a $5000 \times 2000$ grid attempts to emit $10,000,000$ individual vector polygon artists. Passing `rasterized=True` to the central heatmap ensures the expression grid is compiled into a single high-resolution raster image, while preserving crisp vector rendering for dendrogram branches and margin annotations.

### Candidate Evaluation Rubric

| Competency Area | Junior Candidate Expectation | Senior Candidate Expectation | Staff / Principal Architect Expectation |
|---|---|---|---|
| **API Architecture** | Confuses `displot` and `histplot`; struggles to position subplots. | Clear mastery of Axes-level vs. Figure-level APIs and `FacetGrid` mechanics. | Understands underlying scene graph generation; can customize internal `FacetGrid.map` logic seamlessly. |
| **Statistical Mechanics** | Uses KDE blindly without understanding bandwidth sensitivity. | Explains bandwidth bias-variance trade-off (Silverman's rule) and bootstrap percentile limits. | Formulates DKW bounds, asymptotic convergence of ECDFs, and Ward's minimum variance criterion. |
| **Performance Engineering** | Feeds massive DataFrames to `sns.lineplot` and wonders why it hangs. | Identifies bootstrap bottleneck; configures `errorbar=None` or downsamples appropriately. | Implements out-of-core clustering, raster/vector hybrid pipelines, and pre-aggregated statistical rendering engines. |

---

## 9. Laboratory Walkthrough & Notebook Companion Guide

The companion notebook `../notebooks/CS-06_seaborn.ipynb` provides concrete, executable demonstrations of every architecture discussed:

1. **Cell 1–2: Environment & Styling Setup:** Establishes seed determinism and configures publication-grade statistical themes.
2. **Cell 3: Synthetic High-Dimensional Clinical Trial Dataset:** Synthesizes a stratified clinical dataset with treatment cohorts, continuous biomarker measurements, response times, and patient demographics.
3. **Cell 4: First-Principles KDE & Bandwidth Comparison:** Implements Gaussian kernel density estimation from scratch using pure NumPy/SciPy, comparing undersmoothed, oversmoothed, and optimal Silverman bandwidth estimates.
4. **Cell 5: Non-Parametric Bootstrap Engine:** Computes empirical bootstrap confidence intervals from scratch with 1,000 resamples, verifying that the scratch implementation matches statistical library estimators.
5. **Cell 6: Multi-Factor Categorical Ensemble:** Builds complex comparative figures combining split violin densities, interquartile boxplots, and jittered strip plots to diagnose multimodality across patient cohorts.
6. **Cell 7: Correlation Heatmap & Hierarchical Clustering:** Generates a masked correlation matrix and executes agglomerative clustering with Ward's linkage, generating full dendrogram margins.
7. **Cell 8: Senior Stress Test & Boundary Leakage Remediation:** Stresses the KDE estimator on bounded non-negative distributions, demonstrating boundary leakage and implementing truncation remediation.
