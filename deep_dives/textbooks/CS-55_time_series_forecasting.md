# CS-55: Time Series Forecasting & State-Space Models — Classical Decomposition, ARIMA, Exponential Smoothing & Deep Temporal Architectures

> **Formal Title:** Modern Temporal Modeling and Forecasting: Classical Decomposition, Stationarity & Unit Root Econometrics, SARIMAX, State-Space Models (ETS), and Deep Sequence Architectures (N-BEATS & PatchTST)  
> **Domain Phase:** Phase 6: Modern AI & Machine Learning Systems  
> **Target Audience:** Staff Quantitative Researchers, Time Series ML Engineers, and Cloud Capacity Planning Architects  
> **Estimated Reading Time:** 60 minutes  
> **Companion Notebook:** `curriculum/deep_dives/notebooks/CS-55_time_series_forecasting.ipynb`  

---

## Executive Summary & High-Level Architecture

### The ELI5 Mental Model
Imagine you run an ice cream parlor on a beach boardwalk and need to predict how many waffle cones you will sell next Saturday. 

A naive assistant looks only at yesterday's sales. But you know that yesterday was a rainy Tuesday, while Saturday is a weekend during the hottest week of July. 

Your true sales numbers are driven by three distinct gears turning simultaneously:
1. **The Long-Term Trend (The Big Gear)**: Over the past five years, your town's population has grown steadily by $4\%$ each year. Sales are drifting upward gradually over time.
2. **The Seasonal Cycles (The Rhythmic Gears)**: 
   - A *yearly rhythm*: summer days sell $500\%$ more ice cream than freezing January afternoons.
   - A *weekly rhythm*: Saturdays and Sundays always double weekday volumes.
3. **The Noise and External Shocks (The Random Bumps)**: A sudden thunderstorm, a boardwalk street festival, or a supply delivery delay.

**Time Series Forecasting** is the mathematical discipline of disentangling these overlapping temporal gears. By extracting the persistent trend and periodic rhythms, we can model the remaining autoregressive memory and forecast future trajectories with calibrated uncertainty bounds.

### The 30,000-Foot System Perspective
Unlike standard tabular machine learning where observations are assumed to be Independent and Identically Distributed ($X_i \overset{\text{i.i.d.}}{\sim} P(X)$), time series observations exhibit strong **temporal autocorrelation**:
$$ \text{Cov}(y_t, y_{t-k}) \ne 0 $$
The state of the system at time $t$ is fundamentally conditioned on its historical trajectory $\mathcal{H}_t = \{y_1, y_2, \dots, y_t\}$.

Furthermore, time series systems in production must handle continuous non-stationarity, regime shifts, changing calendar periodicities, and hierarchical aggregation constraints (e.g., store-level sales must mathematically sum to regional and national corporate forecasts).

```mermaid
flowchart TD
    subgraph RawSignal ["Raw Observed Time Series Stream: y_t"]
        Y["Time Series: y_1, y_2, ..., y_t"]
    end

    subgraph PreprocessingPipeline ["Stationarity & Statistical Diagnostics"]
        ADF["Unit Root Testing:<br>Augmented Dickey-Fuller (ADF) & KPSS"]
        Diff["Differencing & Transform:<br>Box-Cox / Log + Delta^d y_t"]
        ACF["Correlation Analysis:<br>ACF (MA order q) & PACF (AR order p)"]
        
        Y --> ADF
        ADF --> Diff
        Diff --> ACF
    end

    subgraph ClassicalEngines ["Classical Econometric & State-Space Engines"]
        ARIMA["SARIMAX (p, d, q) x (P, D, Q)_s:<br>Maximum Likelihood Estimation"]
        ETS["Exponential Smoothing (ETS):<br>Innovation State-Space Model"]
    end

    subgraph DeepLearningEngines ["Modern Deep Sequence & Global Models"]
        NBEATS["N-BEATS:<br>Basis Function Decomposition (Trend/Seasonality)"]
        PatchTST["PatchTST:<br>Channel-Independent Subseries Patching Transformer"]
    end

    ACF --> ClassicalEngines
    Y --> DeepLearningEngines

    subgraph InferenceServing ["Forecast Serving & Uncertainty Estimation"]
        PointForecast["Point Predictions: y_{t+h|t}"]
        Conformal["Probabilistic Forecast Intervals:<br>Quantile Loss / Bootstrap Conformal Bands"]
        
        ClassicalEngines --> PointForecast & Conformal
        DeepLearningEngines --> PointForecast & Conformal
    end
```

Modern industrial temporal forecasting bridges two distinct analytical paradigms:
1. **Classical Econometric & State-Space Models (ARIMA, Holt-Winters, ETS)**: Operates locally per individual time series. Statistically rigorous, highly interpretable, analytically stable, and mathematically tractable for computing closed-form confidence intervals.
2. **Deep Neural & Global Forecasting Models (DeepAR, N-BEATS, PatchTST)**: Trains a single global neural network across hundreds of thousands of heterogeneous time series simultaneously. Learns complex non-linear cross-series representations, handles high-dimensional exogenous covariates, and scales to massive e-commerce and cloud fleet telemetry.

---

## Motivation & First-Principles Intuition

### The Perils of Standard ML on Temporal Data
Standard regression algorithms (e.g., Random Forest, XGBoost) fail when applied naively to raw time series data without temporal engineering:
- **Lookahead Bias / Future Leakage**: Splitting datasets randomly via k-fold cross-validation allows future information to leak into past predictions, producing unrealistically high offline metrics that collapse completely in live production.
- **Inability to Extrapolate Trends**: Tree-based ensembles partition feature space with orthogonal step functions. A decision tree cannot predict a value higher than the maximum target observed in its training split ($\hat{y} \le y_{\max}$). When time series exhibit persistent upward trends, tree models fail completely without explicit trend detrending.
- **Autocorrelated Residuals**: In Ordinary Least Squares (OLS) regression, correlated residuals violate the Gauss-Markov theorem, causing standard error estimates to be artificially deflated and invalidating statistical significance tests.

### The Breakdown: Before vs. After
The comparative table below tracks the evolution of temporal modeling from classical moving average decomposition to cutting-edge patch-based transformers.

| Dimension / Capability | Classical Decomposition (Additive/Multiplicative) | Box-Jenkins SARIMA (Box & Jenkins 1970) | State-Space ETS (Hyndman et al. 2008) | Prophet (Taylor & Letham 2017) | PatchTST (Nie et al. 2023) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Model Scope** | Local descriptive tool (No forecasting). | **Local statistical model** (Single series). | **Local state-space model** (Single series). | Local curve fitting (Piecewise + Fourier). | **Global Deep Transformer** (Cross-series). |
| **Stationarity Requirement** | Requires manual detrending. | **Strictly required** (Differencing order $d, D$). | Not required (Internal level/trend state vectors). | Not required (Directly models trend + seasonality). | Not required (Instance normalization applied). |
| **Exogenous Variables ($X_t$)** | Not supported. | **Supported via SARIMAX** transfer functions. | Limited support via state-space regressors. | Native support for calendar & holiday regressors. | Native multi-variate channel cross-projection. |
| **Multi-Step Forecasting** | N/A | Recursive autoregressive rollouts. | Analytical forward state transition. | Analytical curve evaluation: $\hat{y}(t+h)$. | **Direct Multi-Horizon Head** (Zero error accumulation). |
| **Computational Complexity** | $\mathcal{O}(T)$ simple convolution. | $\mathcal{O}(T \cdot (p+q)^2)$ Hessian inversions. | $\mathcal{O}(T)$ Kalman/likelihood recursions. | $\mathcal{O}(T \cdot K)$ L-BFGS / Stan MCMC. | $\mathcal{O}((L/P)^2)$ patched multi-head attention. |
| **Interpretability** | High (Visual components). | High (Lag coefficients $\phi_i, \theta_i$). | **Very High** (Level, Trend, Seasonal state equations). | **High** (Visual trend change points & seasonality). | Low-to-Medium (Attention maps over subseries patches). |

---

## First-Principles Mathematical Formulation

### 1. Classical Temporal Decomposition
A univariate time series $y_t$ observed over discrete intervals $t \in \{1, \dots, T\}$ can be modeled as a combination of three latent components:
- $T_t$: Long-term secular trend-cycle.
- $S_t$: Periodic seasonal component with known period $s$.
- $R_t$: Irregular, stochastic residual component (white noise).

The two canonical decomposition forms are:
1. **Additive Decomposition**: Appropriate when seasonal oscillation magnitude remains constant regardless of the series level:
   $$ y_t = T_t + S_t + R_t $$
2. **Multiplicative Decomposition**: Appropriate when seasonal fluctuations scale proportionally with the overall trend level:
   $$ y_t = T_t \times S_t \times R_t \iff \ln(y_t) = \ln(T_t) + \ln(S_t) + \ln(R_t) $$

### 2. Stationarity & Econometric Unit Root Testing
A stochastic process $\{y_t\}$ is **Weakly (Covariance) Stationary** if and only if:
1. Mean is constant over all time: $\mathbb{E}[y_t] = \mu, \quad \forall t$
2. Variance is finite and constant: $\text{Var}(y_t) = \sigma^2 < \infty, \quad \forall t$
3. Autocovariance depends only upon the lag displacement $k$, not calendar time $t$:
   $$ \gamma_k \doteq \text{Cov}(y_t, y_{t-k}) = \mathbb{E}[(y_t - \mu)(y_{t-k} - \mu)], \quad \forall t, k $$

The **Autocorrelation Function (ACF)** at lag $k$ is normalized:
$$ \rho_k \doteq \frac{\gamma_k}{\gamma_0} = \frac{\text{Cov}(y_t, y_{t-k})}{\text{Var}(y_t)} $$

#### The Augmented Dickey-Fuller (ADF) Test
Consider an Autoregressive AR(1) process: $y_t = \rho y_{t-1} + \varepsilon_t$. If $\rho = 1$, the process has a **unit root**, representing an unconstrained random walk ($y_t = y_0 + \sum_{i=1}^t \varepsilon_i$) whose variance explodes linearly: $\text{Var}(y_t) = t \sigma^2 \to \infty$.

Subtracting $y_{t-1}$ from both sides yields the regression: $\Delta y_t = (\rho - 1) y_{t-1} + \varepsilon_t = \gamma y_{t-1} + \varepsilon_t$. 

The **Augmented Dickey-Fuller (ADF)** regression augments this with $p$ lagged first differences to control for higher-order serial correlation:
$$ \Delta y_t = \alpha + \beta t + \gamma y_{t-1} + \sum_{i=1}^p \delta_i \Delta y_{t-i} + \varepsilon_t $$
We test the null hypothesis of a unit root (non-stationarity) against the alternative of trend stationarity:
$$ H_0: \gamma = 0 \quad (\text{Unit Root / Non-Stationary}) \quad \text{vs.} \quad H_1: \gamma < 0 \quad (\text{Stationary}) $$
The test statistic $t_{\text{ADF}} = \frac{\hat{\gamma}}{\text{SE}(\hat{\gamma})}$ follows the non-standard **Dickey-Fuller distribution** (not a standard Student's t-distribution), requiring specialized empirical critical value tables.

### 3. The General SARIMAX Formulation
Let $B$ denote the **Backshift (Lag) Operator**, defined by $B^k y_t = y_{t-k}$. The differencing operator is $\nabla \doteq (1 - B)$, such that $\nabla y_t = y_t - y_{t-1}$.

The general **Seasonal Autoregressive Integrated Moving Average with Exogenous Regressors (SARIMAX)** model is denoted as:
$$ \text{SARIMAX}(p, d, q) \times (P, D, Q)_s $$
where:
- $p, d, q$ are non-seasonal AR order, differencing order, and MA order.
- $P, D, Q$ are seasonal AR order, seasonal differencing order, and seasonal MA order.
- $s$ is the seasonal period (e.g., $s = 12$ for monthly data, $s = 7$ for daily data with weekly seasonality).

The complete algebraic operator equation is:
$$ \Phi_P(B^s) \phi_p(B) (1 - B)^d (1 - B^s)^D y_t = c + \Theta_Q(B^s) \theta_q(B) \varepsilon_t + \boldsymbol{\beta}^T \mathbf{X}_t $$
where:
- $\phi_p(B) = 1 - \sum_{i=1}^p \phi_i B^i$ is the non-seasonal AR polynomial.
- $\theta_q(B) = 1 + \sum_{j=1}^q \theta_j B^j$ is the non-seasonal MA polynomial.
- $\Phi_P(B^s) = 1 - \sum_{i=1}^P \Phi_i B^{i \cdot s}$ is the seasonal AR polynomial.
- $\Theta_Q(B^s) = 1 + \sum_{j=1}^Q \Theta_j B^{j \cdot s}$ is the seasonal MA polynomial.
- $\varepsilon_t \overset{\text{i.i.d.}}{\sim} \mathcal{N}(0, \sigma^2)$ is Gaussian white noise.
- $\mathbf{X}_t \in \mathbb{R}^K$ is a vector of exogenous regressors with coefficient weights $\boldsymbol{\beta} \in \mathbb{R}^K$.

Parameters are estimated via **Maximum Likelihood Estimation (MLE)** by constructing the Gaussian likelihood function via Kalman filter recursions:
$$ \ln \mathcal{L}(\boldsymbol{\theta}) = -\frac{T}{2} \ln(2\pi) - \frac{1}{2} \sum_{t=1}^T \left( \ln |F_t| + \frac{v_t^2}{F_t} \right) $$
where $v_t = y_t - \hat{y}_{t|t-1}$ is the one-step-ahead prediction error (innovation) and $F_t = \text{Var}(v_t)$.

### 4. Exponential Smoothing & Innovation State-Space Models (ETS)
Hyndman et al. (2008) formalized heuristic exponential smoothing into a rigorous statistical framework: **ETS (Error, Trend, Seasonal)** models. 

Each component can be:
- Error: Additive ($A$) or Multiplicative ($M$).
- Trend: None ($N$), Additive ($A$), Additive Damped ($A_d$), Multiplicative ($M$), or Multiplicative Damped ($M_d$).
- Seasonal: None ($N$), Additive ($A$), or Multiplicative ($M$).

For the classic **Holt-Winters Additive Model (ETS(A, A, A))**, the state vector comprises:
- Level: $l_t$
- Growth (Trend): $b_t$
- Seasonal Indices: $\mathbf{s}_t = (s_t, s_{t-1}, \dots, s_{t-m+1})^T$

The recursive update equations are:
$$ \hat{y}_{t+h|t} = l_t + h b_t + s_{t+h - m(k+1)} $$
$$ l_t = \alpha (y_t - s_{t-m}) + (1 - \alpha)(l_{t-1} + b_{t-1}) $$
$$ b_t = \beta (l_t - l_{t-1}) + (1 - \beta) b_{t-1} $$
$$ s_t = \gamma (y_t - l_{t-1} - b_{t-1}) + (1 - \gamma) s_{t-m} $$
where $\alpha, \beta, \gamma \in (0, 1)$ are smoothing hyperparameters governing the memory decay rate.

In **Single Source of Error (SSOE) State-Space** form:
$$ y_t = \mathbf{w}^T \mathbf{x}_{t-1} + \varepsilon_t \quad (\text{Observation Equation}) $$
$$ \mathbf{x}_t = \mathbf{F} \mathbf{x}_{t-1} + \mathbf{g} \varepsilon_t \quad (\text{State Transition Equation}) $$
where $\mathbf{x}_t = [l_t, b_t, s_t, \dots, s_{t-m+1}]^T$ and $\varepsilon_t \sim \mathcal{N}(0, \sigma^2)$ is the identical innovation driving both the observation and the state update.

### 5. Deep Learning: PatchTST (Patch Time Series Transformer)
Nie et al. (ICLR 2023) introduced **PatchTST**, establishing state-of-the-art performance by introducing two fundamental architectural breakthroughs:
1. **Subseries Patching**: Rather than treating each individual scalar time point $y_t$ as a token, contiguous time intervals of length $P$ with stride $S$ are extracted as input tokens:
   $$ \mathbf{x}_p^{(i)} = y_{(i-1)S : (i-1)S + P} \in \mathbb{R}^P, \quad i = 1, \dots, N = \left\lfloor \frac{L - P}{S} \right\rfloor + 2 $$
   Patching preserves local semantic context and reduces transformer self-attention complexity from $\mathcal{O}(L^2)$ to $\mathcal{O}(N^2) \approx \mathcal{O}((L/P)^2)$, delivering a $(\frac{L}{P})^2$-fold speedup and memory reduction.
2. **Channel-Independence**: Multi-variate series are not projected together into a shared attention matrix. Instead, each channel $m \in \{1, \dots, M\}$ is treated as an independent univariate series sharing identical transformer weights:
   $$ \text{Output}_m = \text{Transformer}(\text{Patches}(y_m)) $$
   This eliminates inter-series cross-channel overfitting and allows zero-shot generalization across varying channel dimensions.

---

## Algorithmic Mechanics & Step-by-Step Computational Workflow

### Diagnostics, Box-Jenkins & Forecasting Execution Flows

```mermaid
flowchart LR
    subgraph BoxJenkinsPipeline ["Box-Jenkins Model Identification"]
        direction TB
        BJ_Raw["Raw Time Series y_t"] --> BJ_ADF{"ADF Test: p < 0.05?"}
        BJ_ADF -- No --> BJ_Diff["Apply Differencing: Delta^d y_t"]
        BJ_Diff --> BJ_ADF
        BJ_ADF -- Yes --> BJ_ACF["Compute ACF & PACF Plots"]
        BJ_ACF --> BJ_Order["Identify Candidate Orders (p, q)"]
        BJ_Order --> BJ_Fit["Fit Models via Maximum Likelihood"]
        BJ_Fit --> BJ_Diag["Residual Diagnostic: Ljung-Box White Noise Test"]
    end

    subgraph DeepForecastPipeline ["Deep Global Model (N-BEATS / PatchTST)"]
        direction TB
        DF_Batch["Extract Sliding Windows: Input History L, Horizon H"] --> DF_RevIN["Reversible Instance Normalization (RevIN)"]
        DF_RevIN --> DF_Patch["Extract Contiguous Patches: P=16, S=8"]
        DF_Patch --> DF_Attn["Multi-Head Self-Attention Transformer"]
        DF_Attn --> DF_Flatten["Direct Multi-Horizon Projection Head: Linear(N*d -> H)"]
        DF_Flatten --> DF_DeNorm["Denormalize Forecast via RevIN Stats"]
    end
```

### Reference Implementation: Box-Jenkins Diagnostics & Auto-ARIMA in Pure NumPy

```python
import numpy as np

def compute_acf(series: np.ndarray, max_lags: int = 20) -> np.ndarray:
    """
    Computes sample Autocorrelation Function (ACF) from scratch.
    rho_k = sum((y_t - mu)(y_{t-k} - mu)) / sum((y_t - mu)^2)
    """
    n = len(series)
    mean = np.mean(series)
    var = np.var(series)
    if var < 1e-12:
        return np.zeros(max_lags + 1)
        
    normalized = series - mean
    acf = np.zeros(max_lags + 1)
    acf[0] = 1.0
    
    for k in range(1, max_lags + 1):
        acf[k] = np.sum(normalized[k:] * normalized[:-k]) / (n * var)
        
    return acf

def apply_differencing(series: np.ndarray, order: int = 1) -> np.ndarray:
    """Applies recursive backward differencing Delta^d y_t."""
    diffed = np.copy(series)
    for _ in range(order):
        diffed = np.diff(diffed)
    return diffed
```

---

## Real-World Architecture & Engineering Implementation

### 1. Hierarchical Forecasting & Reconciliation (MinT)
In retail and logistics operations, forecasts must be generated across a hierarchical aggregation tree:
- Top Level: Total National Demand.
- Middle Level: Regional Warehouses ($R_1, R_2, \dots, R_k$).
- Bottom Level: Individual Store-SKU Units.

Independently generated base forecasts $\hat{\mathbf{y}}_t$ almost never aggregate consistently: the sum of store forecasts does not equal the national forecast ($\mathbf{S} \hat{\mathbf{b}}_t \ne \hat{\mathbf{y}}_t$, where $\mathbf{S}$ is the binary structural summing matrix).

Wickramasuriya et al. (2019) solved this via **Minimum Trace (MinT) Optimal Reconciliation**:
$$ \tilde{\mathbf{y}}_t = \mathbf{S} (\mathbf{S}^T \mathbf{W}^{-1} \mathbf{S})^{-1} \mathbf{S}^T \mathbf{W}^{-1} \hat{\mathbf{y}}_t $$
where $\mathbf{W} = \text{Var}(\mathbf{e}_t)$ is the covariance matrix of base forecast errors. MinT produces the **unique Best Linear Unbiased Reconciled Forecast (BLUER)**, minimizing the sum of variances of all forecast errors across the entire corporate hierarchy.

### 2. Time-Series Feature Engineering & Leakage Prevention
When transforming time series into tabular features for XGBoost or LightGBM:
1. **Strict Temporal Splitting**: Never use random shuffling or standard k-fold cross-validation. Use **Expanding Window (Walk-Forward) Cross-Validation**:
   $$\text{Train}_k = [1, \dots, T_k], \quad \text{Val}_k = [T_k + 1, \dots, T_k + H]$$
2. **Lagged Window Aggregations**: Rolling statistics must strictly exclude the current observation:
   $$\text{RollingMean}_{t}(W) = \frac{1}{W} \sum_{i=1}^W y_{t-i} \quad (\text{Never include } y_t!)$$
3. **Calendar Feature Encoding**: Cyclic calendar features (Day of week, Month of year) should be encoded via Fourier sine/cosine transforms:
   $$ f_{\sin}(t) = \sin\left(\frac{2\pi t}{P}\right), \quad f_{\cos}(t) = \cos\left(\frac{2\pi t}{P}\right) $$
   preserving circular distance between Sunday ($6$) and Monday ($0$).

---

## Comparative Decision Matrix & Trade-Off Analysis

| Dimension / Criterion | SARIMAX | Exponential Smoothing (ETS) | Facebook Prophet | DeepAR (Amazon) | N-BEATS / PatchTST |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Model Nature** | Local univariate / econometric. | Local state-space model. | Local decomposable curve fit. | **Global Deep Recurrent Network**. | **Global Deep Transformer / MLP**. |
| **Series Count Scalability** | Low (Fits each series independently). | Moderate (Fast local fits). | Moderate (Slow optimization per series). | **High** (Trains on $10^6$ series jointly). | **Ultra-High** (Trained on billions of time points). |
| **Exogenous Variables** | Strict linear transfer function. | Limited support. | Excellent (Native holiday / regressor). | High (Deep cross-attention / dense features). | High (Channel-independent or multi-variate). |
| **Forecast Horizon Stability** | Degrades to constant mean $\mu$ over long $H$. | Constant or linear trend extrapolation. | Linear / logistic trend extrapolation. | Multi-step autoregressive error accumulation. | **Direct multi-horizon projection** (No error accumulation). |
| **Uncertainty Calibration** | Exact analytical Gaussian intervals. | Exact state-space prediction bounds. | Bayesian MCMC / MAP uncertainty bands. | Monte Carlo sample rollouts from likelihood. | Quantile loss heads / Conformal prediction. |
| **Cold-Start Series** | Zero capability (Needs historical fit). | Zero capability (Needs historical fit). | Zero capability (Needs historical fit). | **Strong** (Generalizes across related series). | **State-of-the-Art Strong** (Zero-shot forecasting). |

### Prescriptive Guidelines: When to Use What
- **Use SARIMAX / ETS**: When forecasting high-stakes individual macroeconomic, financial, or demographic time series with high interpretability requirements and auditability (e.g., central bank inflation forecasts, actuarial claims).
- **Use Prophet**: When non-technical stakeholders require rapid capacity forecasting with prominent irregular holidays, multiple human-understandable change points, and robust handling of missing sensor telemetry.
- **Use N-BEATS / PatchTST**: For large-scale enterprise supply chain demand forecasting, data center server electricity loads, and cloud resource provisioning where millions of interrelated time series share underlying temporal dynamics.

---

## Failure Modes, Edge Cases & Antipatterns

### Diagnostic and Remediation Matrix

| Failure Mode / Edge Case | Root Cause | Observable Symptom | Diagnostic & Detection Method | Mitigation Strategy |
| :--- | :--- | :--- | :--- | :--- |
| **Lookahead Feature Leakage** | Computing rolling features using centered windows (`center=True`) or including $y_t$ in target predictors. | Near-zero training and validation RMSE ($R^2 \approx 0.999$), followed by complete failure in production. | Audit all feature pipeline transformations. Check if shifting features forward reveals identical correlation. | Enforce causal pipeline checks: lag all rolling features by at least 1 step (`df.shift(1).rolling(w).mean()`). |
| **Structural Breaks & Regime Shifts** | Macroeconomic shocks (COVID-19 pandemic, regulatory shifts) fundamentally alter underlying data generation. | Historical patterns fail completely; models predict massive pre-shock volumes. | Execute the **Chow Test** for parameter stability; monitor CUSUM (Cumulative Sum) charts on forecast errors. | Apply change-point detection; down-weight or truncate pre-break training history; retrain with adaptive discount factors. |
| **Recursive Error Accumulation** | Using an autoregressive 1-step model rolled forward $H$ times: $\hat{y}_{t+2} = f(\hat{y}_{t+1})$. | Forecast errors compound exponentially with horizon $H$; long-range predictions blow up or collapse. | Compare recursive rollout RMSE across horizon steps $h \in \{1, \dots, H\}$. | Switch to **Direct Multi-Horizon Forecasting** (independent models for each horizon $h$) or PatchTST direct heads. |
| **Spurious Regression on Non-Stationary Series** | Regressing two independent random walks against each other. | High $t$-statistics and $R^2 \approx 0.95$ on completely unrelated series (e.g., US cheese consumption vs. engineering PhDs). | Perform ADF tests on raw series and residuals. If residuals are non-stationary, regression is spurious! | Difference both series until stationary before estimating regression relationships; test for **Cointegration (Engle-Granger)**. |
| **Intermittent / Zero-Inflated Demand Collapse** | Standard Gaussian MSE loss applied to sparse spare-parts demand (series is 0 for 95% of days, then 50 units). | Model outputs continuous decimal values ($0.12$ units) that are practically useless for warehouse stocking. | Calculate the percentage of zero observations. If $> 40\%$, Gaussian assumptions fail. | Switch to **Croston's Method**, Syntetos-Boylan Approximation (SBA), or Negative Binomial / Zero-Inflated Poisson DeepAR. |

---

## Senior-Level System Design & Staff Interview Questions

### Scenario 1: High-Frequency Volatility Forecasting & Intraday Value-at-Risk (Algorithmic Deep-Dive)
**Prompt**: You are the Quantitative Research Lead designing an intraday volatility forecasting engine for an equity options market-making desk. The desk requires forecasts of annualized return volatility $\sigma_{t+h}$ over rolling 5-minute, 30-minute, and 1-day horizons across 3,000 liquid equities. The system must update dynamically on every order book tick, handle market microstructure noise (bid-ask bounce), and compute real-time 99% Value-at-Risk (VaR). Formulate the econometric and deep learning architecture, explain why naive squared returns fail, and detail your volatility proxy.

#### Rigorous Staff Solution:
1. **Volatility Proxy Selection & Microstructure Noise**:
   - A naive proxy like squared close-to-close returns $r_t^2$ is an extremely noisy estimator of instantaneous volatility (signal-to-noise ratio is notoriously low).
   - We utilize **Realized Volatility (RV)** calculated from high-frequency sub-sampled intraday returns:
     $$ \text{RV}_t = \sum_{j=1}^M r_{t, j}^2 $$
   - To eliminate bid-ask bounce and microstructural friction at tick frequencies, we deploy the **Realized Kernel (Barndorff-Nielsen et al.)**:
     $$ K(X) = \gamma_0 + 2 \sum_{h=1}^H k\left(\frac{h-1}{H}\right) \gamma_h $$
     utilizing a Parzen kernel weight $k(x)$ that guarantees non-negative, consistent volatility estimates under noise.
2. **Algorithmic Engine: The HAR-RV (Heterogeneous Autoregressive) Model**:
   - Financial volatility exhibits multi-scale long memory (traders operate over daily, weekly, and monthly horizons).
   - The Corsi (2009) HAR-RV model formalizes this as an additive cascade:
     $$ \text{RV}_{t+1d}^{(d)} = c + \beta^{(d)} \text{RV}_t^{(d)} + \beta^{(w)} \text{RV}_t^{(w)} + \beta^{(m)} \text{RV}_t^{(m)} + \varepsilon_{t+1} $$
     where $\text{RV}_t^{(w)} = \frac{1}{5} \sum_{i=0}^4 \text{RV}_{t-i}$ and $\text{RV}_t^{(m)} = \frac{1}{22} \sum_{i=0}^{21} \text{RV}_{t-i}$.
   - We extend this to an asymmetric **GJR-GARCH / HAR-Q** framework to capture the **Leverage Effect** (negative equity returns induce higher volatility spikes than positive returns).
3. **Real-Time Intraday VaR & Fat-Tail Calibration**:
   Under Gaussian assumptions, 99% VaR is $\text{VaR}_{0.99} = 2.326 \cdot \hat{\sigma}_t$. Financial asset returns exhibit severe excess kurtosis (fat tails). We model innovations via a **Skewed Student's $t$-Distribution**:
   $$ \text{VaR}_{1-\alpha}(t) = \mu_t + t_{\nu, \lambda}^{-1}(\alpha) \cdot \hat{\sigma}_t $$
   where degrees of freedom $\nu \approx 4.5$ accurately prices extreme 4-sigma black swan crash probabilities.

---

### Scenario 2: Global Cloud Infrastructure Server Fleet Demand Forecasting (System Design)
**Prompt**: A global hyperscale cloud provider operates 5 million physical servers across 40 geographic regions. You are architecting the multi-horizon capacity forecasting system predicting CPU, memory, and power consumption over:
- Tactical horizon: Next 1 hour (auto-scaling virtual machine clusters).
- Strategic horizon: Next 12 months (hardware procurement and supply chain ordering).
Design the distributed data ingestion, hierarchical reconciliation, model architecture, and fail-safe operational deployment.

#### Rigorous Staff Solution:
1. **Decoupled Multi-Horizon Architectural Topology**:
   - **Tactical Tier (1 hour, 1-minute resolution)**: Low-latency streaming state-space model (Kalman Filter / Online Exponential Smoothing) running co-located in regional edge clusters. Processing latency $< 50\text{ ms}$; updates directly on live Prometheus / Kafka telemetry.
   - **Strategic Tier (12 months, daily/weekly resolution)**: Global Deep Neural Architecture (**PatchTST / N-BEATS**) trained weekly on historical telemetry across all 5 million nodes. Incorporates global customer commit contracts, enterprise growth pipelines, and seasonal holiday spikes.

```mermaid
flowchart LR
    subgraph RegionalEdge ["Regional Edge Clusters (40 Regions)"]
        Prometheus["Server Telemetry Stream<br>(CPU / RAM / Power)"] --> LocalKalman["Streaming State-Space / Kalman<br>(Sub-50ms Tactical Forecast: 1 Hour)"]
        LocalKalman --> AutoScaler["K8s Cluster Auto-Scaler"]
        Prometheus -.->|Hourly S3 Dump| DataLake["Central Data Lakehouse<br>(Apache Iceberg)"]
    end

    subgraph CentralCluster ["Central Capacity Planning Cluster"]
        DataLake --> GlobalPatchTST["Global PatchTST Deep Engine<br>(Strategic Forecast: 12 Months)"]
        GlobalPatchTST --> BaseForecasts["Unreconciled Regional Forecasts"]
        BaseForecasts --> MinTReconcile["Hierarchical MinT Reconciliation<br>(Global = Sum of Regions = Sum of Racks)"]
        MinTReconcile --> ProcurementPlan["Supply Chain Hardware Procurement"]
    end
```

2. **Hierarchical Reconciliation Pipeline**:
   - The infrastructure hierarchy forms an aggregation tree: $\text{Global Fleet} \to \text{Regions (40)} \to \text{Availability Zones (120)} \to \text{Data Centers} \to \text{Server Racks}$.
   - Independent neural predictions at the datacenter level are reconciled with regional procurement budgets using **MinT Optimal Reconciliation**:
     $$ \tilde{\mathbf{y}}_t = \mathbf{S} (\mathbf{S}^T \hat{\mathbf{W}}^{-1} \mathbf{S})^{-1} \mathbf{S}^T \hat{\mathbf{W}}^{-1} \hat{\mathbf{y}}_t $$
   - Guarantees zero internal accounting discrepancies: regional power allocations exactly match physical rack transformer limits.
3. **Continuous Evaluation & Automated Champion-Challenger Gating**:
   - Models run in **Shadow Mode** for 14 days before taking authority over procurement orders.
   - Evaluated using **Weighted Absolute Percentage Error (WAPE)** and **Pinball Quantile Loss**:
     $$ \text{WAPE} = \frac{\sum_i |y_i - \hat{y}_i|}{\sum_i y_i} $$
   - Asymmetric cost matrix: under-forecasting capacity triggers customer VM allocation outages ($10\times$ penalty cost compared to over-forecasting excess server idle power).

---

### Staff Candidate Evaluation Rubric

| Assessment Dimension | Junior Answer | Senior Answer | Staff / Principal Answer |
| :--- | :--- | :--- | :--- |
| **Mathematical Foundations** | Mentions ARIMA and moving averages. Cannot write the mathematical equation for stationarity or ADF test. | Formally defines weak covariance stationarity, ACF/PACF, and ARIMA differencing polynomials $\phi(B)(1-B)^d$. | Derives the Dickey-Fuller unit root regression and Dickey-Fuller non-standard asymptotic distributions. Proves the SSOE state-space formulation for ETS models. |
| **Feature Engineering & Leakage** | Proposes standard K-fold cross-validation and raw rolling averages without lag offsets. | Recognizes lookahead leakage; mandates expanding window cross-validation and lag shifts (`shift(1)`). | Dissects microstructural noise, spurious regression on non-stationary variables, and cointegration. Designs Fourier cyclic encodings for complex multi-seasonal periods. |
| **System Design & Enterprise Scale** | Suggests fitting a separate Python ARIMA model in a for-loop for 5 million time series. | Proposes global deep learning models (DeepAR) to learn cross-series representations on a GPU cluster. | Designs dual-tier decoupled systems (Tactical Streaming Kalman edge vs Strategic Global PatchTST). Implements MinT hierarchical reconciliation ensuring global mathematical consistency. |

---

## Laboratory Walkthrough & Notebook Companion Guide

The companion notebook for this module is located at:
`curriculum/deep_dives/notebooks/CS-55_time_series_forecasting.ipynb`

### Laboratory Overview & Experimental Setup
The computational laboratory provides a 100% self-contained, reproducible environment implementing classical and modern time series forecasting engines from scratch in pure NumPy and standard libraries.

1. **Synthetic Multi-Component Time Series Engine**:
   - Generates realistic temporal trajectories combining:
     - Linear and quadratic secular trends: $T_t = 0.05 t + 0.0002 t^2$.
     - Multi-scale dual seasonality: Daily ($P_1 = 7$) and Monthly ($P_2 = 30$) harmonics.
     - Autoregressive ARMA noise: $\varepsilon_t = 0.6 \varepsilon_{t-1} + \eta_t$.
     - Discrete structural regime shift at $t = 700$.
2. **From-Scratch Algorithmic Implementations in Pure NumPy**:
   - **Classical Decomposition**: Moving average filter extraction of trend and multiplicative seasonal indices.
   - **Econometric Diagnostics**: Autocorrelation Function (ACF) and backward differencing engines.
   - **Holt's Linear Trend Exponential Smoothing**: Recursive state updates for level $l_t$ and growth $b_t$.
   - **Auto-Regressive AR(p) Closed-Form OLS Solver**: Solving Yule-Walker / OLS lag equations.
3. **Empirical Diagnostics & Visualizations**:
   - **Classical Component Breakdown**: Visualizing isolated Trend, Seasonal, and Residual signals.
   - **ACF Correlogram**: Diagnosing temporal decay and seasonal lag spikes.
   - **Multi-Step Forecast Trajectory**: Comparing Exponential Smoothing against ground-truth future horizon with prediction intervals.
   - **Walk-Forward Validation Error Distribution**: Evaluating out-of-sample RMSE across expanding temporal horizons.
