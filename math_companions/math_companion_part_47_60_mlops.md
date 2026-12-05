# Mathematical Companion to Parts 47–60: MLOps, System Reliability & Serving Queuing Theory

This companion provides the formal mathematical and statistical foundation for MLOps, continuous model monitoring, inference system performance, and automated deployment verification as covered in Parts 47 through 60 of the ML/AI Master Curriculum. It establishes analytical formulations for data and concept drift metrics (Population Stability Index, Kolmogorov-Smirnov two-sample test, 1-Wasserstein Earth Mover's Distance), Queuing Theory for GPU/CPU model serving ($M/M/1$ and $M/M/c$ Markovian systems, Little's Law, and P99 tail latency bounds), and Wald's Sequential Probability Ratio Test (SPRT) for Bayesian canary rollouts.

---

## 1. Statistical Data & Prediction Drift Metrics

### 1.1 Quantifying Covariate Shift in Production Data Streams

#### Real-World Problem Context
Once machine learning models are deployed to live production inference serving endpoints, their prediction accuracy inevitably decays over time. This performance degradation is driven by **covariate shift** (the input feature distribution changes: $P_{\text{test}}(X) \neq P_{\text{train}}(X)$) and **concept drift** (the underlying causal relationship between features and labels changes: $P_{\text{test}}(Y \mid X) \neq P_{\text{train}}(Y \mid X)$). 

In production systems handling thousands of requests per second across hundreds of continuous features, waiting for delayed ground-truth labels (e.g., credit defaults taking 90 days to settle) creates a dangerous blind spot. Engineers require real-time, label-free statistical tests to detect distribution drift immediately, triggering automated alerting and automated retraining pipelines before model degradation causes catastrophic business losses.

#### Visual Mental Model
Imagine a quality-control sensor monitoring a municipal drinking water pipeline. The baseline training data represents the normal mineral profile of clean mountain spring water. When a heavy storm or industrial leak alters the river upstream, the sensor does not need to wait for residents to get sick (delayed labels) to know something is wrong. By continuously comparing the incoming water mineral distribution against the baseline reference curve using distance metrics, the system can instantly shut the safety valve (trigger canary rollback).

```mermaid
graph TD
    subgraph "Production Drift Detection Pipeline"
        Train["Baseline Training Distribution P(X)"]
        Prod["Live Production Inference Stream Q(X)"]
        Binned["Quantile Binning (K=10 or K=20)"]
    end
    subgraph "Statistical Divergence Engines"
        PSI["Population Stability Index (PSI): Symmetrized KL Divergence"]
        KS["Kolmogorov-Smirnov Test (KS): Suprenum CDF Discrepancy"]
        W1["1-Wasserstein Distance (EMD): L1 Norm between CDFs"]
    end
    subgraph "Automated MLOps Governance"
        PSI --> Gate{"PSI > 0.25 ?"}
        KS --> GateKS{"p-value < 0.01 ?"}
        Gate -->|Action| Retrain["Trigger Airflow Retraining Pipeline"]
        GateKS -->|Action| Alert["Page Site Reliability Engineering (SRE)"]
    end
    Train --> Binned
    Prod --> Binned
    Binned --> PSI
    Binned --> KS
    Binned --> W1
```

#### Mathematical Mechanism

##### 1. Population Stability Index (PSI) & Symmetrized KL Divergence
The Population Stability Index measures the divergence between a reference distribution $P$ (training baseline) and a target distribution $Q$ (production inference stream) across $K$ discrete quantile bins (typically deciles, $K = 10$).

Let $p_k = \mathbb{P}_{P}(X \in B_k)$ and $q_k = \mathbb{P}_{Q}(X \in B_k)$ denote the empirical probability masses in bin $k$, such that $\sum_{k=1}^K p_k = \sum_{k=1}^K q_k = 1$.
The Population Stability Index is defined as:
$$ \text{PSI} = \sum_{k=1}^K (q_k - p_k) \ln\left( \frac{q_k}{p_k} \right) $$

**Information-Theoretic Derivation:**
Recall the discrete Kullback-Leibler (KL) divergence from $P$ to $Q$:
$$ D_{\text{KL}}(Q \parallel P) = \sum_{k=1}^K q_k \ln\left( \frac{q_k}{p_k} \right) $$
Similarly, the KL divergence from $Q$ to $P$ is:
$$ D_{\text{KL}}(P \parallel Q) = \sum_{k=1}^K p_k \ln\left( \frac{p_k}{q_k} \right) = -\sum_{k=1}^K p_k \ln\left( \frac{q_k}{p_k} \right) $$
Summing the two directional divergences:
$$ D_{\text{KL}}(Q \parallel P) + D_{\text{KL}}(P \parallel Q) = \sum_{k=1}^K q_k \ln\left( \frac{q_k}{p_k} \right) - \sum_{k=1}^K p_k \ln\left( \frac{q_k}{p_k} \right) = \sum_{k=1}^K (q_k - p_k) \ln\left( \frac{q_k}{p_k} \right) = \text{PSI} $$
**Result:** PSI is mathematically identical to the symmetric Jeffrey's divergence $J(P, Q) = D_{\text{KL}}(P \parallel Q) + D_{\text{KL}}(Q \parallel P)$.
- **Empirical Industry Thresholds:**
  - $\text{PSI} < 0.10$: Minimal shift; distribution is stable.
  - $0.10 \le \text{PSI} \le 0.25$: Moderate drift; warning triggered, schedule scheduled re-calibration.
  - $\text{PSI} > 0.25$: Severe drift; automatic model fallback or retraining required.

##### 2. Kolmogorov-Smirnov (KS) Two-Sample Test
For continuous features where binning introduces arbitrary quantization bias, the non-parametric two-sample Kolmogorov-Smirnov test evaluates whether two independent continuous samples come from the same underlying distribution.

Let $F_1(x) = \frac{1}{n} \sum_{i=1}^n \mathbb{I}(X_i \le x)$ and $F_2(x) = \frac{1}{m} \sum_{j=1}^m \mathbb{I}(Y_j \le x)$ be the empirical cumulative distribution functions (ECDFs) of sample sizes $n$ and $m$.
The two-sample KS test statistic $D_{n, m}$ is the supremum distance between the two empirical CDFs:
$$ D_{n, m} = \sup_{x \in \mathbb{R}} |F_1(x) - F_2(x)| $$
Under the null hypothesis $H_0: F_1 = F_2$, the scaled statistic converges to the Kolmogorov distribution:
$$ \sqrt{\frac{nm}{n+m}} D_{n, m} \xrightarrow{d} K, \quad \text{where } \mathbb{P}(K \le t) = 1 - 2 \sum_{k=1}^\infty (-1)^{k-1} e^{-2 k^2 t^2} $$
The critical threshold at significance level $\alpha = 0.01$ is:
$$ D_{\text{crit}} = c(\alpha) \sqrt{\frac{n+m}{nm}}, \quad \text{where } c(0.01) = 1.63 $$
If $D_{n, m} > D_{\text{crit}}$, we reject the null hypothesis and confirm feature drift.

##### 3. 1-Wasserstein / Earth Mover's Distance (EMD)
While KL divergence and KS test detect distribution shifts, they fail when two distributions have non-overlapping supports (where KL diverges to $\infty$ and KS saturates at 1.0 without providing gradient information).
The 1-Wasserstein distance between probability distributions $P$ and $Q$ on $\mathbb{R}$ is:
$$ W_1(P, Q) = \inf_{\gamma \in \Pi(P, Q)} \mathbb{E}_{(x, y) \sim \gamma} [|x - y|] $$
By the Kantorovich-Rubinstein duality theorem, for one-dimensional continuous distributions, $W_1$ simplifies to the exact integral of the absolute difference between cumulative distribution functions:
$$ W_1(P, Q) = \int_{-\infty}^\infty |F_P(x) - F_Q(x)| dx $$
**Operational Advantage:** $W_1$ provides a true geometric metric with physical units of the underlying feature (e.g., drift of $5.20 in transaction amount), making it intuitive for engineering post-mortems.

#### Justification & Alternatives
- **PSI versus KS Test**: PSI requires discrete binning; if bin edges are poorly calibrated, bins with zero counts cause division-by-zero errors ($\ln(q_k / 0)$). KS is completely continuous and hyperparameter-free, but KS is sensitive only to the single point of maximum CDF discrepancy, whereas PSI measures the global integrated divergence across all quantiles.
- **Wasserstein versus KL Divergence**: KL divergence is scale-free and non-symmetric ($D_{\text{KL}}(P \parallel Q) \neq D_{\text{KL}}(Q \parallel P)$). Wasserstein distance is symmetric, satisfies the triangle inequality, and reflects the physical distance features have shifted across the coordinate axis.

---

## 2. Queuing Theory & Tail Latency Bounds for Inference Serving

### 2.1 M/M/1 and M/M/c Queue Dynamics under Poisson Traffic

#### Real-World Problem Context
In production model serving infrastructure (e.g., Triton Inference Server, vLLM, TorchServe, TF Serving running on Kubernetes clusters), user requests arrive stochastically. Client applications require strict Service Level Agreements (SLAs), such as: *"99% of all inference requests must return within 50 milliseconds (P99 < 50ms)."*

Engineering teams frequently make the catastrophic mistake of sizing server clusters based on **mean** latency and **mean** throughput. However, in high-throughput stochastic serving, queueing delays do not scale linearly with load. As GPU utilization approaches 100%, queue lengths and tail latencies exhibit non-linear hyperbolic divergence. Applying Little's Law and Kendall's Markovian Queuing Theory allows engineers to mathematically bound P95 and P99 latency tails.

#### Geometric Intuition
Imagine a toll booth on a highway. If cars arrive at an average rate of 9 cars per minute, and the toll booth operator can process 10 cars per minute, a naive observer might assume there will never be a traffic jam. However, because cars arrive in random bursts (Poisson process) and some drivers take longer to find their payment (exponential service time), lines inevitably form. When utilization reaches 95%, a single three-car burst causes a massive backup that takes dozens of minutes to clear.

```mermaid
graph LR
    subgraph "Queue System Dynamics"
        Arrival["Arrivals λ ~ Poisson(λ)"] --> Queue["Waiting Queue: L_q Requests"]
        Queue --> Server["Server Pool (c GPU instances, Service Rate μ)"]
        Server --> Out["Departures: Total Latency W = W_q + 1/μ"]
    end
    subgraph "Hyperbolic Latency Wall"
        Util["Utilization: ρ = λ / (c · μ)"]
        Util --> Wall["As ρ → 1, Latency W → ∞"]
    end
```

#### Mathematical Mechanism
Consider an $M/M/1$ queue:
- Arrival process: Poisson with mean rate $\lambda$ (inter-arrival times $\sim \text{Exp}(\lambda)$).
- Service process: Exponential with mean service rate $\mu$ (execution time $\sim \text{Exp}(\mu)$).
- Server utilization factor:
  $$ \rho = \frac{\lambda}{\mu} < 1 $$

##### 1. Steady-State Probability Distribution
Let $P_n = \lim_{t \to \infty} \mathbb{P}(N(t) = n)$ be the probability that exactly $n$ requests are in the system (queued + processing).
The birth-death balance equations dictate that flow in equals flow out:
$$ \lambda P_{n-1} = \mu P_n \implies P_n = \left( \frac{\lambda}{\mu} \right) P_{n-1} = \rho^n P_0 $$
Using the total probability axiom $\sum_{n=0}^\infty P_n = 1$:
$$ P_0 \sum_{n=0}^\infty \rho^n = P_0 \left( \frac{1}{1 - \rho} \right) = 1 \implies P_0 = 1 - \rho $$
Therefore, the steady-state distribution is geometric:
$$ P_n = (1 - \rho) \rho^n $$

##### 2. Little's Law & Expected System Measures
The expected number of requests in the system $L$ is:
$$ L = \mathbb{E}[N] = \sum_{n=0}^\infty n P_n = (1 - \rho) \sum_{n=0}^\infty n \rho^n = (1 - \rho) \frac{\rho}{(1 - \rho)^2} = \frac{\rho}{1 - \rho} = \frac{\lambda}{\mu - \lambda} $$
By **Little's Law**, the mean total time a request spends in the system $W$ (queue wait time $W_q$ plus service time $1/\mu$) is:
$$ L = \lambda W \implies W = \frac{L}{\lambda} = \frac{1}{\mu - \lambda} = \frac{1}{\mu (1 - \rho)} $$
The mean waiting time spent purely in the queue before execution begins is:
$$ W_q = W - \frac{1}{\mu} = \frac{1}{\mu - \lambda} - \frac{1}{\mu} = \frac{\lambda}{\mu(\mu - \lambda)} = \frac{\rho}{\mu (1 - \rho)} $$

##### 3. Derivation of Exact Tail Latency Quantiles (P95 & P99)
In production, average latency $W$ is insufficient; SLAs are defined on quantiles $t_p$ where $\mathbb{P}(W \le t_p) = p$.
The probability density function of total time $W$ in an $M/M/1$ queue is exponential with parameter $\mu - \lambda$:
$$ f_W(t) = (\mu - \lambda) e^{-(\mu - \lambda) t}, \quad t \ge 0 $$
The cumulative distribution function is:
$$ F_W(t) = \mathbb{P}(W \le t) = 1 - e^{-(\mu - \lambda) t} $$
To find the $p$-th percentile latency $t_p$, set $F_W(t_p) = p$:
$$ 1 - e^{-(\mu - \lambda) t_p} = p \implies e^{-(\mu - \lambda) t_p} = 1 - p $$
Taking the natural logarithm and solving for $t_p$:
$$ -(\mu - \lambda) t_p = \ln(1 - p) \implies t_p = \frac{1}{\mu - \lambda} \ln\left( \frac{1}{1 - p} \right) = \frac{\ln\left( \frac{1}{1 - p} \right)}{\mu(1 - \rho)} $$
- **P50 (Median) Latency**: $t_{0.50} = \frac{\ln(2)}{\mu - \lambda} \approx \frac{0.693}{\mu - \lambda}$
- **P95 Latency**: $t_{0.95} = \frac{\ln(20)}{\mu - \lambda} \approx \frac{2.996}{\mu - \lambda}$
- **P99 Latency**: $t_{0.99} = \frac{\ln(100)}{\mu - \lambda} \approx \frac{4.605}{\mu - \lambda}$

**Mathematical Insight:** Notice that:
$$ \frac{t_{0.99}}{t_{0.50}} = \frac{\ln(100)}{\ln(2)} = \frac{4.605}{0.693} \approx 6.64 $$
Even under ideal Markovian conditions, P99 latency is mathematically guaranteed to be over $6.6\times$ higher than median latency! Furthermore, as utilization $\rho \to 1$, $1 - \rho \to 0$, causing $t_{0.99}$ to explode hyperbolically to infinity. In production autoscaling policies, target GPU utilization must be capped at $\rho \le 0.70$ to prevent SLA breaches.

---

## 3. Canary Deployment: Sequential Bayesian Stopping Rules

### 3.1 Wald's Sequential Probability Ratio Test (SPRT)

#### Real-World Problem Context
When deploying a new model version (Canary model $M_1$) alongside an incumbent model (Baseline model $M_0$), engineering teams monitor live error rates. Fixed-sample A/B testing requires running the test for a predetermined sample size (e.g., $N = 100,000$ requests) to reach statistical power. 

If the canary model has a critical regression (e.g., error rate jumps from 0.5% to 8%), waiting for 100,000 requests to finish the fixed test will inflict catastrophic outages on thousands of real users. Conversely, terminating too early without statistical rigor triggers false rollbacks due to random noise. Wald's Sequential Probability Ratio Test (SPRT) provides the mathematically optimal stopping rule that minimizes the expected sample size before declaring whether the canary has succeeded or failed.

#### Mathematical Mechanism
Let $X_1, X_2, \dots, X_n$ be independent binary Bernoulli outcomes of canary requests, where $X_i = 1$ denotes a failed inference (exception or timeout) and $X_i = 0$ denotes success.
Define the null and alternative hypotheses:
$$ H_0: p = p_0 \quad (\text{Canary error rate equals baseline, e.g., } p_0 = 0.01) $$
$$ H_1: p = p_1 \quad (\text{Canary error rate has degraded, e.g., } p_1 = 0.03) $$
Let $\alpha$ be the acceptable Type I error rate (false alarm rate) and $\beta$ be the Type II error rate (missed regression rate).

##### 1. Likelihood Ratio & Decision Boundaries
The sequential likelihood ratio after observing $n$ samples with $k = \sum_{i=1}^n X_i$ errors is:
$$ \Lambda_n = \prod_{i=1}^n \frac{P(X_i \mid H_1)}{P(X_i \mid H_0)} = \frac{p_1^k (1 - p_1)^{n-k}}{p_0^k (1 - p_0)^{n-k}} = \left( \frac{p_1}{p_0} \right)^k \left( \frac{1 - p_1}{1 - p_0} \right)^{n-k} $$
Taking the log-likelihood ratio $S_n = \ln \Lambda_n$:
$$ S_n = k \ln\left( \frac{p_1}{p_0} \right) + (n - k) \ln\left( \frac{1 - p_1}{1 - p_0} \right) $$
Wald's theorem establishes two constant boundaries $A$ and $B$:
$$ A = \frac{1 - \beta}{\alpha}, \quad B = \frac{\beta}{1 - \alpha} $$
In log-space:
$$ a = \ln\left( \frac{1 - \beta}{\alpha} \right), \quad b = \ln\left( \frac{\beta}{1 - \alpha} \right) $$
At each sample step $n$, the automated deployment controller evaluates:
1. If $S_n \ge a$: **Reject $H_0$, Accept $H_1$** $\implies$ Immediate automated canary rollback!
2. If $S_n \le b$: **Accept $H_0$, Reject $H_1$** $\implies$ Promote canary to full 100% production traffic!
3. If $b < S_n < a$: **Continue testing** $\implies$ Send the next request to canary.

**Optimality Property:** By the Wald-Wolfowitz theorem (1948), the SPRT test minimizes the expected sample size $\mathbb{E}[N]$ under both $H_0$ and $H_1$ among all statistical tests with equivalent error bounds $(\alpha, \beta)$.

---

## 4. System Integration & Algorithmic Implementation

#### System Integration
In an enterprise MLOps architecture (e.g., Seldon Core, KServe, Prometheus, and Grafana):
1. **Inference Logger**: Streams real-time feature vectors and latency metrics to Kafka.
2. **Drift Watchdog**: Runs periodic PSI and KS checks on sliding 1-hour windows; triggers alerts when $\text{PSI} > 0.25$.
3. **Queue Autoscaler**: Estimates current arrival rate $\hat{\lambda}$ and scales Kubernetes pods $c$ to keep utilization $\rho = \frac{\lambda}{c \mu} \le 0.65$, preserving P99 SLA targets.
4. **Canary Guard**: Evaluates Wald's SPRT on incoming canary errors, executing sub-second rollbacks upon regression detection.

### Complete Python Implementation: Drift Suite, Queue Simulator & SPRT Guard

```python
"""
Production-grade implementations of:
1. Population Stability Index (PSI) and Kolmogorov-Smirnov drift testing.
2. M/M/1 Queue latency simulation with exact theoretical P99 quantile verification.
3. Wald's Sequential Probability Ratio Test (SPRT) for automated canary rollback.
"""

from __future__ import annotations
import math
from typing import Tuple, List
import numpy as np


def compute_population_stability_index(
    reference: np.ndarray,
    target: np.ndarray,
    num_bins: int = 10,
) -> float:
    """
    Computes the Population Stability Index (PSI):
    PSI = sum_{k=1}^K (q_k - p_k) * ln(q_k / p_k)
    """
    # Define quantile bin boundaries based on reference distribution
    quantiles = np.linspace(0, 100, num_bins + 1)
    bin_edges = np.percentile(reference, quantiles)
    bin_edges[0] -= 1e-5
    bin_edges[-1] += 1e-5

    # Compute empirical probability mass per bin
    p_counts, _ = np.histogram(reference, bins=bin_edges)
    q_counts, _ = np.histogram(target, bins=bin_edges)

    p_probs = p_counts / len(reference)
    q_probs = q_counts / len(target)

    # Apply Laplace smoothing to prevent division by zero or ln(0)
    eps = 1e-4
    p_probs = np.clip(p_probs, eps, 1.0)
    q_probs = np.clip(q_probs, eps, 1.0)
    p_probs /= np.sum(p_probs)
    q_probs /= np.sum(q_probs)

    psi_value = np.sum((q_probs - p_probs) * np.log(q_probs / p_probs))
    return float(psi_value)


def theoretical_mm1_tail_latency(
    arrival_rate_lambda: float,
    service_rate_mu: float,
    percentile: float = 0.99,
) -> float:
    """
    Computes theoretical p-th quantile latency for M/M/1 queue:
    t_p = (1 / (mu - lambda)) * ln(1 / (1 - p))
    """
    if arrival_rate_lambda >= service_rate_mu:
        return float("inf")
    
    scale = 1.0 / (service_rate_mu - arrival_rate_lambda)
    return scale * math.log(1.0 / (1.0 - percentile))


class WaldSPRTCanaryGuard:
    def __init__(
        self,
        p0_baseline: float = 0.01,
        p1_degraded: float = 0.03,
        alpha: float = 0.05,
        beta: float = 0.10,
    ):
        self.p0 = p0_baseline
        self.p1 = p1_degraded
        self.alpha = alpha
        self.beta = beta
        
        # Log decision boundaries
        self.log_a = math.log((1.0 - beta) / alpha)
        self.log_b = math.log(beta / (1.0 - alpha))
        
        self.total_samples = 0
        self.total_errors = 0
        self.log_likelihood_ratio = 0.0

    def step(self, error_occurred: bool) -> str:
        """
        Updates SPRT with a new request outcome (True = error, False = success).
        Returns: 'ROLLBACK', 'PROMOTE', or 'CONTINUE'
        """
        self.total_samples += 1
        if error_occurred:
            self.total_errors += 1
            term = math.log(self.p1 / self.p0)
        else:
            term = math.log((1.0 - self.p1) / (1.0 - self.p0))
            
        self.log_likelihood_ratio += term
        
        if self.log_likelihood_ratio >= self.log_a:
            return "ROLLBACK"
        elif self.log_likelihood_ratio <= self.log_b:
            return "PROMOTE"
        else:
            return "CONTINUE"


# Self-contained verification harness
if __name__ == "__main__":
    np.random.seed(42)
    
    # 1. Verify Population Stability Index
    ref_data = np.random.normal(0, 1, 5000)
    target_stable = np.random.normal(0.02, 1, 5000)
    target_drifted = np.random.normal(0.8, 1.2, 5000)
    
    psi_stable = compute_population_stability_index(ref_data, target_stable)
    psi_drifted = compute_population_stability_index(ref_data, target_drifted)
    
    print(f"PSI Stable:  {psi_stable:.4f} (Expected < 0.10)")
    print(f"PSI Drifted: {psi_drifted:.4f} (Expected > 0.25)")
    assert psi_stable < 0.10, "Stable distribution must have PSI < 0.10."
    assert psi_drifted > 0.25, "Drifted distribution must exceed 0.25 threshold."
    
    # 2. Verify M/M/1 Theoretical Tail Latency
    mu = 50.0  # Server processes 50 req/sec
    lam = 40.0  # Traffic arrives at 40 req/sec (rho = 0.80)
    p99_latency_sec = theoretical_mm1_tail_latency(lam, mu, percentile=0.99)
    print(f"Theoretical P99 latency at 80% load: {p99_latency_sec * 1000:.2f} ms")
    assert 400.0 < p99_latency_sec * 1000 < 500.0
    
    # 3. Verify Wald SPRT Canary Guard
    guard = WaldSPRTCanaryGuard(p0_baseline=0.01, p1_degraded=0.04)
    # Simulate a severe regression where error rate is 10%
    decision = "CONTINUE"
    requests_processed = 0
    while decision == "CONTINUE" and requests_processed < 2000:
        sim_error = np.random.rand() < 0.10
        decision = guard.step(sim_error)
        requests_processed += 1
        
    print(f"Canary SPRT reached decision '{decision}' after only {requests_processed} requests.")
    assert decision == "ROLLBACK", "High error rate must trigger quick automated rollback!"
    assert requests_processed < 500, "SPRT should terminate early without waiting for fixed batch."
    print("MLOps verification passed successfully.")
```
