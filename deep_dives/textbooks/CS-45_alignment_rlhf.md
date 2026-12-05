# CS-45: LLM Alignment: SFT, RLHF, PPO & DPO

```yaml
topic_id: CS-45
topic_name: "LLM Alignment: SFT, RLHF, PPO & DPO"
curriculum_phase: "Phase 6: Modern AI & LLMs"
target_audience: "Staff AI Alignment Researchers, Foundation Model Engineers, Post-Training Architects"
estimated_reading_time: "55 minutes"
companion_notebook: "CS-45_alignment_rlhf.ipynb"
prerequisites: ["CS-13: Probability Theory", "CS-16: Information Theory", "CS-41: Attention & Transformers", "CS-42: Pretrained LLMs"]
```

---

## Executive Summary & High-Level Architecture

Pre-training an autoregressive language model on trillions of web tokens creates a raw, unaligned completion engine $\pi_{\text{base}}$. When prompted with *"How do I pick a lock?"*, a raw pre-trained base model might continue with another question, emit synthetic web forum advertisements, or generate malicious step-by-step instructions. The pre-training objective (minimizing cross-entropy loss over web text) optimizes for statistical imitation of internet prose—including its hallucinations, bias, and toxic artifacts—rather than human utility, safety, or intent.

To transform an unaligned base model into a reliable AI assistant, the modern post-training pipeline executes **LLM Alignment**. Alignment steers the model's policy toward the **HHH Criteria: Helpful, Harmless, and Honest**. 

The alignment stack progresses through three distinct tiers:
1. **Supervised Fine-Tuning (SFT):** Teaches the model dialog structure, conversational turn-taking, and instruction following via high-quality $(x, y)$ prompt-response pairs.
2. **Reinforcement Learning from Human Feedback (RLHF via PPO):** Trains an explicit parametric Reward Model $r_\psi(x, y)$ on human pairwise preferences, and uses Proximal Policy Optimization (PPO) with a KL-divergence penalty to maximize reward.
3. **Direct Preference Optimization (DPO):** An elegant mathematical breakthrough by Rafailov et al. (2023) that proves the optimal policy under KL-regularized reward has a closed-form analytical relationship, allowing direct policy optimization on pairwise preferences *without training an explicit reward model or running unstable reinforcement learning loops*.

### The ELI5 Mental Model

Imagine training an apprentice courtroom lawyer:
1. **Pre-training (Law School Library):** The apprentice reads all 500,000 legal textbooks in the national archives. They understand every legal term in Latin, but if you ask them a direct question, they quote random statutes indefinitely.
2. **Supervised Fine-Tuning (Moot Court Demonstration):** A senior partner gives them 1,000 pristine transcripts showing how a lawyer answers a judge's question clearly, politely, and succinctly. The apprentice learns the conversational format of a lawyer.
3. **RLHF / DPO (The Partner's Preference Review):** The apprentice writes two different legal briefs for a case. The senior partner marks Brief A as superior and Brief B as sloppy. Over hundreds of case comparisons, the apprentice absorbs the subtle nuances of persuasion, truthfulness, and courtroom ethics.

```mermaid
flowchart TD
    subgraph Stage1["1. Pre-training (Knowledge Acquisition)"]
        WebCorpus["Unlabeled Web Data (15T Tokens)"] --> PretrainLoop["Autoregressive Next-Token Objective: ℒ = -log P(x_t | x_<t)"]
        PretrainLoop --> BaseModel["Base Foundation Model π_base"]
    end

    subgraph Stage2["2. Supervised Fine-Tuning (Instruction Compliance)"]
        BaseModel --> SFTCorpus["Curated Instruction Pairs (Prompt x, Response y)"]
        SFTCorpus --> MaskedSFT["Loss Masked on User Prompts (ChatML Format)"]
        MaskedSFT --> SFTModel["SFT Model π_SFT (Reference Policy π_ref)"]
    end

    subgraph Stage3A["3A. Classical RLHF (PPO Pipeline)"]
        SFTModel --> PairwiseData["Preference Pairs: (x, y_chosen, y_rejected)"]
        PairwiseData --> RewardModel["Train Reward Model r_ψ via Bradley-Terry"]
        RewardModel --> PPO["PPO Actor-Critic Optimization with KL Penalty: β · D_KL(π_θ || π_ref)"]
    end

    subgraph Stage3B["3B. Modern Direct Preference Optimization (DPO)"]
        SFTModel & PairwiseData --> DPOCore["Direct Closed-Form Preference Objective\nℒ_DPO(θ; π_ref) = -𝔼[log σ(β log(π_θ/π_ref)_w - β log(π_θ/π_ref)_l)]"]
    end

    PPO --> AlignedPPO["Aligned Model π_θ (PPO)"]
    DPOCore --> AlignedDPO["Aligned Model π_θ (DPO)"]
```

---

## Motivation & First-Principles Intuition

### Why SFT Is Insufficient: The Limits of Imitation

Supervised Fine-Tuning (SFT) trains the model using standard cross-entropy loss on golden demonstrations: $\mathcal{L}_{\text{SFT}}(\theta) = -\sum_{t} \log \pi_\theta(y_t \mid x, y_{<t})$. While SFT successfully imparts conversational formatting (ChatML), it suffers from two fatal theoretical limitations:

1. **Objective Mismatch (Token Likelihood $\neq$ Response Quality):** Cross-entropy penalizes every token mistake equally. If a model generates a brilliant, nuanced 500-word medical diagnosis but uses a synonym for "hypertension", SFT assigns high loss. Conversely, if a model generates a hallucinated, lethal drug dosage with high syntactic fluency, SFT assigns low loss. SFT cannot optimize for global answer truthfulness or safety.
2. **Exposure Bias & Compounding Error Drifts:** In SFT, the model is trained with *Teacher Forcing* (conditioned on ground truth past tokens $y_{<t}$). At inference time, the model generates autoregressively, conditioned on its own past outputs. A single minor mistake drifts the model into out-of-distribution state space, where error compounds exponentially.

### The Breakthrough: Preference Optimization

Humans find it notoriously difficult to write pristine golden responses for complex tasks (e.g. writing a novel quantum algorithm). However, humans can effortlessly compare two proposed responses $y_1$ and $y_2$ and judge which is clearer, safer, and more helpful. **Preference optimization shifts the learning paradigm from generation imitation to discriminative comparative alignment.**

| Dimension | Supervised Fine-Tuning (SFT) | Reinforcement Learning (RLHF - PPO) | Direct Preference Optimization (DPO) |
| :--- | :--- | :--- | :--- |
| **Primary Data Required** | High-cost golden $(x, y)$ demonstrations | Unlabeled prompts $x$ + Reward Model $r_\psi$ | Static pairwise comparisons $(x, y_w, y_l)$ |
| **GPU Models in Memory** | 1 model ($\pi_\theta$) | **4 models** ($\pi_\theta, \pi_{\text{ref}}, V_\phi, r_\psi$) | **2 models** ($\pi_\theta, \pi_{\text{ref}}$) |
| **Algorithmic Stability** | Extremely Stable (Convex cross-entropy) | Highly Unstable (Hyperparameter sensitive, policy collapse)| Extremely Stable (Exact cross-entropy form) |
| **Inference Token Sampling** | Not required during training | Mandatory (Actor samples $y \sim \pi_\theta$ dynamically)| Zero sampling during training (Static data) |
| **Reward Hacking Risk** | Low (Prone to hallucination) | High (Actor exploits RM edge-case bugs) | Low (Bounded implicitly by reference policy) |
| **Compute Overhead** | Baseline ($1.0\times$) | Extremely High ($3.5\times - 6.0\times$ SFT FLOPs) | Low ($1.2\times$ SFT FLOPs) |

---

## First-Principles Mathematical Formulation

### 1. Mathematical Setup & Parameter Definitions

| Symbol | Definition | Canonical Domain |
| :--- | :--- | :--- |
| $x$ | User prompt / instruction | Token sequence in $V^*$ |
| $y_w, y_l$ | Preferred ("winning") and rejected ("losing") responses | Token sequences in $V^*$ |
| $\pi_\theta(y \mid x)$ | Parameterized policy model (the LLM being trained) | Probability distribution over $V^*$ |
| $\pi_{\text{ref}}(y \mid x)$ | Frozen reference policy (the checkpoint post-SFT) | Constant probability distribution |
| $r_\psi(x, y)$ | Scalar reward model | Function mapping $(x, y) \to \mathbb{R}$ |
| $\beta$ | Temperature parameter governing KL divergence constraint | Positive scalar $\beta \in [0.01, 0.5]$ |
| $\mathbb{D}_{\text{KL}}(\pi_\theta \parallel \pi_{\text{ref}})$ | Kullback-Leibler divergence from reference policy | Non-negative scalar $\ge 0$ |

### 2. Reward Modeling: The Bradley-Terry Preference Model

Given a pairwise preference dataset $\mathcal{D} = \{(x^{(i)}, y_w^{(i)}, y_l^{(i)})\}_{i=1}^M$, we assume human preferences are governed by a latent reward function $r^*(x, y)$ through the **Bradley-Terry (1952) model of pairwise comparisons**:

$$P(y_w \succ y_l \mid x) = \sigma\left(r^*(x, y_w) - r^*(x, y_l)\right) = \frac{1}{1 + \exp\left(-\left(r^*(x, y_w) - r^*(x, y_l)\right)\right)}$$

Where $\sigma(z) = \frac{1}{1 + e^{-z}}$ is the standard sigmoid function.
We parameterize the reward model as a transformer backbone with a scalar output projection head: $r_\psi(x, y) \in \mathbb{R}$. The parameters $\psi$ are optimized via negative log-likelihood (Binary Cross-Entropy):

$$\mathcal{L}_{\text{RM}}(\psi) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \left[ \log \sigma\left(r_\psi(x, y_w) - r_\psi(x, y_l)\right) \right]$$

### 3. The Classical RLHF Optimization Objective

Having trained the reward model $r_\psi$, the goal of policy optimization is to maximize expected reward on novel prompts $x \sim \mathcal{D}$ while preventing the policy from deviating excessively from the original SFT distribution $\pi_{\text{ref}}$:

$$\max_{\theta} \mathbb{E}_{x \sim \mathcal{D}, y \sim \pi_\theta(\cdot \mid x)} \left[ r_\psi(x, y) \right] - \beta \mathbb{D}_{\text{KL}}\left(\pi_\theta(y \mid x) \parallel \pi_{\text{ref}}(y \mid x)\right)$$

Where the Kullback-Leibler divergence is defined as:
$$\mathbb{D}_{\text{KL}}\left(\pi_\theta(y \mid x) \parallel \pi_{\text{ref}}(y \mid x)\right) = \mathbb{E}_{y \sim \pi_\theta} \left[ \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)} \right]$$

**The Role of the KL Penalty $\beta$:**
1. **Prevents Mode Collapse & Degeneracy:** Without $\beta$, policy gradient algorithms will exploit the policy's degrees of freedom, collapsing responses into repetitive high-scoring phrases.
2. **Mitigates Reward Hacking:** Any neural network reward model $r_\psi$ contains blind spots and out-of-distribution artifacts. If the actor policy explores regions where $r_\psi$ outputs absurdly high reward for gibberish text, an unconstrained policy will drift into that failure mode. The KL term ties the actor to the fluent natural language manifold of $\pi_{\text{ref}}$.

### 4. Direct Preference Optimization (DPO): The Analytical Breakthrough

In 2023, Rafailov, Sharma, Mitchell, Ermon, Manning, and Finn demonstrated that the constrained RLHF objective has a **closed-form analytical solution**, rendering PPO and explicit reward models obsolete.

#### First-Principles Derivation of the DPO Objective

Recall the KL-regularized optimization problem:
$$\max_{\pi} \mathbb{E}_{x \sim \mathcal{D}} \left[ \mathbb{E}_{y \sim \pi(y \mid x)} \left[ r(x, y) \right] - \beta \mathbb{E}_{y \sim \pi(y \mid x)} \left[ \log \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x)} \right] \right]$$

We can rewrite the inner expectation over $y$ for a fixed prompt $x$:
$$\max_{\pi} \sum_y \pi(y \mid x) \left[ r(x, y) - \beta \log \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x)} \right] \quad \text{subject to } \sum_y \pi(y \mid x) = 1$$

Factor out $-\beta$:
$$\max_{\pi} -\beta \sum_y \pi(y \mid x) \left[ \log \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x)} - \frac{1}{\beta} r(x, y) \right]$$
$$= \max_{\pi} -\beta \sum_y \pi(y \mid x) \log \left( \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x) \exp\left(\frac{1}{\beta} r(x, y)\right)} \right)$$

Define the partition function (normalizing constant):
$$Z(x) = \sum_y \pi_{\text{ref}}(y \mid x) \exp\left(\frac{1}{\beta} r(x, y)\right)$$
And define a valid probability distribution $\pi^*(y \mid x)$:
$$\pi^*(y \mid x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y \mid x) \exp\left(\frac{1}{\beta} r(x, y)\right)$$

Substituting $Z(x) \pi^*(y \mid x)$ into the objective:
$$-\beta \sum_y \pi(y \mid x) \log \left( \frac{\pi(y \mid x)}{Z(x) \pi^*(y \mid x)} \right) = -\beta \sum_y \pi(y \mid x) \left[ \log \frac{\pi(y \mid x)}{\pi^*(y \mid x)} - \log Z(x) \right]$$
$$= -\beta \mathbb{D}_{\text{KL}}\left(\pi(y \mid x) \parallel \pi^*(y \mid x)\right) + \beta \log Z(x)$$

Because the KL divergence is strictly non-negative ($\mathbb{D}_{\text{KL}} \ge 0$) and equals zero if and only if the two distributions are identical, **the optimal policy $\pi^*(y \mid x)$ is achieved precisely when:**

$$\pi^*(y \mid x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y \mid x) \exp\left(\frac{1}{\beta} r(x, y)\right)$$

#### Inverting the Policy to Recover the Implicit Reward
Take the natural logarithm of both sides:
$$\log \pi^*(y \mid x) = \log \pi_{\text{ref}}(y \mid x) + \frac{1}{\beta} r(x, y) - \log Z(x)$$

Rearranging for the reward function $r(x, y)$:

$$r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)$$

#### Substituting into the Bradley-Terry Model
Now substitute this exact expression for $r(x, y)$ into the Bradley-Terry preference probability:
$$P(y_w \succ y_l \mid x) = \sigma\left(r(x, y_w) - r(x, y_l)\right)$$
$$= \sigma\left( \left( \beta \log \frac{\pi^*(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} + \beta \log Z(x) \right) - \left( \beta \log \frac{\pi^*(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} + \beta \log Z(x) \right) \right)$$

Notice that **the intractable partition function $\beta \log Z(x)$ cancels out completely!**
$$P(y_w \succ y_l \mid x) = \sigma\left( \beta \log \frac{\pi^*(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi^*(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right)$$

Replacing the optimal policy $\pi^*$ with our parameterized policy $\pi_\theta$ yields the **Direct Preference Optimization (DPO) Loss Function**:

$$\mathcal{L}_{\text{DPO}}(\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \left[ \log \sigma \left( \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right) \right]$$

### 5. Gradient Analysis: How DPO Dynamically Updates the Policy

Taking the gradient of $\mathcal{L}_{\text{DPO}}$ with respect to policy parameters $\theta$:

$$\nabla_\theta \mathcal{L}_{\text{DPO}}(\theta) = -\beta \mathbb{E} \left[ \sigma\left( \hat{r}_\theta(x, y_l) - \hat{r}_\theta(x, y_w) \right) \left[ \nabla_\theta \log \pi_\theta(y_w \mid x) - \nabla_\theta \log \pi_\theta(y_l \mid x) \right] \right]$$

Where the implicit reward is:
$$\hat{r}_\theta(x, y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$$

The gradient exhibits an intuitive two-component structure:
1. **Directional Push-Pull:** The term $\nabla_\theta \log \pi_\theta(y_w \mid x) - \nabla_\theta \log \pi_\theta(y_l \mid x)$ explicitly increases the probability of preferred tokens while decreasing the probability of dispreferred tokens.
2. **Dynamic Weighting ($\sigma(\hat{r}_l - \hat{r}_w)$):** The weight scales with the error in the implicit reward. If the model already assigns $\hat{r}_w \gg \hat{r}_l$, then $\sigma(\hat{r}_l - \hat{r}_w) \to 0$, producing negligible gradient updates. If the model incorrectly prefers the rejected response ($\hat{r}_l > \hat{r}_w$), the scalar weight approaches $1.0$, producing a massive corrective gradient.

---

## Algorithmic Mechanics & Step-by-Step Computational Workflow

```mermaid
flowchart LR
    Batch["Batch: (x, y_w, y_l)"] --> ModelForward["Policy Forward Pass π_θ"]
    Batch --> RefForward["Frozen Ref Forward Pass π_ref"]
    ModelForward --> LogitsModel["Logits π_θ(y_w), π_θ(y_l)"]
    RefForward --> LogitsRef["Logits π_ref(y_w), π_ref(y_l)"]
    LogitsModel & LogitsRef --> LogRatioW["Log-Ratio Winning: log(π_θ/π_ref)_w"]
    LogitsModel & LogitsRef --> LogRatioL["Log-Ratio Losing: log(π_θ/π_ref)_l"]
    LogRatioW & LogRatioL --> DeltaDiff["Margin: β · (LogRatio_w - LogRatio_l)"]
    DeltaDiff --> Sigmoid["Sigmoid: σ(Margin)"]
    Sigmoid --> DPOLoss["Loss: -log σ(Margin)"]
    DPOLoss --> Backprop["Autograd Backward into π_θ"]
```

### Reference Python Implementation: Pure NumPy DPO Loss & Gradient Step

```python
import numpy as np

def dpo_loss_forward_backward(
    policy_chosen_logprobs: np.ndarray,
    policy_rejected_logprobs: np.ndarray,
    reference_chosen_logprobs: np.ndarray,
    reference_rejected_logprobs: np.ndarray,
    beta: float = 0.1
) -> tuple[float, np.ndarray, np.ndarray, float, float]:
    """
    Computes DPO loss, implicit rewards, and analytical gradients w.r.t policy logprobs.
    Shapes: All inputs are 1D arrays of shape (Batch_Size,) representing sequence logprobs:
            sum_{t=1}^T log pi(y_t | x, y_<t).
    """
    # 1. Log ratio between policy and reference for chosen responses
    log_ratio_w = policy_chosen_logprobs - reference_chosen_logprobs
    
    # 2. Log ratio between policy and reference for rejected responses
    log_ratio_l = policy_rejected_logprobs - reference_rejected_logprobs
    
    # 3. Implicit rewards: r_hat = beta * log(pi / pi_ref)
    implicit_r_w = beta * log_ratio_w
    implicit_r_l = beta * log_ratio_l
    
    # 4. Bradley-Terry logit margin
    margin = beta * (log_ratio_w - log_ratio_l)
    
    # 5. Numerically stable binary cross-entropy: -log(sigmoid(margin)) = log(1 + exp(-margin))
    loss = np.mean(np.log1p(np.exp(-np.clip(margin, -30, 30))))
    
    # 6. Backward gradients w.r.t policy sequence logprobs
    # dL/dmargin = -1 / (1 + exp(margin)) = -(1 - sigmoid(margin))
    sigmoid_margin = 1.0 / (1.0 + np.exp(-margin))
    weight = -(1.0 - sigmoid_margin) / len(policy_chosen_logprobs)
    
    grad_chosen = weight * beta
    grad_rejected = -weight * beta
    
    reward_acc = float(np.mean(implicit_r_w > implicit_r_l))
    return loss, grad_chosen, grad_rejected, float(np.mean(implicit_r_w - implicit_r_l)), reward_acc
```

---

## Real-World Architecture & Production Systems

### 1. PPO Architecture vs. DPO: The Infrastructure Disparity

In production settings (e.g. OpenAI InstructGPT, Anthropic Claude 2), executing PPO at 70B parameter scale required colossal distributed engineering orchestration:
- **Four Models in Memory:** Each GPU node in a 64-GPU cluster had to maintain the Actor ($\pi_\theta$), Critic ($V_\phi$), Reference ($\pi_{\text{ref}}$), and Reward ($r_\psi$) models.
- **Rollout Sampling Bottleneck:** The Actor must generate autoregressive completions $y \sim \pi_\theta(\cdot \mid x)$ in the training loop. Autoregressive token generation is memory-bandwidth bound, meaning GPU compute units spend $75\%$ of wall-clock time waiting on DRAM transfers.
- **Actor-Critic Divergence:** The Critic network frequently fails to learn accurate value baselines for high-variance language tasks, introducing destructive gradient spikes that derail the Actor policy.

**The DPO Revolution:**
DPO converts post-training from a complex online reinforcement learning problem into an **offline supervised learning loop**. Training utilizes static pairs of text, executing standard forward and backward GEMM passes at maximum Tensor Core arithmetic intensity ($MFU \approx 50\%$) with zero token generation latency.

### 2. KTO (Kahneman-Tversky Optimization): Unpaired Binary Feedback

While DPO operates on pairwise comparisons $(x, y_w, y_l)$, enterprise production data is frequently collected as **unpaired binary feedback** (e.g. user clicking "Thumbs Up" or "Thumbs Down" on a chatbot response). 

**KTO (Ethayarajh et al., 2024)** leverages the asymmetric value function of Prospect Theory (Kahneman & Tversky): humans are loss-averse, feeling the pain of a poor response twice as intensely as the pleasure of a good response. KTO directly optimizes:
$$\mathcal{L}_{\text{KTO}}(\theta) = \mathbb{E}_{x, y} \left[ w(y) \left( 1 - \sigma\left(\lambda_y \left( \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)} - z_{\text{ref}} \right)\right) \right) \right]$$
This eliminates the need for pairwise dataset curation entirely.

---

## Comparative Decision Matrix & Trade-Off Analysis

| Alignment Paradigm | Primary Learning Objective | Memory Complexity | Training Stability | Sensitivity to Preference Noise | Online Sampling Required |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Supervised Fine-Tuning (SFT)**| Token likelihood imitation | $1.0\times$ (1 model) | Absolute | High (Memorizes toxic tokens) | No |
| **PPO (Classical RLHF)** | RL policy gradient on scalar $r_\psi$ | $4.0\times$ (4 models) | Very Low (High variance) | Moderate (Averaged by RM) | **Yes** ($y \sim \pi_\theta$) |
| **Direct Preference Optimization (DPO)**| Analytical pairwise log-ratio margin | $2.0\times$ (2 models) | Very High (Supervised) | High (Vulnerable to noisy labels)| No |
| **KTO (Prospect Theory)** | Unpaired utility maximization | $2.0\times$ (2 models) | Very High | Low (Robust to binary noise) | No |
| **ORPO (Odds Ratio SFT+Align)**| Joint Cross-Entropy + Odds Ratio | **$1.0\times$ (1 model, no ref)**| Very High | Moderate | No |

### Prescriptive Guidelines: When to Choose DPO vs PPO vs SFT
- **Deploy SFT:** As the mandatory first stage for every model to establish basic instruction-following syntax and formatting.
- **Deploy DPO:** For 95% of enterprise alignment tasks where static pairwise preference data is available, infrastructure is constrained, and reproducible, stable training is required.
- **Deploy PPO:** Only when building multi-turn agentic environments with verifiable execution environments (e.g. competitive code execution where a compiler provides non-differentiable binary rewards $0/1$).

---

## Failure Modes, Edge Cases & Antipatterns

| Failure Mode | Root Cause | Observable Symptom | Detection Method | Mitigation Strategy |
| :--- | :--- | :--- | :--- | :--- |
| **Policy Degradation / Overfitting in DPO** | $\beta$ parameter set too high ($\beta > 0.5$) or trained for excessive epochs | Model generates degenerate repetitive tokens; perplexity on test text explodes; loss approaches 0. | Monitor KL divergence $\mathbb{D}_{\text{KL}}(\pi_\theta \parallel \pi_{\text{ref}})$; alert if $\text{KL} > 15\text{ nats}$. | Lower $\beta$ to $0.05-0.1$; implement early stopping; blend 5% SFT auxiliary loss. |
| **Length Bias Exploitation** | Preference annotators systematically prefer longer responses | Model average response length inflates $4\times$, padding answers with flowery, redundant prose. | Track average token length of $y_w$ vs $y_l$ and monitor generated token length. | Normalize sequence log-probabilities by length: $\frac{1}{|y|^\alpha} \sum \log \pi$; train length-neutral preference models. |
| **Reward Hacking in PPO** | Actor finds degenerate pattern that tricks reward model | Model outputs incomprehensible strings of emojis or buzzwords that score 99th-percentile reward. | Inspect high-scoring response transcripts during training rollouts. | Increase KL penalty $\beta$; ensemble multiple diverse reward models; cap maximum reward scale. |
| **Prompt Masking Omission in SFT** | Computing cross-entropy loss across prompt tokens $x$ | Model starts memorizing user queries and hallucinating system headers during generation. | Audit token loss mask array: verify mask is 0 on user prompt and 1 on assistant output. | Strictly enforce attention and loss masking over all non-assistant tokens in training collator. |
| **Reference Model Drift** | Accidental gradient updates to $\pi_{\text{ref}}$ during DPO | Implicit reward margin collapses; model diverges immediately. | Assert $\max |\theta_{\text{ref}, t=k} - \theta_{\text{ref}, t=0}| == 0$. | Ensure `requires_grad=False` and `.eval()` mode are set on the reference policy module. |

---

## Senior-Level System Design & Staff Interview Questions

### Scenario 1: Mitigating the Verbosity / Length Bias Trap in Enterprise DPO

**Question:**
You align an enterprise legal contract analysis LLM using DPO. Following alignment, internal benchmarks show that while human win-rate improved by 18%, average token length increased from 420 tokens to 1,650 tokens. Model outputs have become verbose, redundant, and costly to serve.
1. Provide a mathematical explanation of why DPO intrinsically rewards longer responses.
2. Formulate two distinct algorithmic modifications to the DPO loss function to eliminate length exploitation.

**Staff-Level Solution:**
1. *Why DPO Intrinsically Rewards Verbosity:*
   Recall the DPO loss term:
   $$\log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)} = \sum_{t=1}^{|y|} \log \frac{\pi_\theta(y_t \mid x, y_{<t})}{\pi_{\text{ref}}(y_t \mid x, y_{<t})}$$
   The total implicit reward is an unnormalized sum of token-level log-ratios across sequence length $|y|$. Even if the policy achieves only a microscopic positive advantage $\epsilon > 0$ per token ($\log \pi_\theta / \pi_{\text{ref}} = \epsilon$), a verbose response of length $|y| = 1000$ accumulates total reward:
   $$R_{\text{verbose}} = 1000 \cdot \epsilon \gg R_{\text{concise}} = 100 \cdot \epsilon$$
   Furthermore, human annotators suffer from cognitive length bias (confusing verbosity with comprehensiveness), meaning $y_w$ in training datasets is consistently longer than $y_l$.
2. *Algorithmic Remediations:*
   - **Method A: Length-Normalized DPO:**
     Replace the cumulative sum with length-normalized sequence log-likelihoods:
     $$\tilde{r}_\theta(x, y) = \frac{\beta}{|y|^\alpha} \sum_{t=1}^{|y|} \log \frac{\pi_\theta(y_t \mid x, y_{<t})}{\pi_{\text{ref}}(y_t \mid x, y_{<t})}$$
     Setting $\alpha = 1.0$ (or $\alpha = 0.6$) eliminates the linear accumulation of reward with token count.
   - **Method B: Margin-Penalized DPO (IPO / c-DPO):**
     Add an explicit length penalty to the margin:
     $$\mathcal{L}_{\text{c-DPO}} = -\log \sigma\left( \beta \log \frac{\pi_\theta(y_w)}{\pi_{\text{ref}}(y_w)} - \beta \log \frac{\pi_\theta(y_l)}{\pi_{\text{ref}}(y_l)} - \gamma \cdot (|y_w| - |y_l|) \right)$$
     Where $\gamma > 0$ penalizes any winning response that is longer than the rejected alternative.

---

### Scenario 2: Deriving the DPO Equivalence and Explaining Reward Cancellation

**Question:**
In an executive technical review, a director asks: *"If DPO does not train a reward model, how does it know what is good and bad? Doesn't skipping the reward model violate reinforcement learning theory?"*
Provide an exact mathematical and architectural rebuttal proving why DPO is theoretically equivalent to RLHF while eliminating the partition function $Z(x)$.

**Staff-Level Response:**
1. *Rebuttal of the Premise:* DPO does *not* skip the reward model—it proves that the language model itself **is** an implicit reward model!
2. *The Closed-Form Mapping:*
   Under standard KL-regularized RLHF, the optimal policy is mathematically tied to the reward function:
   $$\pi^*(y \mid x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y \mid x) \exp\left(\frac{1}{\beta} r(x, y)\right)$$
   By inverting this equation:
   $$r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)$$
   Every policy $\pi_\theta$ defines an implicit scalar reward function: the more a model increases the probability of response $y$ relative to the base reference model $\pi_{\text{ref}}$, the higher its implicit reward.
3. *The Cancellation of $Z(x)$:*
   The primary obstacle in energy-based models and classical RL is the normalizer $Z(x) = \sum_y \pi_{\text{ref}}(y) e^{r/\beta}$, which requires summing over all infinite possible strings $y \in V^*$. 
   However, when we substitute the reward into the Bradley-Terry preference probability, we evaluate the *difference* between two rewards for the same prompt $x$:
   $$r(x, y_w) - r(x, y_l) = \left( \beta \log \frac{\pi(y_w)}{\pi_{\text{ref}}(y_w)} + \beta \log Z(x) \right) - \left( \beta \log \frac{\pi(y_l)}{\pi_{\text{ref}}(y_l)} + \beta \log Z(x) \right)$$
   $$\equiv \beta \log \frac{\pi(y_w)}{\pi_{\text{ref}}(y_w)} - \beta \log \frac{\pi(y_l)}{\pi_{\text{ref}}(y_l)}$$
   The unknown, intractable partition function $\beta \log Z(x)$ subtracts to zero! DPO directly optimizes the exact identical mathematical objective as PPO, with zero sampling variance, zero actor-critic instability, and half the hardware footprint.

#### Candidate Evaluation Rubric

| Dimension | Junior Response | Senior Response | Staff-Level Response |
| :--- | :--- | :--- | :--- |
| **Mathematical Precision** | States DPO is just supervised learning on good vs bad data. | Explains the substitution of reward into Bradley-Terry and notes cancellation of $Z(x)$. | Derives the exact DPO policy closed-form, proves partition function cancellation, and analyzes gradient weighting $\sigma(r_l - r_w)$. |
| **Verbosity Diagnosis** | Suggests telling the model in the prompt to *"be concise"*. | Identifies that DPO sums log-probabilities over length, favoring longer strings. | Formulates Length-Normalized DPO and Margin-Penalized c-DPO with explicit length regularization coefficients. |
| **System Architecture** | Compares PPO and DPO on training speed alone. | Analyzes GPU memory constraints of 4 models in PPO vs 2 in DPO. | Analyzes actor-critic value network drift, rollout generation memory bandwidth bounds, and offline vs online learning dynamics. |

---

## Laboratory Walkthrough & Notebook Companion Guide

The companion notebook `CS-45_alignment_rlhf.ipynb` translates these theoretical alignment principles into an interactive testbed.

### Interactive Laboratory Experiments
1. **Synthetic Preference Dataset Engine:** Generates pairwise response candidates $(x, y_w, y_l)$ with ground truth quality scores and token-level log-probabilities.
2. **From-Scratch Bradley-Terry Reward Model:** Trains a scalar reward network on pairwise preferences, tracking cross-entropy loss and preference classification accuracy.
3. **From-Scratch Pure NumPy DPO Loss & Gradient Engine:** Implements the exact DPO forward and backward equations, updating policy log-probabilities and observing implicit reward margins.
4. **KL-Divergence Drift Tracking:** Measures policy drift $\mathbb{D}_{\text{KL}}(\pi_\theta \parallel \pi_{\text{ref}})$ as a function of temperature hyperparameter $\beta \in [0.01, 1.0]$.
5. **Length Bias Diagnostic Simulation:** Demonstrates how unnormalized DPO preferentially boosts longer responses, and shows how length normalization restores neutral evaluation.

To execute the laboratory:
```bash
python -m jupyter notebook curriculum/deep_dives/notebooks/CS-45_alignment_rlhf.ipynb
```
All code is 100% self-contained with pure NumPy and Matplotlib, requiring zero external downloads.
