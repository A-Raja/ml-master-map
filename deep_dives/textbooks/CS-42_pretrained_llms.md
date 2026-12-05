# CS-42: Pre-trained Language Models & Scaling Laws

```yaml
topic_id: CS-42
topic_name: "Pre-trained Language Models & Scaling Laws"
curriculum_phase: "Phase 6: Modern AI & LLMs"
target_audience: "Graduate ML Students, Senior Foundation Model Engineers, AI Research Scientists"
estimated_reading_time: "50 minutes"
companion_notebook: "CS-42_pretrained_llms.ipynb"
prerequisites: ["CS-10: Linear Algebra", "CS-13: Probability Theory", "CS-16: Information Theory", "CS-41: Attention & Transformers"]
```

---

## Executive Summary & High-Level Architecture

The evolution of modern Artificial Intelligence from task-specific narrow models to general-purpose reasoning agents is anchored upon two foundational pillars: the **self-supervised pre-training paradigm** and empirical **Neural Scaling Laws**. Rather than training models on scarce, manually annotated datasets, modern Large Language Models (LLMs) ingest trillions of tokens from public web corpora, scientific literature, codebases, and books via simple self-supervised objectives: predicting the next token in a sequence.

The most profound empirical discovery in deep learning history—formalized by Kaplan et al. (2020) and refined by Hoffmann et al. (Chinchilla, 2022)—is that the cross-entropy loss of an autoregressive language model follows precise, predictable **power laws** as a function of compute ($C$), parameter count ($N$), and dataset size in tokens ($D$). Model performance is not an erratic, unpredictable phenomenon; it is governed by statistical physics-like scaling frontiers that span over eight orders of magnitude in compute.

### The ELI5 Mental Model

Imagine building an Olympic decathlon athlete:
1. **The Pre-training Objective:** You don't train them for the Olympics by handing them a medal test. Instead, you have them read millions of books and guess the missing next word on every page. To guess accurately whether the next word is *"benzene"* or *"photosynthesis"*, the model's neural network must secretly learn organic chemistry, syntax, history, common sense, and logic.
2. **The Scaling Laws (The Recipe for Strength):** To build the world champion, you have two knobs: how large you make the athlete's brain (Number of parameters $N$) and how many miles of running books they read (Number of tokens $D$). If you make the brain huge (175 billion synapses) but only let them read one book, they fail (Kaplan's under-training trap). If you balance the brain size and the training reading list in exact $1:20$ proportion ($D \approx 20 N$), every dollar of compute power produces maximum intelligence (The Chinchilla Optimal Frontier).

```mermaid
flowchart TD
    subgraph PretrainingCorpus["1. Trillions of Multimodal & Text Tokens"]
        WebCrawl["Common Crawl / FineWeb (3+ Trillion Tokens)"]
        CodeRepos["GitHub / StackExchange (Code & Reasoning)"]
        BooksPapers["ArXiv / Books3 / Wikipedia (High-Density Semantics)"]
    end

    subgraph TokenizationEngine["2. Byte-Level Tokenizer"]
        WebCrawl & CodeRepos & BooksPapers --> BytePair["Byte-Level BPE Tokenizer (tiktoken / SentencePiece)"]
        BytePair --> TokenIDs["Token ID Sequences: x ∈ {0, ..., V-1}^T"]
    end

    subgraph ScalingFrontier["3. Scaling Law Optimization"]
        TokenIDs --> ComputeBudget["Compute Budget: C ≈ 6·N·D FLOPs"]
        ComputeBudget --> ChinchillaFit["Chinchilla Compute-Optimal Allocation: N_opt ∝ C^0.45, D_opt ∝ C^0.55"]
    end

    subgraph ArchitectureSelection["4. Architectural Paradigms"]
        ChinchillaFit --> DenseLM["Dense Transformer: LLaMA-3 / Mistral (All parameters active)"]
        ChinchillaFit --> MoELM["Sparse Mixture of Experts: Mixtral / DeepSeek (Top-K Expert Routing)"]
    end

    subgraph ObjectiveOutput["5. Autoregressive Training Objective"]
        DenseLM & MoELM --> CrossEntropy["Causal Language Modeling: ℒ = -1/T ∑ log P(x_t | x_<t)"]
        CrossEntropy --> FoundationModel["Pretrained Base Foundation Model"]
    end
```

---

## Motivation & First-Principles Intuition

### The Collapse of Supervised Learning Bottlenecks

Prior to modern pre-training, Natural Language Processing suffered from three insurmountable structural bottlenecks:
1. **The Annotation Bottleneck:** Supervised datasets (ImageNet, SQuAD, SNLI) required expensive human labor. Gathering 100,000 question-answer pairs costs hundreds of thousands of dollars and introduces human annotation biases. The global volume of supervised text is bounded by $O(10^7)$ examples. In contrast, unannotated natural text on the internet exceeds $O(10^{14})$ tokens.
2. **Task Brittleness & Representation Drift:** A model trained exclusively for sentiment classification fails entirely when asked to summarize an article. Representations learned under supervised heads capture only narrow discriminant boundaries rather than broad semantic world models.
3. **The Pre-Chinchilla Inefficiency (Kaplan's Under-Training Bias):** Early large models like GPT-3 (175B parameters trained on 300B tokens) and Gopher (280B parameters on 300B tokens) severely over-allocated compute to parameter count $N$ while under-allocating compute to training tokens $D$. As Hoffmann et al. demonstrated in 2022, GPT-3 was dramatically under-trained: a significantly smaller 70B model trained on 1.4T tokens (Chinchilla) easily outperformed the 175B model while requiring half the inference memory.

| Epoch / Paradigm | Primary Data Source | Scale (Tokens / Samples) | Loss Objective | Inference Characteristic | Generalization Scope |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Supervised Era (2012–2017)** | Human-annotated labels | $10^5 - 10^7$ samples | Task Cross-Entropy ($\arg\max_y P(y \mid x)$) | Fast, single task | Narrow, fragile out-of-domain |
| **Masked Pre-training (BERT, 2018)** | Raw unannotated text | $3 \times 10^9$ tokens | Masked LM: $P(x_{\text{mask}} \mid x_{\backslash \text{mask}})$ | Encoder representation extractor | High discriminative transfer; poor generative generation |
| **Kaplan Scaling (GPT-3, 2020)** | Web crawl | $3 \times 10^{11}$ tokens | Causal LM: $P(x_t \mid x_{<t})$ | Heavy (175B params in FP16 = 350GB VRAM) | Strong few-shot in-context learning |
| **Chinchilla Optimal (2022)** | Cleaned web text | $1.4 \times 10^{12}$ tokens | Causal LM (Optimal $D \approx 20 N$) | Efficient (70B params = 140GB VRAM) | State-of-the-art compute-optimal benchmarks |
| **Inference-Optimal (LLaMA-3, 2024)** | Synthetically filtered web | $1.5 \times 10^{13}$ tokens | Causal LM (Extreme overtraining $D \gg 100 N$) | Ultra-lean (8B params = 16GB VRAM) | Outperforms models $10\times$ larger in production |

---

## First-Principles Mathematical Formulation

### 1. Mathematical Notation & Parameter Definitions

| Symbol | Definition | Canonical Scale |
| :--- | :--- | :--- |
| $N$ | Number of non-embedding model parameters | $10^9 - 10^{12}$ parameters |
| $D$ | Dataset size in training tokens | $10^{11} - 10^{13}$ tokens |
| $C$ | Floating-point operations budget (FLOPs) | $10^{21} - 10^{26}$ FLOPs |
| $V$ | Vocabulary size of tokenizer | $32,000 - 256,000$ unique tokens |
| $T$ | Context horizon (sequence length) | $2,048 - 131,072$ tokens |
| $\mathcal{L}(N, D)$ | Cross-entropy loss (in nats or bits) | Continuous scalar $\in [1.2, 4.0]$ |
| $\text{PPL}$ | Perplexity of the language model | $\text{PPL} = e^{\mathcal{L}}$ |

### 2. Autoregressive Causal Language Modeling Objective

Let a text corpus be represented as a sequence of discrete tokens $x = (x_1, x_2, \dots, x_T)$ where $x_t \in \{1, 2, \dots, V\}$. The joint probability distribution over the sequence decomposes via the probabilistic chain rule:

$$P(x_1, x_2, \dots, x_T) = \prod_{t=1}^T P_\theta(x_t \mid x_1, x_2, \dots, x_{t-1}) = \prod_{t=1}^T P_\theta(x_t \mid x_{<t})$$

The pre-training objective minimizes the empirical negative log-likelihood (Cross-Entropy Loss):

$$\mathcal{L}_{\text{CLM}}(\theta) = -\frac{1}{T} \sum_{t=1}^T \log P_\theta(x_t \mid x_{<t})$$

Where conditional probabilities are produced by applying the softmax function over the model's vocabulary logits $z_t \in \mathbb{R}^V$:

$$P_\theta(x_t = k \mid x_{<t}) = \frac{\exp(z_{t, k})}{\sum_{j=1}^V \exp(z_{t, j})}$$

**Perplexity Metric:**
Perplexity measures the effective branching factor of the model—the number of equally probable tokens the model is choosing among:

$$\operatorname{PPL}(x) = \exp\left(\mathcal{L}_{\text{CLM}}\right) = \exp\left(-\frac{1}{T} \sum_{t=1}^T \log P_\theta(x_t \mid x_{<t})\right)$$

A perplexity of 1.0 indicates perfect deterministic prediction; a perplexity equal to vocabulary size $V$ indicates random guessing.

### 3. The 6ND Compute Frontier Derivation

How many floating-point operations (FLOPs) are executed during the pre-training of a transformer?

For a standard decoder-only transformer with $N$ non-embedding parameters trained on $D$ tokens:
1. **Forward Pass:** Every parameter undergoes one multiply-accumulate operation (which counts as 2 FLOPs: 1 multiply + 1 addition) per input token:
   $$\text{FLOPs}_{\text{forward}} \approx 2 N D$$
2. **Backward Pass:** Computing gradients with respect to activations and parameters requires approximately twice the FLOPs of the forward pass:
   $$\text{FLOPs}_{\text{backward}} \approx 4 N D$$
3. **Total Compute Budget ($C$):**
   $$C \approx 2 N D + 4 N D = 6 N D$$

*(Note: Attention matrix multiplication adds $4 L T^2 d_{\text{model}}$ FLOPs per sequence, which is negligible compared to Feed-Forward and Projection GEMMs when $d_{\text{model}} \gg T / 12$.)*

### 4. Chinchilla Scaling Laws (Hoffmann et al., 2022)

Hoffmann et al. modeled pre-training loss $\mathcal{L}(N, D)$ as an additive power-law function comprising irreducible loss and two power-law penalties:

$$\mathcal{L}(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}$$

Where:
- $E$: **Irreducible Loss** (the fundamental Shannon entropy of natural language, bounded by around $1.69$ nats for English).
- $\frac{A}{N^\alpha}$: **Parameter-Limited Deficit** (loss penalty arising from finite model capacity / representation bounds).
- $\frac{B}{D^\beta}$: **Data-Limited Deficit** (loss penalty arising from finite training tokens / empirical risk under-sampling).
- $A, B, \alpha, \beta$: Empirically estimated constants. DeepMind's fits yielded:
  $$E \approx 1.69, \quad A \approx 406.4, \quad B \approx 410.7, \quad \alpha \approx 0.34, \quad \beta \approx 0.28$$

#### Derivation of the Optimal Compute Frontier
We formulate compute-optimal training as a constrained optimization problem: Minimize $\mathcal{L}(N, D)$ subject to compute budget constraint $C = 6 N D$:

$$\min_{N, D} \left( E + \frac{A}{N^\alpha} + \frac{B}{D^\beta} \right) \quad \text{subject to} \quad 6ND = C$$

Substitute $D = \frac{C}{6N}$ into the loss objective:
$$\mathcal{L}(N) = E + A N^{-\alpha} + B \left(\frac{C}{6N}\right)^{-\beta} = E + A N^{-\alpha} + B 6^\beta C^{-\beta} N^\beta$$

Take the derivative with respect to $N$ and set it to zero:
$$\frac{d\mathcal{L}}{dN} = -\alpha A N^{-\alpha - 1} + \beta B 6^\beta C^{-\beta} N^{\beta - 1} = 0$$
$$\alpha A N^{-\alpha - 1} = \beta B D^{-\beta} N^{-1}$$
$$\alpha \frac{A}{N^\alpha} = \beta \frac{B}{D^\beta}$$

This yields the fundamental Chinchilla Equilibrium Condition: **At the compute-optimal point, the parameter-limited loss deficit and the data-limited loss deficit must be equal up to the ratio of their exponents:**

$$\frac{A / N^\alpha}{B / D^\beta} = \frac{\beta}{\alpha}$$

Solving explicitly for $N_{\text{opt}}$ and $D_{\text{opt}}$ as functions of total compute $C$:

$$N_{\text{opt}} = G \left(\frac{C}{6}\right)^a, \quad D_{\text{opt}} = G^{-1} \left(\frac{C}{6}\right)^b$$
$$\text{where } a = \frac{\beta}{\alpha + \beta} \approx \frac{0.28}{0.34 + 0.28} \approx 0.45, \quad b = \frac{\alpha}{\alpha + \beta} \approx \frac{0.34}{0.34 + 0.28} \approx 0.55$$

Since $a \approx b \approx 0.5$, parameters and tokens should scale in virtually equal proportions as compute increases:
$$D_{\text{opt}} \approx 20 \cdot N_{\text{opt}}$$

### 5. Mixture of Experts (MoE) Routing Mechanics

In a sparse Mixture of Experts architecture (e.g., Mixtral 8x7B, DeepSeek-V2), the dense Feed-Forward Network (FFN) layer is replaced by $E$ independent expert networks $\{F_1, F_2, \dots, F_E\}$, governed by a parametric router $W_g \in \mathbb{R}^{d_{\text{model}} \times E}$:

$$y = \sum_{i=1}^E G(x)_i F_i(x)$$

Where $G(x)$ is a sparse Top-$K$ gating function:

$$H(x) = x W_g + \epsilon, \quad \epsilon \sim \mathcal{N}\left(0, \frac{1}{E^2}\right)$$
$$\operatorname{TopK}(H(x), k)_i = \begin{cases} H(x)_i & \text{if } H(x)_i \text{ is in top } k \\ -\infty & \text{otherwise} \end{cases}$$
$$G(x) = \operatorname{softmax}(\operatorname{TopK}(H(x), k))$$

#### The Load Balancing Auxiliary Loss
Without intervention, routing networks suffer from **expert collapse**: the router assigns all tokens to 1 or 2 favored experts, leaving the remaining $(E - k)$ experts untrained and starving. To prevent this, an auxiliary load-balancing loss is added to the training objective:

$$\mathcal{L}_{\text{aux}} = \alpha_{\text{moe}} \cdot E \sum_{i=1}^E f_i P_i$$

Where:
- $f_i = \frac{1}{T} \sum_{t=1}^T \mathbb{I}(\text{token } t \text{ routes to expert } i)$ (fraction of tokens dispatched to expert $i$).
- $P_i = \frac{1}{T} \sum_{t=1}^T \operatorname{softmax}(x_t W_g)_i$ (mean routing probability allocated to expert $i$).
The loss achieves its global minimum when $f_i = P_i = \frac{1}{E}$ (perfect uniform utilization).

---

## Algorithmic Mechanics & Step-by-Step Computational Workflow

```mermaid
flowchart LR
    RawText["Raw Corpus Stream"] --> BPE["Byte-Level BPE Merger"]
    BPE --> Batcher["Dynamic Batch Packing (B, T)"]
    Batcher --> Forward["Model Forward Pass: 6N FLOPs/token"]
    Forward --> Router["MoE Top-2 Gating Router"]
    Router --> Experts["Dispatched Experts E_1 ... E_k"]
    Experts --> Logits["Vocabulary Logits Matrix"]
    Logits --> CrossEntropy["Cross-Entropy + Auxiliary Loss"]
    CrossEntropy --> Backward["Distributed Backward (ZeRO-3 / FSDP)"]
    Backward --> Optimizer["AdamW Weight Update"]
```

### Computational Step-by-Step Pipeline
1. **Byte-Level Tokenization:** Raw Unicode text strings are mapped to bytes, followed by sequential greedy merges according to a pre-trained BPE merge table.
2. **Sequence Packing:** Rather than padding short documents with useless `[PAD]` tokens, modern pre-training pipelines concatenate multiple documents separated by `[EOS]` into fixed-length windows ($T = 4096$), utilizing block-diagonal causal attention masks.
3. **Distributed Forward GEMM:** Tokens pass through $L$ transformer blocks. In MoE models, token representations are dynamically scattered to target expert buffers across GPUs via all-to-all collective communications.
4. **Loss Evaluation:** Causal negative log-likelihood is computed only on target tokens (with optional prompt masking).
5. **Autograd & Sharded Optimization:** Gradients are accumulated across micro-batches, clipped by global norm ($\|g\|_2 \le 1.0$), and optimized using AdamW ($\beta_1=0.9, \beta_2=0.95, \epsilon=10^{-8}$) with cosine decay schedules.

### Reference Python Pseudocode: Chinchilla Optimization & MoE Router

```python
import numpy as np

def chinchilla_optimal_allocation(
    compute_budget_flops: float, 
    alpha: float = 0.34, 
    beta: float = 0.28, 
    A: float = 406.4, 
    B: float = 410.7
) -> tuple[float, float, float]:
    """
    Computes optimal parameter count N and token count D for a given FLOP budget C.
    Formula: C = 6 * N * D, with equilibrium alpha * A / N^alpha = beta * B / D^beta
    """
    # Exponents
    a = beta / (alpha + beta)
    b = alpha / (alpha + beta)
    
    # Constant multiplier G
    G = ((alpha * A) / (beta * B)) ** (1.0 / (alpha + beta))
    
    # Optimal N and D
    C_scaled = compute_budget_flops / 6.0
    N_opt = G * (C_scaled ** a)
    D_opt = (1.0 / G) * (C_scaled ** b)
    
    # Expected loss
    irreducible_loss = 1.69
    expected_loss = irreducible_loss + (A / (N_opt ** alpha)) + (B / (D_opt ** beta))
    
    return N_opt, D_opt, expected_loss

def moe_topk_routing(
    x: np.ndarray, 
    router_weights: np.ndarray, 
    top_k: int = 2
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Simulates sparse MoE Top-K gating and computes auxiliary load balancing loss.
    x: (B * T, D_model)
    router_weights: (D_model, Num_Experts)
    """
    N_tokens, d_model = x.shape
    num_experts = router_weights.shape[1]
    
    # 1. Router logits and softmax probabilities
    logits = np.matmul(x, router_weights)
    exp_logits = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    probs = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)  # (N_tokens, num_experts)
    
    # 2. Select top-k experts per token
    top_indices = np.argsort(-probs, axis=-1)[:, :top_k]
    
    # Extract top-k weights and normalize them
    top_weights = np.take_along_axis(probs, top_indices, axis=-1)
    top_weights /= np.sum(top_weights, axis=-1, keepdims=True)
    
    # 3. Compute auxiliary load-balancing loss: L_aux = E * sum(f_i * P_i)
    # f_i: fraction of tokens routed to expert i
    f = np.zeros(num_experts)
    for idx in top_indices.flatten():
        f[idx] += 1.0
    f /= (N_tokens * top_k)
    
    # P_i: average probability of routing to expert i
    P = np.mean(probs, axis=0)
    
    aux_loss = num_experts * np.sum(f * P)
    return top_indices, top_weights, aux_loss
```

---

## Real-World Architecture & Production Systems

### 1. Compute-Optimal vs. Inference-Optimal Foundations

The Chinchilla paper established the *training-compute optimal* frontier ($D \approx 20 N$). However, in commercial reality, the lifecycle cost of a foundation model is dominated by **inference serving**, not training. 

Consider serving 1 billion queries a day:
- A Chinchilla-optimal 70B model requires 140 GB of VRAM per instance (requiring at least two A100-80GB GPUs).
- If one trains a smaller 8B parameter model on 15 Trillion tokens (far past the Chinchilla frontier, $D \approx 1875 N$), training FLOPs are higher, but inference requires only 16 GB VRAM (fitting comfortably on a single budget L4 or consumer RTX 4090 GPU).
This paradigm—championed by Meta's **LLaMA series**—is termed **Inference-Optimal Pretraining**.

### 2. Tokenizer Architecture: Byte-Level BPE vs. WordPiece

Modern production models (GPT-4o, LLaMA-3) universally utilize **Byte-Level Byte-Pair Encoding** (via libraries like `tiktoken`):
- **Zero Out-Of-Vocabulary:** Every character is broken down into UTF-8 bytes ($0-255$). Rare characters, emojis, or novel programming tokens are gracefully represented as sequences of byte tokens without ever emitting `[UNK]`.
- **Vocabulary Sizing Frontier:** Increasing vocabulary size from 32,000 (LLaMA-1) to 128,256 (LLaMA-3) compresses text by $\approx 15-20\%$. Fewer tokens per document translates directly into faster generation speed and larger effective context windows. However, large vocabularies expand the final projection layer $W_U \in \mathbb{R}^{d_{\text{model}} \times V}$, consuming GPU memory and softmax FLOPs.

---

## Comparative Decision Matrix & Trade-Off Analysis

| Architectural Dimension | Dense Autoregressive (LLaMA / GPT-3) | Sparse MoE (Mixtral / DeepSeek) | Masked Encoder (BERT / RoBERTa) | Prefix LM / Seq2Seq (T5 / UL2) |
| :--- | :--- | :--- | :--- | :--- |
| **Active Parameters per Token** | 100% of total parameters | $10-25\%$ of total parameters | 100% of parameters | 100% of parameters |
| **Inference VRAM Footprint** | Proportional to total parameters | Proportional to total parameters | Low | Moderate |
| **Inference FLOPs per Token** | High ($2 N$ FLOPs) | Low ($2 N_{\text{active}}$ FLOPs) | Low | Moderate |
| **Distributed Communication** | Tensor & Pipeline Parallelism | All-to-All collective dispatch | Standard DDP | Standard DDP |
| **Few-Shot In-Context Learning** | Exceptional | Exceptional | Zero (Cannot autoregressively generate) | Moderate |
| **Serving Throughput (Tokens/sec)**| Bounded by parameter memory | Ultra-high (Compute of smaller model) | High | Moderate |

### Prescriptive Architecture Selection Guidelines
- **Choose Dense Models (7B–70B):** For edge deployments, single-GPU embedded systems, or when network interconnect bandwidth between GPUs is limited ($< 100\text{ Gbps}$ Ethernet).
- **Choose Sparse MoE (8x7B, 8x22B):** For centralized hyperscale serving clusters where NVLink inter-GPU bandwidth ($\ge 900\text{ GB/s}$) supports low-latency all-to-all routing, maximizing tokens-per-second per watt.

---

## Failure Modes, Edge Cases & Antipatterns

| Failure Mode | Root Cause | Observable Symptom | Detection Method | Mitigation Strategy |
| :--- | :--- | :--- | :--- | :--- |
| **Expert Routing Collapse** | Router gradients reinforce popular experts without penalty | 95% of tokens route to Expert 0; validation perplexity stalls; $(E-1)$ experts have zero gradients. | Monitor router token dispatch histogram $f_i$ across batches. | Add auxiliary load balancing loss $\mathcal{L}_{\text{aux}} = \alpha E \sum f_i P_i$; inject Gaussian noise to router logits during training. |
| **Loss Spikes / Gradient Explosion** | Sudden numerical divergence in attention or activation norm | Training loss spikes from 1.8 to 8.5; model begins generating repetitive `!` or null tokens. | Track gradient global norm; alert if $\|g\|_2 > 5.0$. | Switch from LayerNorm to Pre-RMSNorm; use QK-Norm; roll back checkpoint 100 steps and skip corrupted data shard. |
| **Kaplan Under-training Deficit** | Over-allocating budget to model width rather than token count | Model has vast capacity but high inference cost and poor factual recall compared to Chinchilla baseline. | Benchmark parameter-to-token ratio ($D / N < 20$). | Adopt Chinchilla scaling ($D \ge 20 N$) or inference-optimal overtraining ($D \ge 100 N$). |
| **Tokenizer Byte Fallback Fragmentation** | Suboptimal token merge table or insufficient multi-byte merges | Code or non-English text is fragmented into single-byte tokens, inflating sequence length $4\times$. | Measure compression ratio (bytes per token) across target non-English languages. | Expand vocabulary to 128k+ tokens; train BPE on multilingual and code-heavy corpora. |
| **Data Contamination Leakage** | Pre-training corpus inadvertently contains test benchmark questions | Artificially high benchmark scores (e.g. 98% on GSM8k) that collapse on slightly perturbed prompts. | Execute 13-gram deduplication and Bloom filter matching against all public evaluation splits. | Clean web corpora with strict URL blocklists and n-gram overlap filtering prior to tokenization. |

---

## Senior-Level System Design & Staff Interview Questions

### Scenario 1: Deriving Compute Budget & Training Allocation for a $10M Cluster

**Question:**
Your executive leadership allocates a budget of $10,000,000 to train a state-of-the-art foundation model from scratch. You rent NVIDIA H100 SXM5 GPUs at an effective rate of $2.50 per GPU-hour. Assuming a realistic Model FLOPs Utilization (MFU) of 42%, calculate:
1. The total available FLOP budget $C$.
2. The Chinchilla compute-optimal parameter count $N$ and token count $D$.
3. Why might your engineering team intentionally deviate from this Chinchilla-optimal point to choose a 14B parameter model instead?

**Staff-Level Solution:**
1. *Available FLOP Budget Calculation:*
   - Total GPU-hours: $\text{Hours} = \frac{\$10,000,000}{\$2.50} = 4,000,000 \text{ GPU-hours} = 1.44 \times 10^7 \text{ GPU-seconds}$.
   - Theoretical Peak FP16/BF16 Tensor Core Performance of H100 SXM: $989 \times 10^{12} \text{ FLOPs/sec} \approx 10^{15} \text{ FLOPs/sec}$ (1 PFLOP/s).
   - Realized MFU: $42\% \implies 4.2 \times 10^{14} \text{ FLOPs/sec}$ per GPU.
   - Total Realized Compute:
     $$C = (1.44 \times 10^7 \text{ sec}) \times (4.2 \times 10^{14} \text{ FLOPs/sec}) \approx 6.05 \times 10^{21} \text{ FLOPs}$$
2. *Chinchilla-Optimal Parameters and Tokens:*
   Using $C \approx 6 N D$ and $D \approx 20 N$:
   $$C = 6 \cdot N \cdot (20 N) = 120 N^2 \implies N^2 = \frac{C}{120} = \frac{6.05 \times 10^{21}}{120} \approx 5.04 \times 10^{19}$$
   $$N_{\text{opt}} \approx \sqrt{5.04 \times 10^{19}} \approx 7.1 \times 10^9 \text{ parameters } (7.1\text{B})$$
   $$D_{\text{opt}} \approx 20 \cdot N_{\text{opt}} \approx 142 \times 10^9 \text{ tokens } (142\text{B})$$
3. *Engineering Deviation toward Inference Optimality:*
   A 7.1B model trained on 142B tokens is optimal *only* if the model is discarded after training. In reality, our business will serve this model across millions of daily user requests. By choosing a 14B parameter model trained on 72B tokens (or alternatively, training a 7B model on 500B tokens if more compute is secured later), we directly amortize inference hardware costs. A 7B-14B model fits on a single 24GB/48GB GPU, slashing serving infrastructure expenditure by $80\%$ over a two-year production lifecycle.

---

### Scenario 2: Diagnosing Sudden Emergence vs. Continuous Metric Mirage

**Question:**
A research engineer presents a plot showing that arithmetic reasoning (e.g. 5-digit multiplication) exhibits "sudden emergent ability": performance is 0% from 1B to 30B parameters, and suddenly jumps to 70% at 70B parameters. They claim this proves an internal qualitative phase transition in neural reasoning. How do you critically evaluate this claim from first principles?

**Staff-Level Analysis & Response:**
As demonstrated by Schaeffer et al. (2023, *"Are Emergent Abilities of Large Language Models a Mirage?"*), the appearance of sudden emergence is almost universally an artifact of **nonlinear, discontinuous evaluation metrics**, rather than an intrinsic phase transition in the model's representations.

1. *Metric Discontinuity:* The engineer evaluated accuracy using an all-or-nothing exact match metric ($0 \text{ or } 1$):
   $$\text{Accuracy}_{\text{string}} = \prod_{k=1}^L \mathbb{I}(\hat{y}_k = y_k)$$
   If predicting each digit correctly has per-token probability $p$, the exact match accuracy for a 5-digit answer is $p^5$.
2. *Underlying Continuous Improvement:*
   Suppose per-digit accuracy $p$ improves smoothly and linearly as a power law with scale:
   - At 10B: $p = 0.20 \implies p^5 = (0.20)^5 = 0.00032 \approx 0\%$
   - At 30B: $p = 0.50 \implies p^5 = (0.50)^5 = 0.031 \approx 3\%$
   - At 70B: $p = 0.93 \implies p^5 = (0.93)^5 = 0.695 \approx 70\%$
   The underlying per-token cross-entropy loss and token probability $p$ follow a smooth, continuous, predictable power law. The "sudden jump" is an illusion created by exponentiating $p$ by the sequence length $L$.
3. *Empirical Diagnostic Test:*
   To prove this, replace the non-linear discrete metric with a continuous metric (e.g., token-level cross-entropy loss on arithmetic tokens, or Brier score, or edit distance). The resulting curve will reveal a smooth, continuous scaling progression with zero discontinuities.

#### Candidate Evaluation Rubric

| Dimension | Junior Response | Senior Response | Staff-Level Response |
| :--- | :--- | :--- | :--- |
| **Compute Arithmetic** | Uses $C = N \cdot D$ and confuses FLOPs with hardware watts. | Correctly uses $C = 6ND$ and calculates $N$ and $D$. | Incorporates MFU (Model FLOPs Utilization), translates dollars to GPU-seconds, and computes exact Chinchilla frontiers. |
| **Lifecycle Trade-offs** | Recommends training the biggest possible model. | Identifies inference latency and memory constraints. | Quantifies total cost of ownership (TCO), proving why inference-optimal overtraining dominates Chinchilla for commercial APIs. |
| **Emergence Analysis** | Believes LLMs undergo spontaneous artificial consciousness/phase changes. | Notes that exact-match metrics can exaggerate performance differences. | Mathematically deconstructs nonlinear metric distortion ($\prod p_i$) and prescribes continuous alternative evaluations. |

---

## Laboratory Walkthrough & Notebook Companion Guide

The companion notebook `CS-42_pretrained_llms.ipynb` translates these theoretical scaling laws and routing algorithms into an interactive, reproducible testbed.

### Interactive Laboratory Experiments
1. **The Chinchilla Curve Fitting Engine:** Generates synthetic pre-training loss evaluations across a 2D grid of $(N, D)$ values and fits the parametric power law $\mathcal{L}(N, D) = E + A N^{-\alpha} + B D^{-\beta}$ using SciPy optimization.
2. **Optimal Frontier Visualizer:** Plots iso-loss and iso-compute contours on a logarithmic plane, clearly highlighting the Chinchilla optimal frontier line $D \approx 20 N$.
3. **Sparse Mixture-of-Experts (MoE) Simulation:** Implements pure NumPy Top-2 gating with noisy router logits.
4. **Router Load Balancing & Expert Starvation Audit:** Demonstrates how removing the auxiliary load balancing loss causes router collapse (100% of tokens dispatched to a single expert), and shows how $\mathcal{L}_{\text{aux}}$ restores uniform utilization.
5. **Emergent Ability Discontinuous Metric Simulation:** Plots per-token linear accuracy alongside all-or-nothing sequence accuracy to visually expose the "emergence mirage".

To execute the laboratory:
```bash
python -m jupyter notebook curriculum/deep_dives/notebooks/CS-42_pretrained_llms.ipynb
```
All code is pure NumPy and standard SciPy/Matplotlib with zero external file dependencies.
