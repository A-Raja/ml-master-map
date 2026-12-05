# CS-44: Fine-Tuning & Parameter-Efficient PEFT (LoRA & QLoRA)

```yaml
topic_id: CS-44
topic_name: "Fine-Tuning & Parameter-Efficient PEFT"
curriculum_phase: "Phase 6: Modern AI & LLMs"
target_audience: "Senior Machine Learning Engineers, LLM Infrastructure Architects, Research Engineers"
estimated_reading_time: "50 minutes"
companion_notebook: "CS-44_fine_tuning_peft.ipynb"
prerequisites: ["CS-10: Linear Algebra", "CS-12: Optimization", "CS-35: Neural Networks", "CS-41: Attention & Transformers"]
```

---

## Executive Summary & High-Level Architecture

While in-context learning empowers foundation models to execute zero-shot and few-shot tasks, production enterprise systems frequently demand deeper behavioral adaptation: mastering domain-specific vocabularies (e.g. radiology reports, proprietary API DSLs), enforcing strict formatting schemas, or permanently altering model behavior. Historically, adapting a foundation model required **Full Fine-Tuning (FFT)**, where every weight matrix is updated via backpropagation.

However, Full Fine-Tuning of billion-parameter models hits an impassable **GPU Memory Wall**. For an 8-billion parameter model (LLaMA-3-8B), storing the model weights in 16-bit precision requires 16 GB of VRAM. But during AdamW optimization, storing gradients (16 GB) and optimizer momentum and variance state buffers in FP32 (64 GB) inflates total memory consumption to over **100 GB VRAM**—requiring expensive multi-GPU clusters just to train a standard model.

**Parameter-Efficient Fine-Tuning (PEFT)**, led by **Low-Rank Adaptation (LoRA)**, fundamentally solves this infrastructure crisis. Rooted in the *intrinsic rank hypothesis*, LoRA freezes the original pre-trained weight matrix $W_0$ and decomposes the task-specific weight delta $\Delta W$ into two compact low-rank matrices: $\Delta W = B \cdot A$. By training only $0.05\% - 0.5\%$ of parameters, LoRA slashes optimizer memory by $90\%$, eliminates multi-tenant checkpoint storage bottlenecks, and enables zero-inference-latency weight folding.

### The ELI5 Mental Model

Imagine you own a 2,000-page Encyclopedia Britannica bound in thick leather ($W_0$):
1. **Full Fine-Tuning:** Every time new medical discoveries are published, you erase and rewrite every single sentence across all 2,000 pages. It requires an army of scribes, hundreds of ink pots, and takes weeks. Worse, you risk accidentally erasing basic grammar and history (catastrophic forgetting).
2. **LoRA (The Transparent Sticky Note):** You never touch the leather encyclopedia. Instead, you stick a tiny, transparent Post-it note on key pages. The Post-it note contains a compact formula ($B \cdot A$) that adjusts the facts on that page. When reading, your eye looks through the transparent note, combining the permanent book with the tiny note ($W_0 + \Delta W$). When you're ready to publish the final edition, you can permanently print the note onto the page (Weight Merging) with zero reading delay.

```mermaid
flowchart TD
    subgraph InputVector["Input Token Activation"]
        X["Input Vector: x ∈ ℝ^(B × T × d_in)"]
    end

    subgraph FrozenBase["1. Frozen Pre-trained Backbone (Zero Optimizer State)"]
        X --> BaseLinear["Frozen Weights: W_0 ∈ ℝ^(d_out × d_in)"]
        BaseLinear --> BaseOutput["Base Activation: h_base = W_0 · x"]
    end

    subgraph LoRAAdapter["2. Trainable Low-Rank Adapter (Rank r ≪ d)"]
        X --> DownProj["Matrix A (Down-Projection): A ∈ ℝ^(r × d_in)\nInitialized ~ 𝒩(0, σ²)"]
        DownProj --> Bottleneck["Latent Subspace: r-dim"]
        Bottleneck --> UpProj["Matrix B (Up-Projection): B ∈ ℝ^(d_out × r)\nInitialized = 0"]
        UpProj --> Scaling["Scaling Factor: (α / r)"]
        Scaling --> AdapterOutput["Adapter Delta: h_lora = (α / r) · B · A · x"]
    end

    subgraph OutputAssembly["3. Forward Pass Aggregation"]
        BaseOutput --> AddNode["⊕ Element-wise Sum"]
        AdapterOutput --> AddNode
        AddNode --> FinalOutput["Final Output: h = W_0 · x + (α / r) · B · A · x"]
    end
```

---

## Motivation & First-Principles Intuition

### The Quadratic Hardware Wall of Full Fine-Tuning

To appreciate why LoRA transformed production AI engineering, we must first audit the physical memory footprint of training an LLM with $N$ parameters using 16-bit mixed precision (BF16) and the AdamW optimizer:

| Memory Component | Bit Precision | Bytes per Parameter | 8B Model (LLaMA-3-8B) | 70B Model (LLaMA-3-70B) |
| :--- | :--- | :--- | :--- | :--- |
| **Model Parameters ($W$)** | BF16 (16-bit) | 2 bytes | 16 GB | 140 GB |
| **Gradients ($\nabla_W \mathcal{L}$)** | BF16 (16-bit) | 2 bytes | 16 GB | 140 GB |
| **AdamW 1st Moment ($m_t$)** | FP32 (32-bit) | 4 bytes | 32 GB | 280 GB |
| **AdamW 2nd Moment ($v_t$)** | FP32 (32-bit) | 4 bytes | 32 GB | 280 GB |
| **Master Parameters (FP32)** | FP32 (32-bit) | 4 bytes | 32 GB | 280 GB |
| **Total Static VRAM (Excl. Activations)** | Mixed Precision | **16 bytes / param** | **128 GB VRAM** | **1,120 GB VRAM** |

In Full Fine-Tuning, an 8B model requires two 80GB NVIDIA A100 GPUs solely to fit static optimizer state—before allocating a single megabyte for sequence activation memory. A 70B model requires at least 16 A100 GPUs.

### The Breakthrough: The Intrinsic Rank Hypothesis

A seminal 2020 study by Aghajanyan et al. (*"Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning"*) proved that when a deep neural network is adapted to a downstream task, **the parameter updates $\Delta W$ reside in a subspace of extremely low intrinsic dimension**. 

Although the weight matrix $W \in \mathbb{R}^{4096 \times 4096}$ contains over 16 million degrees of freedom, the task manifold can typically be parameterized by a subspace of rank $r \in [4, 16]$. Full fine-tuning is violently overparameterized: updating 16 million parameters to learn a task with intrinsic rank 8 introduces immense gradient noise, catastrophic forgetting, and massive hardware waste.

---

## First-Principles Mathematical Formulation

### 1. Mathematical Notation & Dimensions

Let $W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ denote a pre-trained weight matrix in a linear or attention projection layer.
Let $x \in \mathbb{R}^{d_{\text{in}}}$ denote the input token activation.
The forward pass of the unmodified layer is:
$$h_{\text{base}} = W_0 x$$

In Low-Rank Adaptation (LoRA), the modified forward pass is parameterized as:

$$h = W_0 x + \Delta W x = W_0 x + \frac{\alpha}{r} B A x$$

Where:
- $A \in \mathbb{R}^{r \times d_{\text{in}}}$ is the down-projection matrix.
- $B \in \mathbb{R}^{d_{\text{out}} \times r}$ is the up-projection matrix.
- $r \ll \min(d_{\text{in}}, d_{\text{out}})$ is the rank hyperparameter (typically $r \in \{4, 8, 16, 32, 64\}$).
- $\alpha \in \mathbb{R}^+$ is a constant scaling hyperparameter.

| Parameter | Dimensionality | Trainable Status | Memory Footprint (FP16) |
| :--- | :--- | :--- | :--- |
| $W_0$ (Base Weights) | $\mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ | **Frozen** (Zero gradients, zero optimizer buffers) | $2 \cdot d_{\text{out}} \cdot d_{\text{in}}$ bytes |
| $A$ (Down-Projection) | $\mathbb{R}^{r \times d_{\text{in}}}$ | **Trainable** | $2 \cdot r \cdot d_{\text{in}}$ bytes |
| $B$ (Up-Projection) | $\mathbb{R}^{d_{\text{out}} \times r}$ | **Trainable** | $2 \cdot d_{\text{out}} \cdot r$ bytes |
| $\Delta W = B \cdot A$ | $\mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ | Implicit (Computed dynamically or folded) | $0$ bytes (Never materialized during training) |

### 2. Initialization Conditions & Theoretical Proof

A fundamental requirement of parameter-efficient adaptation is that **at the start of training ($t=0$), the model's forward pass must be identically equal to the pre-trained base model**:

$$h_{t=0} = W_0 x \iff \Delta W_{t=0} = 0$$

To satisfy this identity while ensuring healthy gradient propagation:
1. Matrix $A$ is initialized from a Gaussian distribution:
   $$A_{ij} \sim \mathcal{N}\left(0, \sigma^2\right), \quad \text{where } \sigma = \frac{1}{\sqrt{d_{\text{in}}}} \text{ (Kaiming normal)}$$
2. Matrix $B$ is initialized **identically to zero**:
   $$B_{ij} = 0 \quad (\forall i, j)$$

**Proof that $\Delta W_{t=0} = 0$:**
For any arbitrary input vector $x$:
$$\Delta W x = \frac{\alpha}{r} B (A x) = \frac{\alpha}{r} \mathbf{0} (A x) = \mathbf{0}$$
Thus, at step 0, the adapter contributes exactly zero perturbation. As backpropagation begins, gradients immediately flow into $B$, driving it away from zero while $A$ breaks symmetry:
$$\frac{\partial \mathcal{L}}{\partial B} = \frac{\alpha}{r} \left(\frac{\partial \mathcal{L}}{\partial h}\right) (Ax)^T \neq 0$$

### 3. The Scaling Factor $\frac{\alpha}{r}$

Why does LoRA scale the low-rank delta by $\frac{\alpha}{r}$?

When tuning neural networks, adjusting the rank $r$ from $r=4$ to $r=64$ changes the magnitude of matrix product $B A$. Because $A$ has $r$ rows, the variance of the intermediate latent representation $z = A x \in \mathbb{R}^r$ scales with $r$. Without normalization, varying $r$ would require completely re-tuning learning rates, warmup schedules, and weight decay parameters.

By fixing $\alpha$ (e.g., $\alpha = 16$ or $\alpha = 2r$), the scaling factor $\frac{\alpha}{r}$ ensures that **the spectral norm of $\Delta W$ remains approximately invariant when scaling rank $r$**, allowing engineers to decouple rank exploration from learning rate optimization.

### 4. Backpropagation & Gradient Derivation

During the backward pass, gradients of the scalar loss $\mathcal{L}$ with respect to downstream activations $\delta = \frac{\partial \mathcal{L}}{\partial h} \in \mathbb{R}^{d_{\text{out}}}$ flow into the adapter parameters:

$$\frac{\partial \mathcal{L}}{\partial B} = \frac{\alpha}{r} \delta (A x)^T \in \mathbb{R}^{d_{\text{out}} \times r}$$

$$\frac{\partial \mathcal{L}}{\partial A} = \frac{\alpha}{r} (B^T \delta) x^T \in \mathbb{R}^{r \times d_{\text{in}}}$$

And the backpropagated gradient passed to preceding layers is:

$$\frac{\partial \mathcal{L}}{\partial x} = W_0^T \delta + \frac{\alpha}{r} A^T B^T \delta$$

Crucially, **no gradients or optimizer moments are ever computed or stored for $W_0$**. For an 8B model with $r=16$, trainable parameters drop from 8,000,000,000 to approximately 20,000,000—a **$400\times$ reduction in optimizer state memory**.

### 5. Zero-Latency Inference: Weight Folding (Merging)

A major operational drawback of traditional additive adapters (e.g., Houlsby adapters) is sequential inference latency: adding extra sequential layers increases the execution depth of the model, slowing down time-per-token generation.

LoRA introduces **zero runtime inference latency**. Because matrix multiplication is distributive:
$$h = W_0 x + \frac{\alpha}{r} B A x = \left( W_0 + \frac{\alpha}{r} B A \right) x = W_{\text{merged}} x$$

Prior to production serving, the adapter weights are folded directly into the base weights in a single matrix addition:

$$W_{\text{merged}} = W_0 + \frac{\alpha}{r} B A$$

At serving time, the GPU executes a single standard GEMM kernel $W_{\text{merged}} x$. The adapter adds **$0.00$ milliseconds of latency** and **$0$ bytes of additional inference VRAM**. If a different customer requires a different adapter, the base weights can be re-constituted instantly: $W_0 = W_{\text{merged}} - \frac{\alpha}{r} B A$.

---

## Algorithmic Mechanics & Step-by-Step Computational Workflow

```mermaid
flowchart LR
    Input["Token Activation x: (B, T, d_in)"] --> Fork["Parallel Execution Fork"]
    Fork --> BaseGEMM["Frozen Base GEMM: W_0 @ x -> (B, T, d_out)"]
    Fork --> LoRADown["Matrix A: A @ x -> (B, T, r)"]
    LoRADown --> LoRAUp["Matrix B: B @ z -> (B, T, d_out)"]
    LoRAUp --> ScaleNode["Scale by (α / r)"]
    BaseGEMM --> MergeAdd["Element-wise Tensor Addition"]
    ScaleNode --> MergeAdd
    MergeAdd --> OutActivation["Output Activation h: (B, T, d_out)"]
```

### Complete Forward & Backward Tensor Shapes

| Step | Operation | Input Tensor Shapes | Output Tensor Shape | FLOPs Count |
| :--- | :--- | :--- | :--- | :--- |
| **1** | Base Forward | $x: (B, T, d_{\text{in}}), W_0: (d_{\text{out}}, d_{\text{in}})$ | $h_{\text{base}}: (B, T, d_{\text{out}})$ | $2 B T d_{\text{in}} d_{\text{out}}$ |
| **2** | LoRA Down-Projection | $x: (B, T, d_{\text{in}}), A: (r, d_{\text{in}})$ | $z: (B, T, r)$ | $2 B T d_{\text{in}} r$ |
| **3** | LoRA Up-Projection | $z: (B, T, r), B: (d_{\text{out}}, r)$ | $\Delta h: (B, T, d_{\text{out}})$ | $2 B T r d_{\text{out}}$ |
| **4** | Scaling & Residual Sum | $h_{\text{base}}, \Delta h$ | $h: (B, T, d_{\text{out}})$ | $2 B T d_{\text{out}}$ |
| **5** | Backward $\nabla_B$ | $\delta: (B, T, d_{\text{out}}), z: (B, T, r)$ | $\nabla_B: (d_{\text{out}}, r)$ | $2 B T d_{\text{out}} r$ |
| **6** | Backward $\nabla_A$ | $B^T \delta: (B, T, r), x: (B, T, d_{\text{in}})$ | $\nabla_A: (r, d_{\text{in}})$ | $2 B T d_{\text{in}} r$ |

Notice that the adapter FLOP overhead is $2 B T r (d_{\text{in}} + d_{\text{out}})$. Since $r \ll d$, this constitutes less than $0.5\%$ additional compute over the base forward pass!

### Reference Python Implementation: Pure NumPy LoRALinear Layer

```python
import numpy as np

class LoRALinearNumPy:
    def __init__(
        self, 
        d_in: int, 
        d_out: int, 
        rank: int = 8, 
        alpha: float = 16.0, 
        rng: np.random.Generator = None
    ):
        if rng is None:
            rng = np.random.default_rng(42)
            
        self.d_in = d_in
        self.d_out = d_out
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        
        # 1. Frozen base weight matrix (e.g. pre-trained weights)
        self.W_0 = rng.normal(0, np.sqrt(2.0 / d_in), (d_out, d_in))
        
        # 2. Trainable LoRA adapter matrices
        # Matrix A: Gaussian initialization (Kaiming)
        self.A = rng.normal(0, 1.0 / np.sqrt(d_in), (rank, d_in))
        # Matrix B: Zero initialization
        self.B = np.zeros((d_out, rank))
        
        # Gradient caches
        self.grad_A = np.zeros_like(self.A)
        self.grad_B = np.zeros_like(self.B)
        
    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        x: shape (Batch B, Seq_Len T, d_in)
        Returns: h = x @ W_0.T + scaling * (x @ A.T @ B.T)
        """
        self.last_x = x
        
        # Base forward pass
        base_out = np.matmul(x, self.W_0.T)
        
        # LoRA forward path
        self.last_z = np.matmul(x, self.A.T)  # (B, T, rank)
        lora_out = np.matmul(self.last_z, self.B.T) * self.scaling
        
        return base_out + lora_out
        
    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """
        grad_output: shape (B, T, d_out)
        Returns: grad_input of shape (B, T, d_in)
        """
        B_size, T_len, _ = grad_output.shape
        flat_grad = grad_output.reshape(-1, self.d_out)  # (B*T, d_out)
        flat_z = self.last_z.reshape(-1, self.rank)      # (B*T, rank)
        flat_x = self.last_x.reshape(-1, self.d_in)      # (B*T, d_in)
        
        # Gradient with respect to B: (d_out, rank)
        self.grad_B = (np.matmul(flat_grad.T, flat_z) * self.scaling)
        
        # Gradient with respect to A: (rank, d_in)
        grad_z = np.matmul(flat_grad, self.B) * self.scaling  # (B*T, rank)
        self.grad_A = np.matmul(grad_z.T, flat_x)
        
        # Gradient backpropagated to input x: (B, T, d_in)
        grad_input_base = np.matmul(grad_output, self.W_0)
        grad_input_lora = np.matmul(grad_z.reshape(B_size, T_len, self.rank), self.A)
        return grad_input_base + grad_input_lora
        
    def merge_weights(self) -> np.ndarray:
        """Folds adapter into base weights for zero-latency deployment."""
        delta_W = (np.matmul(self.B, self.A) * self.scaling)
        return self.W_0 + delta_W
```

---

## Real-World Architecture & Production Systems

### 1. QLoRA: NormalFloat4 (NF4) & Double Quantization

In 2023, Dettmers et al. introduced **QLoRA**, reducing the VRAM footprint of foundation model fine-tuning by another $4\times$, allowing a 65B parameter model to be fine-tuned on a single 48GB GPU.

QLoRA introduces three primary innovations:
1. **NF4 (NormalFloat 4) Data Type:** Pre-trained weights in deep networks naturally follow a zero-mean Gaussian distribution $\mathcal{N}(0, \sigma^2)$. Standard 4-bit integer quantization creates equidistant bins, wasting dynamic range on the tails. NF4 constructs non-equidistant quantiles where each bin contains an identical number of expected parameters:
   $$q_i = \frac{1}{2} \left( Q_X\left(\frac{i}{2^k}\right) + Q_X\left(\frac{i+1}{2^k}\right) \right)$$
   NF4 preserves empirical information theoretical entropy better than any standard FP4 or INT4 format.
2. **Double Quantization (DQ):** Quantization requires storing scale factors $c_1^{\text{FP32}}$ for every block of 64 weights. Double Quantization performs an 8-bit quantization on these 32-bit scale factors (block size 256), slashing scale memory from $0.5$ bits/param down to $0.127$ bits/param.
3. **Paged Optimizers:** Uses CUDA Unified Memory to automatically page page-locked memory between GPU VRAM and CPU RAM during gradient checkpointing memory spikes, completely eliminating Out-Of-Memory (OOM) crashes.

### 2. Target Modules: Where Should LoRA Be Applied?

Early implementations (Hu et al. 2021) attached adapters exclusively to attention projection matrices ($W_q, W_v$). Subsequent empirical studies across hundreds of benchmarks established the following rule of thumb:
- **Tuning All Linear Layers ($W_q, W_k, W_v, W_o, W_{\text{gate}}, W_{\text{up}}, W_{\text{down}}$) with lower rank ($r=8$ or $r=16$) substantially outperforms tuning only attention matrices ($W_q, W_v$) with higher rank ($r=64$).**
- Adapting the MLP layers is essential for learning novel domain-specific factual knowledge, whereas attention adapters primarily govern syntactic formatting and stylistic behavior.

---

## Comparative Decision Matrix & Trade-Off Analysis

| Fine-Tuning Methodology | Trainable Parameters | Optimizer VRAM Footprint | Serving Overhead | Multi-Task Serving Efficiency | Catastrophic Forgetting Risk |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Full Fine-Tuning (FFT)** | 100% | Ultra-High ($16\times$ model size) | Zero ($1.0\times$ base) | Catastrophic (Store full 16GB checkpoint per task)| High |
| **LoRA (Rank $r=16$)** | $0.1\% - 0.5\%$ | Low ($1.2\times$ model size) | Zero (Folded) or $+2\%$ | Exceptional (Store 50MB adapter file per task) | Near Zero |
| **QLoRA (4-bit NF4)** | $0.1\% - 0.5\%$ | Minimal ($0.6\times$ model size) | $+5-10\%$ if dequantized | Exceptional (Single 4-bit base model in VRAM) | Near Zero |
| **Prefix / Prompt Tuning**| $< 0.01\%$ | Minimal | High (Consumes context tokens)| Moderate | Zero |
| **BitFit (Bias-Only)** | $< 0.1\%$ | Minimal | Zero | High | Low |

### Prescriptive Guidelines: When to Choose LoRA vs QLoRA vs FFT
- **Choose QLoRA:** When hardware is constrained (e.g. fine-tuning an 8B model on a single 16GB or 24GB GPU, or a 70B model on two 48GB GPUs).
- **Choose 16-bit LoRA:** When access to multi-GPU clusters is available, training speed is paramount (QLoRA is $\approx 25\%$ slower due to on-the-fly dequantization kernels), and maximum numerical stability is needed.
- **Choose Full Fine-Tuning:** Only when pre-training from scratch on a completely new language (e.g. training an English LLM to speak Tamil) or completely restructuring foundational token syntax where intrinsic rank $r$ approaches model dimension $d$.

---

## Failure Modes, Edge Cases & Antipatterns

| Failure Mode | Root Cause | Observable Symptom | Detection Method | Mitigation Strategy |
| :--- | :--- | :--- | :--- | :--- |
| **Adapter Rank Under-fitting ($r$ too small)** | Down-projection bottleneck loses critical task dimensions | Loss plateaus early at high value; model fails to master complex syntax or structured logic. | Evaluate validation loss as a function of $r \in [4, 8, 16, 64]$. | Increase rank to $r=32$ or $r=64$; target all linear layers rather than $W_q, W_v$ alone. |
| **Scale Mismatch Divergence** | Setting $\alpha$ excessively high or unscaled when sweeping $r$ | Gradient norms explode; loss spikes to NaN within first 20 steps. | Monitor adapter gradient norms $\|g_A\|_2$ and $\|g_B\|_2$. | Maintain consistent ratio $\frac{\alpha}{r} = 2.0$; use AdamW with learning rate warmup. |
| **Weight Precision Cast Discrepancy on Merge** | Folding FP16 LoRA deltas into INT4/NF4 base weights directly | Severe perplexity explosion after deployment; garbled model outputs. | Evaluate perplexity before and after weight merging on validation set. | Dequantize base weights to FP16 prior to merging, or serve with dynamic runtime LoRA kernels (S-LoRA / Punica). |
| **Catastrophic Forgetting via High Learning Rate** | Using standard FFT learning rates ($10^{-5}$) on LoRA adapters | Model masters target dataset but completely forgets general reasoning and language fluency. | Benchmark on MT-Bench or MMLU before and after adaptation. | Use standard LoRA learning rates ($10^{-4}$ to $3 \times 10^{-4}$); blend $5-10\%$ general pre-training data into fine-tuning corpus. |
| **Unfrozen Base Weights Bug** | Forgetting to set `requires_grad=False` on $W_0$ | VRAM exhausts immediately (OOM); training speed drops $10\times$. | Print trainable parameters count: assert $\frac{N_{\text{train}}}{N_{\text{total}}} < 0.01$. | Ensure explicit freeze loop over all base model module parameters before attaching adapters. |

---

## Senior-Level System Design & Staff Interview Questions

### Scenario 1: Multi-Tenant Architecture Serving 1,000 Custom Enterprise Models

**Question:**
Your enterprise SaaS platform serves 1,000 distinct B2B enterprise clients. Each client fine-tunes a specialized version of LLaMA-3-8B on their proprietary internal documents. Serving 1,000 dedicated model instances would require $1,000 \times 16\text{ GB} = 16\text{ TB}$ of GPU VRAM, which is commercially non-viable. Design an end-to-end multi-tenant serving system capable of handling 5,000 requests/sec across all 1,000 fine-tuned models on a single 8-GPU cluster.

**Staff-Level Solution:**
1. **Base Model Sharing (Unified Memory Topology):**
   - We deploy an 8-GPU node running Tensor Parallelism across a **single, shared frozen base model** (LLaMA-3-8B in FP16, consuming only 16 GB VRAM across the entire cluster).
2. **Dynamic Multi-LoRA Batching (S-LoRA / Punica Architecture):**
   - Each client's fine-tuned model is serialized purely as an **adapter file** ($B$ and $A$ weight matrices with $r=16$, consuming only $\approx 35\text{ MB}$ per client). All 1,000 client adapters occupy $35\text{ GB}$ of host CPU RAM.
   - We maintain a **Least Recently Used (LRU) Adapter Cache** in GPU VRAM (holding the 100 most active client adapters, $\approx 3.5\text{ GB}$ VRAM).
   - In standard serving (vLLM), batched queries must execute the same model weights. Here, we implement **Segmented Gather-GEMM kernels (Punica / S-LoRA)**:
     - In the base forward pass, all tokens in the batch (regardless of tenant) execute the identical base weight GEMM: $H_{\text{base}} = X W_0$.
     - In the adapter forward pass, the custom CUDA kernel inspects each token's `tenant_id`, gathers the corresponding client's low-rank matrices $A_{\text{tenant}}$ and $B_{\text{tenant}}$ from the GPU cache, and computes the low-rank delta in parallel.
3. **Throughput & Hardware Economics:**
   - Instead of 1,000 dedicated GPU instances ($>\$2,000,000/\text{year}$), the entire multi-tenant workload runs on a single 8x A100 node with zero degradation in throughput and average request latency under 50ms.

---

### Scenario 2: Mathematical Derivation of Intrinsic Dimensionality and Optimal Rank

**Question:**
A junior engineer proposes setting LoRA rank $r = 512$ on an attention projection matrix of size $d=4096$, arguing that higher rank always yields superior accuracy.
1. Formally prove the parameter reduction efficiency of LoRA as a function of $r$ and $d$.
2. Derive the threshold $r^*$ at which LoRA ceases to be parameter-efficient and actually consumes *more* parameters than full fine-tuning.
3. Explain why increasing $r$ beyond a certain threshold harms out-of-distribution generalization.

**Staff-Level Analysis & Derivation:**
1. *Parameter Ratio Formulation:*
   Let base weight matrix be square: $W_0 \in \mathbb{R}^{d \times d}$.
   - Full Fine-Tuning trainable parameters: $P_{\text{FFT}} = d^2$.
   - LoRA trainable parameters: $A \in \mathbb{R}^{r \times d}$ and $B \in \mathbb{R}^{d \times r}$.
     $$P_{\text{LoRA}} = 2 \cdot r \cdot d$$
   The parameter compression ratio is:
   $$\rho(r) = \frac{P_{\text{LoRA}}}{P_{\text{FFT}}} = \frac{2 r d}{d^2} = \frac{2 r}{d}$$
   For $d = 4096$ and $r = 16$:
   $$\rho(16) = \frac{2 \cdot 16}{4096} = \frac{32}{4096} \approx 0.0078 \quad (0.78\% \text{ of base parameters})$$
2. *Break-Even Rank Threshold $r^*$ Calculation:*
   LoRA consumes fewer parameters than FFT if and only if $P_{\text{LoRA}} < P_{\text{FFT}}$:
   $$2 r d < d^2 \implies r < \frac{d}{2}$$
   Thus, the break-even threshold is $r^* = d / 2 = 2048$. If someone sets $r > 2048$, LoRA requires strictly more parameters than tuning the original weight matrix directly!
3. *Why Excessive Rank ($r=512$) Harms Generalization:*
   - **Loss of Regularization via Low-Rank Prior:** The low rank $r$ acts as a structural $L_0$ spectral regularizer, restricting parameter updates to principal directions of task variation.
   - **Spurious Correlation Memorization:** Increasing rank to $r=512$ provides excess degrees of freedom, allowing the adapter to memorize surface patterns and noise in the fine-tuning dataset, triggering catastrophic forgetting on out-of-distribution prompts. Empirical studies show that $r \in [8, 16]$ consistently matches or exceeds the validation accuracy of $r=512$ while training $30\times$ faster.

#### Candidate Evaluation Rubric

| Dimension | Junior Response | Senior Response | Staff-Level Response |
| :--- | :--- | :--- | :--- |
| **System Architecture** | Suggests spinning up 1,000 separate Docker containers or API endpoints. | Suggests loading LoRA adapters dynamically from disk per request. | Formulates unified base model sharing with Segmented Gather-GEMM kernels (S-LoRA) and LRU GPU adapter caching. |
| **Mathematical Precision** | Guesses that $r=512$ is slightly bigger. | Calculates parameter counts $2rd$ vs $d^2$ and identifies $r = d/2$ break-even. | Derives formal compression ratio $\rho(r)$, analyzes spectral norm invariance via $\alpha/r$, and explains low-rank regularization. |
| **Failure Analysis** | Mentions running out of memory. | Identifies OOM and adapter loading latency. | Deconstructs precision mismatch during quantization merges, catastrophic forgetting trade-offs, and multi-tenant cache thrashing. |

---

## Laboratory Walkthrough & Notebook Companion Guide

The companion notebook `CS-44_fine_tuning_peft.ipynb` provides an interactive, first-principles laboratory that brings this chapter's mathematical concepts into working execution.

### Interactive Laboratory Experiments
1. **From-Scratch LoRA Linear Layer:** Implements `LoRALinearNumPy` featuring forward pass, explicit Gaussian/Zero initialization, and analytical backward gradient passes.
2. **Synthetic Domain Adaptation Task:** Generates synthetic linear regression features and verifies that optimizing only rank-$r$ matrices $A$ and $B$ achieves loss convergence identical to full parameter updates.
3. **Parameter Reduction & VRAM Audit:** Programmatically audits parameter counts and static memory consumption across varying ranks $r \in [2, 4, 8, 16, 32, 64, 128]$.
4. **Weight Merging & Zero-Latency Verification:** Folds the trained adapter weights into the base weights ($W_{\text{merged}} = W_0 + \frac{\alpha}{r} B A$), empirically proving that the forward output of $W_{\text{merged}} x$ is bitwise identical to the two-stream forward pass.
5. **Rank vs. Convergence Speed Benchmark:** Sweeps rank $r$ and evaluates training loss trajectories, verifying the low-rank saturation point.

To run the laboratory:
```bash
python -m jupyter notebook curriculum/deep_dives/notebooks/CS-44_fine_tuning_peft.ipynb
```
All experiments use pure NumPy and standard Matplotlib with zero external CSV or remote network dependencies.
