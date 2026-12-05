# CS-46: LLM Serving, KV Cache & Quantization

```yaml
topic_id: CS-46
topic_name: "LLM Serving & Quantization"
curriculum_phase: "Phase 6: Modern AI & LLMs"
target_audience: "Staff Inference Engineers, LLM Serving Infrastructure Architects, Hardware Accelerator Specialists"
estimated_reading_time: "55 minutes"
companion_notebook: "CS-46_llm_serving_quantization.ipynb"
prerequisites: ["CS-10: Linear Algebra", "CS-41: Attention & Transformers", "CS-42: Pretrained LLMs"]
```

---

## Executive Summary & High-Level Architecture

Deploying modern Large Language Models into production environments represents one of the most demanding systems engineering challenges in computing history. Unlike conventional microservices or convolutional computer vision models that execute stateless, compute-bound feedforward passes, LLM inference is an asymmetrical, stateful, two-phase process: the compute-bound **Prefill Phase** followed by the severely memory-bandwidth-bound **Autoregressive Decoding Phase**.

Serving foundation models at scale requires mastering three foundational systems technologies:
1. **The KV Cache & Attention Architectures (MHA, MQA, GQA):** Storing historical key-value activation tensors in GPU High Bandwidth Memory (HBM) to eliminate redundant $O(T^2)$ prompt recomputations.
2. **PagedAttention & Virtual Memory Management (vLLM):** Eliminating massive physical GPU memory fragmentation ($60-80\%$) through non-contiguous virtual memory block allocation.
3. **Low-Precision Quantization Arithmetic (INT8, INT4, AWQ, GPTQ):** Compressing FP16 weights into integer bins, slashing DRAM bandwidth demands and doubling inference throughput without sacrificing task accuracy.

### The ELI5 Mental Model

Imagine an author writing a mystery novel:
1. **Prefill Phase (Reading the Outline):** The author reads the entire 50-page client outline all at once. Because they have the whole text in front of them, their brain reads at full speed (Compute-Bound GEMM).
2. **Decoding Phase (Writing One Word at a Time):** To write word 501, the author must remember all 500 preceding words. If they had to reread all 500 words from scratch every time they write a single new word, writing the book would take years ($O(T^2)$ recompute). 
3. **The KV Cache (The Sticky Notepad):** Instead of rereading, the author keeps a running notepad of key facts and character traits on their desk. Every time they write a word, they add one bullet point to the notepad.
4. **PagedAttention (The Binder with Numbered Pockets):** Instead of buying a 1,000-page notebook for every short story (which wastes 900 blank pages), the author uses a 3-ring binder with small 16-page sleeves. Sleeves are added only when needed.
5. **Quantization (Shorthand Abbreviations):** Instead of writing every word in exquisite calligraphy (FP16, 16 bits), the author writes in rapid shorthand (INT4, 4 bits). They can fit $4\times$ as much information on their desk, allowing them to write much faster.

```mermaid
flowchart TD
    subgraph RequestIngestion["1. Request Lifecycle & Prefill Phase"]
        UserPrompt["User Prompt: T_prompt Tokens"] --> PrefillEngine["Prefill Engine: Batched GEMM (Compute-Bound, High MFU)"]
        PrefillEngine --> InitialKV["Compute Initial Key/Value Tensors"]
        PrefillEngine --> FirstToken["Emit First Generated Token (TTFT)"]
    end

    subgraph MemoryManagement["2. PagedAttention Memory Allocation (vLLM)"]
        InitialKV --> BlockTable["Logical-to-Physical Block Table Mapping"]
        BlockTable --> PhysHBM["Physical GPU HBM Blocks (Non-Contiguous Pages, 16 Tok/Block)"]
    end

    subgraph DecodingLoop["3. Autoregressive Decoding Loop (Memory-Bandwidth Bound)"]
        FirstToken --> NextTokenGen["Decode Step: GEMV (Batch B, Seq 1)"]
        PhysHBM --> AppendKV["Append New Key/Value Slice to Allocated Page"]
        NextTokenGen --> AppendKV
        AppendKV --> Sampling["Logit Sampling & Temperature Check"]
        Sampling --> EndCondition{"Stop Token Reached?"}
        EndCondition -- No --> NextTokenGen
        EndCondition -- Yes --> StreamResponse["Stream Completed Output to Client"]
    end

    subgraph QuantizationEngine["4. Quantization Acceleration"]
        WeightsFP16["FP16 Weights: 16 GB (7B Model)"] --> Quantizer["Quantization: INT8 / INT4 (AWQ / GPTQ)"]
        Quantizer --> WeightsINT4["INT4 Weights: 4 GB (4x Memory Bandwidth Speedup)"]
        WeightsINT4 --> NextTokenGen
    end
```

---

## Motivation & First-Principles Intuition

### The Hardware Reality: The Memory Bandwidth Bottleneck

Modern deep learning practitioners frequently assume that inference latency is dictated by GPU floating-point operations (FLOPs). On modern accelerator architectures (e.g. NVIDIA H100 with $989\text{ TFLOPs}$ FP16 tensor core compute vs $3.35\text{ TB/s}$ HBM3 memory bandwidth), this assumption is **completely false during autoregressive token decoding**.

#### The Roofline Model
The operational boundary of any computational workload is governed by its **Arithmetic Intensity** ($I$), defined as floating-point operations executed per byte of memory transferred from DRAM:

$$I = \frac{\text{FLOPs}}{\text{Bytes Transferred}} \quad \left[\frac{\text{FLOPs}}{\text{Byte}}\right]$$

For an NVIDIA H100 SXM GPU:
$$I_{\text{machine}} = \frac{989 \times 10^{12} \text{ FLOPs/sec}}{3.35 \times 10^{12} \text{ Bytes/sec}} \approx 295 \text{ FLOPs/Byte}$$

- **If $I > 295$:** The workload is **Compute-Bound**. GPU cores are fully saturated; memory bandwidth is not the bottleneck. (This occurs during the **Prefill Phase** with large prompt sequence lengths).
- **If $I \ll 295$:** The workload is **Memory-Bandwidth Bound**. GPU tensor cores sit completely idle, waiting for parameter matrices to travel over the memory bus.

#### Decoding Arithmetic Intensity
During autoregressive generation of a single token ($T=1$) for a batch of $B=1$ on a 70B parameter model:
- FLOPs executed: $2 \times N = 2 \times 70 \times 10^9 = 140 \text{ GFLOPs}$.
- Bytes transferred from HBM: $70 \times 10^9 \text{ params} \times 2 \text{ bytes (FP16)} = 140 \text{ GB}$.
- Arithmetic Intensity:
  $$I_{\text{decode}} = \frac{140 \times 10^9 \text{ FLOPs}}{140 \times 10^9 \text{ Bytes}} = 1.0 \text{ FLOP/Byte} \ll 295$$

The GPU hardware utilization during single-token decoding is less than $\mathbf{0.3\%}$ of theoretical peak! Generating 1 token takes approximately the time required to stream all 140 GB of weights from memory:
$$t_{\text{token}} \approx \frac{140 \text{ GB}}{3,350 \text{ GB/s}} \approx 41.8 \text{ milliseconds} \implies 23.9 \text{ tokens/second}$$

**Conclusion:** To accelerate LLM token generation, we cannot merely add more tensor cores; **we must reduce the physical bytes transferred per token**. This makes KV cache reduction and low-bit weight quantization the core imperatives of modern serving.

---

## First-Principles Mathematical Formulation

### 1. Mathematical Notation & System Sizing

| Symbol | Definition | Canonical Scale |
| :--- | :--- | :--- |
| $L$ | Number of transformer layers in model | $32 - 80$ layers |
| $H_q$ | Number of query attention heads | $32 - 64$ heads |
| $H_{\text{kv}}$ | Number of key/value attention heads | $1 - 64$ heads |
| $d_{\text{head}}$ | Dimension of each attention head | $64 - 128$ dimensions |
| $S$ | Total sequence length (Prompt + Generated Tokens) | $2,048 - 131,072$ tokens |
| $B$ | Mini-batch size of concurrent active requests | $1 - 256$ requests |
| $b_{\text{prec}}$ | Byte precision of activations (e.g. 2 for FP16, 1 for INT8) | $1 - 2$ bytes |

### 2. KV Cache Mechanics & Memory Footprint

During autoregressive generation at position $t$, the query vector is single-token: $q_t \in \mathbb{R}^{1 \times d_{\text{model}}}$. However, attention requires evaluating $q_t$ against all historical keys $K_{1..t}$ and values $V_{1..t}$:

$$\operatorname{Attention}(q_t, K_{1..t}, V_{1..t}) = \operatorname{softmax}\left(\frac{q_t K_{1..t}^T}{\sqrt{d_k}}\right) V_{1..t}$$

By caching $K_{1..t-1}$ and $V_{1..t-1}$ in GPU memory, the model only computes the projections for the new token:
$$k_t = x_t W^K, \quad v_t = x_t W^V$$
And concatenates them to the cache:
$$K_{1..t} = [K_{1..t-1}; k_t], \quad V_{1..t} = [V_{1..t-1}; v_t]$$

#### Exact KV Cache VRAM Formula
For a model with $L$ layers, $H_{\text{kv}}$ heads, head dimension $d_{\text{head}}$, sequence length $S$, batch size $B$, and precision $b_{\text{prec}}$ bytes:

$$\text{Memory}_{\text{KV}} = 2 \times b_{\text{prec}} \times L \times H_{\text{kv}} \times d_{\text{head}} \times S \times B \quad \text{bytes}$$

Where the leading factor of 2 accounts for storing both **Keys** and **Values**.

*Concrete Calculation (LLaMA-3-70B under MHA vs GQA at $S=4096, B=32$ in FP16):*
- $L = 80$, $d_{\text{head}} = 128$, $b_{\text{prec}} = 2$ bytes.
- Under Multi-Head Attention (MHA: $H_{\text{kv}} = 64$):
  $$\text{Memory}_{\text{MHA}} = 2 \times 2 \times 80 \times 64 \times 128 \times 4096 \times 32 \approx 343.6 \text{ GB VRAM}$$
- Under Grouped-Query Attention (GQA: $H_{\text{kv}} = 8$, $8\times$ reduction):
  $$\text{Memory}_{\text{GQA}} = 2 \times 2 \times 80 \times 8 \times 128 \times 4096 \times 32 \approx 42.9 \text{ GB VRAM}$$
GQA slashes KV cache memory by **$87.5\%$**, allowing an 8-GPU serving node to handle $8\times$ larger concurrent batch sizes.

```mermaid
flowchart TD
    subgraph AttentionVariants["Comparison of Attention Cache Head Topologies"]
        subgraph MHA["Multi-Head Attention (MHA)"]
            Q1["Q1"] & Q2["Q2"] & Q3["Q3"] & Q4["Q4"]
            K1["K1"] & K2["K2"] & K3["K3"] & K4["K4"]
            V1["V1"] & V2["V2"] & V3["V3"] & V4["V4"]
            Q1 --> K1 & V1
            Q2 --> K2 & V2
            Q3 --> K3 & V3
            Q4 --> K4 & V4
        end

        subgraph GQA["Grouped-Query Attention (GQA: 4 Queries share 1 KV)"]
            GQ1["Q1"] & GQ2["Q2"] & GQ3["Q3"] & GQ4["Q4"]
            GK1["K1 (Shared)"]
            GV1["V1 (Shared)"]
            GQ1 & GQ2 & GQ3 & GQ4 --> GK1 & GV1
        end

        subgraph MQA["Multi-Query Attention (MQA: All Queries share 1 KV)"]
            MQ1["Q1"] & MQ2["Q2"] & MQ3["Q3"] & MQ4["Q4"]
            MK["K (Single Global)"]
            MV["V (Single Global)"]
            MQ1 & MQ2 & MQ3 & MQ4 --> MK & MV
        end
    end
```

### 3. PagedAttention Mathematics & Virtual Block Allocation

Conventional serving engines allocate a contiguous tensor of shape $(B, 2, L, H_{\text{kv}}, S_{\text{max}}, d_{\text{head}})$ upon request arrival. If $S_{\text{max}} = 8192$ but the user's prompt and completion total only 800 tokens, **$90\%$ of the allocated VRAM is completely wasted**.

**PagedAttention (Kwon et al., 2023)** partitions the KV cache of each sequence into fixed-size **Physical Blocks** of size $B_{\text{size}}$ (typically 16 tokens):
Let logical token index $t$ be mapped to a block coordinate:

$$\text{block\_number} = \left\lfloor \frac{t}{B_{\text{size}}} \right\rfloor, \quad \text{block\_offset} = t \pmod{B_{\text{size}}}$$

A dynamic **Block Table** maps logical sequence blocks to arbitrary, non-contiguous physical GPU pages:
$$\text{Physical Address} = \operatorname{BlockTable}(\text{request\_id}, \text{block\_number}) \times B_{\text{size}} + \text{block\_offset}$$

This eliminates internal and external memory fragmentation entirely, reducing waste to the tail fraction of the final incomplete block ($< 4\%$).

### 4. Quantization Theory: Uniform Affine & Symmetric Formulation

Quantization maps continuous 16-bit or 32-bit floating-point tensors $X \in [\alpha, \beta]$ into discrete $b$-bit integer representations $q \in [q_{\text{min}}, q_{\text{max}}]$.

#### A. Uniform Affine (Asymmetric) Quantization
Used when data distribution is asymmetric (e.g. ReLU activations or attention weights where $X \ge 0$):

$$S = \frac{\beta - \alpha}{2^b - 1}, \quad Z = \operatorname{round}\left(-\frac{\alpha}{S}\right)$$

$$q = \operatorname{clip}\left(\operatorname{round}\left(\frac{X}{S}\right) + Z, \quad 0, \quad 2^b - 1\right)$$

Dequantization to reconstruct the floating-point approximation $\hat{X}$:

$$\hat{X} = S \cdot (q - Z)$$

#### B. Uniform Symmetric Quantization
Used for zero-mean distributions (e.g. transformer weight matrices):
Setting $\alpha = -\beta$ ensures the zero-point $Z = 0$, eliminating integer addition overhead during matrix multiply:

$$S = \frac{\max(|X|)}{2^{b-1} - 1}$$

$$q = \operatorname{clip}\left(\operatorname{round}\left(\frac{X}{S}\right), \quad -(2^{b-1} - 1), \quad 2^{b-1} - 1\right)$$

$$\hat{X} = S \cdot q$$

### 5. Advanced Post-Training Quantization: AWQ and GPTQ

#### A. Activation-Aware Weight Quantization (AWQ)
Lin et al. (2023) discovered that **not all weights are equally important: protecting the top 1% of salient weights completely prevents perplexity degradation**. Furthermore, weight saliency is not determined by weight magnitude, but by the magnitude of the *activations* passing through them:
$$S_W = \mathbf{s}_X = \mathbb{E}[|X|]$$
AWQ optimizes an per-channel scaling matrix $s$ to minimize reconstruction error:
$$W' = W \cdot \operatorname{diag}(s), \quad X' = \operatorname{diag}(s)^{-1} X$$
Protecting salient channels allows 4-bit integer weights (INT4) to achieve performance indistinguishable from FP16 baselines.

#### B. GPTQ: Second-Order Error Compensation
GPTQ (Frantar et al., 2022) formulates quantization as a constrained optimization problem minimizing squared output perturbation:
$$\arg\min_{\hat{W}} \|W X - \hat{W} X\|_2^2$$
Using the inverse Hessian matrix $H = 2 X X^T$, GPTQ quantifies column $q$ and updates all remaining unquantized weights via second-order compensation:
$$W_{:, j} \leftarrow W_{:, j} - \frac{w_q - \hat{w}_q}{[H^{-1}]_{qq}} [H^{-1}]_{:, q}$$

---

## Algorithmic Mechanics & Step-by-Step Computational Workflow

```mermaid
flowchart LR
    FloatInput["FP32 / FP16 Weight Matrix W"] --> AbsMax["Compute AbsMax per Channel / Block"]
    AbsMax --> ScaleCalc["Calculate Scale Factor S = Max / (2^(b-1) - 1)"]
    ScaleCalc --> RoundInt["Quantize: q = Clip(Round(W / S))"]
    RoundInt --> PackedStorage["Pack into INT4 / INT8 Bitstream"]
    PackedStorage --> InferenceEngine["Runtime GEMV Kernel (vLLM / TensorRT-LLM)"]
    InferenceEngine --> FusedDequant["On-the-Fly SRAM Dequantization to FP16"]
    FusedDequant --> CoreGEMM["Tensor Core Multiply-Accumulate"]
```

### Reference Python Implementation: Pure NumPy KV Cache & Quantization Suite

```python
import numpy as np

class AutoregressiveKVCache:
    """Simulates an autoregressive KV cache for a single transformer layer."""
    def __init__(self, num_heads: int, head_dim: int, max_seq_len: int = 1024):
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.current_len = 0
        
        # Pre-allocate cache buffers: (H, max_len, d_head)
        self.k_cache = np.zeros((num_heads, max_seq_len, head_dim))
        self.v_cache = np.zeros((num_heads, max_seq_len, head_dim))
        
    def step(self, q_t: np.ndarray, k_t: np.ndarray, v_t: np.ndarray) -> np.ndarray:
        """
        Processes single-token step at position t.
        q_t, k_t, v_t: shape (num_heads, 1, head_dim)
        """
        pos = self.current_len
        self.k_cache[:, pos:pos+1, :] = k_t
        self.v_cache[:, pos:pos+1, :] = v_t
        self.current_len += 1
        
        # Slices up to current token
        active_k = self.k_cache[:, :self.current_len, :]  # (H, current_len, d_head)
        active_v = self.v_cache[:, :self.current_len, :]  # (H, current_len, d_head)
        
        # Compute scaled dot product: (H, 1, d_head) @ (H, d_head, current_len) -> (H, 1, current_len)
        scores = np.matmul(q_t, np.swapaxes(active_k, -1, -2)) / np.sqrt(self.head_dim)
        exp_s = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
        weights = exp_s / np.sum(exp_s, axis=-1, keepdims=True)
        
        # Context output: (H, 1, current_len) @ (H, current_len, d_head) -> (H, 1, d_head)
        out = np.matmul(weights, active_v)
        return out

def symmetric_int8_quantize(W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Executes symmetric per-channel INT8 quantization.
    W: shape (d_out, d_in)
    """
    # Max absolute value per output channel
    max_val = np.max(np.abs(W), axis=1, keepdims=True)
    scale = max_val / 127.0
    scale = np.maximum(scale, 1e-8)  # prevent div by zero
    
    # Quantize to int8
    q = np.clip(np.round(W / scale), -127, 127).astype(np.int8)
    return q, scale

def symmetric_int8_dequantize(q: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Reconstructs FP16/FP32 tensor from INT8 and scale."""
    return q.astype(np.float32) * scale
```

---

## Real-World Architecture & Production Systems

### 1. The Serving Engine Landscape: vLLM, TensorRT-LLM & SGLang

Modern LLM serving infrastructure is dominated by high-performance inference engines:
- **vLLM:** The open-source standard pioneered by UC Berkeley. Implements PagedAttention, continuous batching (dynamic iteration-level scheduling), and multi-GPU tensor parallelism.
- **TensorRT-LLM (NVIDIA):** Proprietary, highly-optimized CUDA kernel suite featuring deep kernel fusion (e.g. GeMM + Bias + RMSNorm fused into a single kernel) and in-flight batching.
- **SGLang:** Designed for structured generation and multi-call agent workflows, featuring RadixAttention (dynamic prefix tree caching that automatically caches common system prompt prefixes across requests).

### 2. Speculative Decoding: Overcoming the Memory Wall

Because decoding is memory-bandwidth bound ($I \approx 1$), executing a forward pass on a 70B model takes almost the same amount of time whether processing 1 token or 5 tokens!

**Speculative Decoding (Leviathan et al. 2023):**
1. A tiny, high-speed **Draft Model** (e.g. LLaMA-3-1B) generates $K=5$ candidate tokens autoregressively: $(\hat{x}_1, \dots, \hat{x}_5)$.
2. The massive **Target Model** (e.g. LLaMA-3-70B) receives all 5 candidate tokens simultaneously in a **single forward pass** (Prefill GEMM).
3. The target model verifies the candidates in parallel using modified rejection sampling:
   $$P(\text{accept } \hat{x}_k) = \min\left(1, \frac{P_{\text{target}}(\hat{x}_k)}{P_{\text{draft}}(\hat{x}_k)}\right)$$
If all 5 tokens are accepted, the serving engine achieved a **$5\times$ speedup** while producing mathematical outputs bitwise identical to querying the 70B model directly!

---

## Comparative Decision Matrix & Trade-Off Analysis

| Quantization Format | Bits per Weight | Storage Compression | Throughput Speedup | Perplexity Impact | Calibration Dataset Required |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **FP16 / BF16 (Baseline)**| 16 bits | $1.0\times$ (16 GB for 8B) | $1.0\times$ (Baseline) | $0.00$ nats (Zero loss) | None |
| **FP8 (E4M3 / E5M2)** | 8 bits | $2.0\times$ (8 GB for 8B) | $1.8\times - 2.2\times$ | $< 0.01$ nats (Near-zero) | Minimal (Simple scaling factors) |
| **INT8 SmoothQuant (W8A8)**| 8 bits | $2.0\times$ (8 GB for 8B) | $1.5\times - 1.9\times$ | $< 0.02$ nats | Yes ($\approx 512$ tokens) |
| **AWQ (W4A16)** | 4 bits | $4.0\times$ (4 GB for 8B) | $2.5\times - 3.8\times$ | $< 0.05$ nats | Yes ($\approx 128$ sequences) |
| **GPTQ (W4A16)** | 4 bits | $4.0\times$ (4 GB for 8B) | $2.3\times - 3.5\times$ | $< 0.06$ nats | Yes ($\approx 128$ sequences) |
| **2-Bit Extreme (AQLM/BitNet)**| 2 bits | $8.0\times$ (2 GB for 8B) | $3.5\times - 5.0\times$ | Moderate ($+0.3 - 0.8$ nats)| Heavy (Requires fine-tuning) |

### Prescriptive Quantization Selection Rules
- **Use FP8:** On NVIDIA Ada Lovelace / Hopper architectures (L40S, H100) where native FP8 Tensor Cores exist. Delivers $2\times$ throughput with zero engineering tuning.
- **Use AWQ (W4A16):** For serving latency-sensitive chatbots on Ampere (A100) or consumer GPUs (RTX 3090/4090). AWQ preserves instruction-following and coding capabilities better than GPTQ under low bit widths.
- **Use GQA + PagedAttention:** Mandatory baseline for all production deployments regardless of quantization format.

---

## Failure Modes, Edge Cases & Antipatterns

| Failure Mode | Root Cause | Observable Symptom | Detection Method | Mitigation Strategy |
| :--- | :--- | :--- | :--- | :--- |
| **Activation Outlier Clamping in INT8** | Emergent outliers in attention/FFN activations ($> 100\times$ normal) | Catastrophic perplexity explosion; model outputs repetitive gibberish. | Inspect maximum channel activation: $\max_i |X_{:, i}|$. | Use SmoothQuant (migrating scale from activations to weights) or preserve outlier channels in FP16. |
| **KV Cache VRAM Eviction OOM** | Concurrently batched requests exceed physical GPU block table | Server process crashes with CUDA Out of Memory error. | Track vLLM block allocation ratio: alert if $\text{usage} > 95\%$. | Implement dynamic request preemption (swap victim KV blocks to CPU RAM, or recompute). |
| **Speculative Decoding Acceptance Collapse** | Draft model and target model tokenizers have vocabulary mismatch | Speculative acceptance rate drops from $75\%$ to $< 10\%$; inference slows down. | Log average accepted tokens per step $\alpha_{\text{spec}}$. | Enforce identical tokenizers between draft and target models; fine-tune draft model on target outputs. |
| **Static Buffer Allocation Antipattern** | Pre-allocating contiguous tensor buffers for $S_{\text{max}}$ | Serving capacity limited to 4 concurrent streams; $80\%$ of GPU memory unused. | Audit GPU memory allocation profile during serving. | Migrate serving pipeline to PagedAttention (vLLM / SGLang). |
| **Calibration Data Bias in AWQ/GPTQ** | Quantizing using domain-mismatched calibration data (e.g. only English text) | Severe degradation on code generation, JSON parsing, or multilingual queries. | Benchmark quantized model on diverse eval splits (HumanEval, GSM8k, Multilingual). | Curate a balanced calibration dataset containing code, math, and conversational dialogue. |

---

## Senior-Level System Design & Staff Interview Questions

### Scenario 1: Sizing Infrastructure for an Enterprise 100,000 Concurrent User Service

**Question:**
You are the Lead Systems Architect designing an LLM serving cluster for an enterprise coding assistant. Specifications:
- Model: LLaMA-3-70B ($L=80, d_{\text{head}}=128, H_q=64, H_{\text{kv}}=8$).
- Workload: 1,000 concurrent active requests.
- Average prompt length: 2,000 tokens. Average generation length: 500 tokens (Total $S = 2,500$).
- Target TTFT (Time-to-First-Token): $< 500\text{ ms}$.
- Target Generation Throughput: $\ge 30 \text{ tokens/sec}$ per stream.
Calculate total GPU requirements under FP16 vs INT4-AWQ with PagedAttention on NVIDIA H100 SXM5 (80GB VRAM, $3.35\text{ TB/s}$ bandwidth).

**Staff-Level Solution:**
1. *Model Parameter Memory:*
   - In FP16: $70 \times 10^9 \times 2 \text{ bytes} \approx 140 \text{ GB}$.
   - In INT4-AWQ: $70 \times 10^9 \times 0.5 \text{ bytes} \approx 35 \text{ GB}$ (plus $\approx 2 \text{ GB}$ for scale buffers $= 37 \text{ GB}$).
2. *KV Cache Memory per Stream ($S=2,500$, FP16 precision):*
   Using the GQA formula ($H_{\text{kv}} = 8$):
   $$\text{KV}_{\text{stream}} = 2 \times 2 \times 80 \times 8 \times 128 \times 2500 \approx 819.2 \times 10^6 \text{ bytes} \approx 0.819 \text{ GB per stream}$$
   For 1,000 concurrent requests:
   $$\text{Total KV Memory} = 1,000 \times 0.819 \text{ GB} \approx 819.2 \text{ GB VRAM}$$
3. *Total Cluster VRAM Demand:*
   - **FP16 Deployment:** Model ($140\text{ GB}$) + KV Cache ($819\text{ GB}$) $= 959\text{ GB VRAM}$.
     Requires $\lceil 959 / 80 \rceil = 12$ H100 GPUs (typically deployed as two 8-GPU nodes = 16 H100 GPUs).
   - **INT4-AWQ Deployment with FP8 KV Cache:**
     If KV cache is also quantized to FP8 ($b_{\text{prec}} = 1$), KV cache memory drops by $2\times$ to $409.6\text{ GB}$.
     Total memory: Model ($37\text{ GB}$) + KV Cache ($410\text{ GB}$) $= 447\text{ GB VRAM}$.
     Requires $\lceil 447 / 80 \rceil = 6$ H100 GPUs (deploys cleanly on a single 8-GPU node).
4. *Throughput & Bandwidth Feasibility:*
   On a single 8-GPU node with Tensor Parallelism (TP=8), aggregate memory bandwidth is:
   $$\text{BW}_{\text{total}} = 8 \times 3,350 \text{ GB/s} = 26,800 \text{ GB/s} = 26.8 \text{ TB/s}$$
   Reading the 37 GB INT4 model takes:
   $$t_{\text{read}} = \frac{37 \text{ GB}}{26,800 \text{ GB/s}} \approx 1.38 \text{ milliseconds per decode step}$$
   Batching 1,000 streams across the node yields aggregate throughput:
   $$\text{Tokens/sec} = \frac{1,000 \text{ tokens}}{0.00138 \text{ s}} \approx 724,000 \text{ tokens/sec} \implies > 700 \text{ tok/s per user}$$
   The single 8-GPU INT4-AWQ node easily satisfies all SLA requirements, reducing infrastructure hardware costs by **$50\%$**.

---

### Scenario 2: Diagnosing and Curing the Emergent Activation Outlier Problem

**Question:**
When attempting to quantize a 175B parameter transformer using naive Post-Training INT8 Quantization (W8A8), validation perplexity explodes from 8.2 to 142.0.
1. Explain the architectural origin of emergent activation outliers in large transformers (Dettmers et al., 2022).
2. Formulate the mathematical mechanism of **SmoothQuant** and demonstrate how it preserves 100% of INT8 GEMM efficiency while eliminating outlier distortion.

**Staff-Level Analysis & Derivation:**
1. *The Origin of Emergent Activation Outliers:*
   When transformer parameter scale exceeds $6.7\text{B}$ parameters, a sharp phase transition occurs: **activation magnitudes in a small subset of hidden dimensions ($\approx 0.1\%$ of channels) suddenly explode to $+60.0$ to $+100.0$**, whereas $99.9\%$ of channels remain bounded within $[-2.0, +2.0]$.
   These outlier features are critical: they encode high-level linguistic coordination and attention sink routing.
   When performing naive per-tensor INT8 quantization on activations:
   $$S_X = \frac{100.0}{127} \approx 0.787$$
   For the $99.9\%$ of normal channels whose values are $\in [-1.0, 1.0]$, dividing by $0.787$ and rounding compresses all values to $\{-1, 0, 1\}$. Massive quantization noise destroys the model's representations.
2. *The SmoothQuant Formulation (Xiao et al., 2023):*
   SmoothQuant observes that **weights are easy to quantize (spatially uniform), but activations are hard to quantize (channel outliers)**.
   Matrix multiplication is linear: $Y = X W = (X \cdot \operatorname{diag}(s)^{-1}) \cdot (\operatorname{diag}(s) \cdot W) = \hat{X} \hat{W}$.
   We can mathematically migrate quantization difficulty from activations to weights by dividing activation channels by a per-channel smoothing factor $s \in \mathbb{R}^d$ and multiplying the corresponding weight rows by $s$:
   $$s_j = \frac{\max(|X_{:, j}|)^\alpha}{\max(|W_{j, :}|)^{1 - \alpha}}$$
   Where $\alpha \in [0, 1]$ is a migration strength hyperparameter (typically $\alpha = 0.5$ for optimal symmetry).
   - The smoothed activations $\hat{X} = X \cdot \operatorname{diag}(s)^{-1}$ have their extreme outlier spikes compressed down to normal dynamic range.
   - The scaled weights $\hat{W} = \operatorname{diag}(s) \cdot W$ absorb the scale without exceeding INT8 dynamic range, because weight matrices have zero activation spikes.
   Both $\hat{X}$ and $\hat{W}$ can now be quantized into INT8 with negligible error, allowing the serving hardware to execute compiled INT8 Tensor Core GEMMs ($2\times$ faster than FP16) with zero perplexity loss.

#### Candidate Evaluation Rubric

| Dimension | Junior Response | Senior Response | Staff-Level Response |
| :--- | :--- | :--- | :--- |
| **Roofline & Serving Limits** | Assumes GPUs are slow because LLMs have too many math operations. | Distinguishes between prefill and decoding phases; explains memory bandwidth bounds. | Formulates exact Arithmetic Intensity ($I = \text{FLOPs}/\text{Bytes}$), proves why decoding is bounded by DRAM bandwidth, and calculates token generation speeds from memory clock rates. |
| **System Sizing** | Computes model size only ($70\text{B} \times 2 = 140\text{ GB}$) and ignores KV cache. | Calculates KV cache memory for MHA and sizes total VRAM. | Accurately models GQA reduction, sizes PagedAttention block tables, and calculates multi-GPU Tensor Parallel aggregate bandwidth. |
| **Quantization Outliers** | Suggests clipping outliers to $[-3, 3]$. | Explains that outliers carry critical information and suggests keeping them in FP16. | Mathematically derives SmoothQuant channel migration ($s_j$), inverse scaling invariance ($X s^{-1} \cdot s W$), and proves how INT8 GEMM tensor core acceleration is preserved. |

---

## Laboratory Walkthrough & Notebook Companion Guide

The companion notebook `CS-46_llm_serving_quantization.ipynb` provides an interactive, first-principles laboratory exploring serving and quantization mechanics.

### Interactive Laboratory Experiments
1. **Autoregressive KV Cache Simulator:** Implements `AutoregressiveKVCache` in pure NumPy, proving that caching historical Key/Value slices maintains $O(1)$ per-token computational complexity compared to $O(T^2)$ recomputation.
2. **Attention Topology Comparison (MHA vs GQA vs MQA):** Empirically compares memory footprints across varying head group ratios.
3. **Uniform Quantization Suite:** Implements symmetric per-channel INT8 and asymmetric INT4 quantization and dequantization functions from scratch.
4. **Quantization Noise & Error Spectrum:** Measures Root Mean Squared Error (RMSE) and Signal-to-Quantization-Noise Ratio (SQNR) as a function of bit width $b \in [2, 3, 4, 8, 16]$.
5. **PagedAttention Block Table Simulation:** Simulates logical-to-physical page allocation, demonstrating how non-contiguous paging eliminates memory fragmentation under variable prompt lengths.

To launch the laboratory:
```bash
python -m jupyter notebook curriculum/deep_dives/notebooks/CS-46_llm_serving_quantization.ipynb
```
All code is 100% self-contained with pure NumPy and Matplotlib, with zero external file or network dependencies.
