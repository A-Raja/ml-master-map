# Mathematical Companion to Parts 47–60: Model Compression, Quantization & Hardware Optimization

This companion provides a rigorous mathematical treatment of neural network compression, low-precision arithmetic, and hardware execution optimization as covered in Parts 47 through 60 of the ML/AI Master Curriculum. It covers affine and symmetric INT8 quantization, quantized matrix multiplication (GEMM), NormalFloat4 (NF4) information-theoretic quantile binning (QLoRA), first- and second-order Taylor series pruning saliency (Optimal Brain Damage), and Knowledge Distillation temperature gradient dynamics ($T^2$ scaling).

---

## 1. Low-Precision Arithmetic: Affine & Symmetric INT8 Quantization

### 1.1 The Integer GEMM Transformation

#### Real-World Problem Context
Serving large deep neural networks (e.g., modern Transformer architectures with 7B to 70B parameters) in FP16 or FP32 precision imposes severe memory and compute constraints. A 70B parameter model in FP16 requires 140 GB of GPU High Bandwidth Memory (HBM) purely to store weight tensors, requiring multiple high-end enterprise GPUs (e.g., 2x Nvidia H100 80GB nodes) simply to load the model into memory. 

Furthermore, during autoregressive token generation, decoding is memory-bandwidth bound: streaming 140 GB of weights from HBM to on-chip SRAM for every generated token throttles throughput to low tokens per second per dollar. Quantizing weights and activations to 8-bit integers (INT8) cuts the memory footprint by 50% (from 140 GB down to 70 GB) and quadruples arithmetic compute throughput using specialized INT8 Tensor Cores (DP4A and Tensor Core INT8 MMA instructions).

#### Geometric Intuition
Imagine mapping a continuous gradient of infinite shades of gray between pure black ($x_{\min}$) and pure white ($x_{\max}$) onto a paint-by-numbers palette with exactly 256 discrete gray plastic cups ($q \in [-128, 127]$). Quantization is the rule for snapping each continuous color to the nearest discrete plastic cup. Symmetric quantization places cup #0 exactly at zero voltage, while affine (asymmetric) quantization allows shifting the entire grid via an integer offset (zero-point $Z$) to handle asymmetric activation distributions like ReLU or GeLU.

```mermaid
graph LR
    subgraph "Continuous Domain R"
        Real["FP32/FP16 Range [x_min, x_max]"]
    end
    subgraph "Affine Linear Mapping"
        Scale["Scale Factor S = (x_max - x_min) / (q_max - q_min)"]
        ZP["Zero-Point Z = round(-x_min / S) + q_min"]
        Quant["q = clip(round(x / S) + Z, q_min, q_max)"]
    end
    subgraph "Discrete Domain INT8"
        Int8["Integer Grid [-128, 127] or [0, 255]"]
    end
    Real --> Scale
    Real --> ZP
    Scale --> Quant
    ZP --> Quant
    Quant --> Int8
```

#### Mathematical Mechanism
Quantization establishes an affine mapping between a continuous real-valued tensor $x \in [\alpha, \beta] \subset \mathbb{R}$ and a discrete integer representation $q \in [q_{\min}, q_{\max}] \subset \mathbb{Z}$.
For signed 8-bit integers, $q_{\min} = -128$ and $q_{\max} = 127$. For unsigned integers, $q_{\min} = 0$ and $q_{\max} = 255$.

##### 1. Affine Scale and Zero-Point Formulation
The continuous value $x$ is approximated by the dequantization equation:
$$ \hat{x} = S (q - Z) $$
where:
- $S \in \mathbb{R}^+$ is the positive real-valued **scale factor**, representing the continuous step size between consecutive integer levels.
- $Z \in \mathbb{Z}$ is the integer **zero-point**, ensuring that the real continuous value $0.0$ maps exactly to a representable integer (critical for zero-padding in convolutions and sparsity masks).

To map the real dynamic range $[x_{\min}, x_{\max}]$ to $[q_{\min}, q_{\max}]$:
$$ S = \frac{x_{\max} - x_{\min}}{q_{\max} - q_{\min}} $$
Setting $x = 0$ in the dequantization equation yields:
$$ 0.0 = S (q_0 - Z) \implies Z = \text{round}\left( -\frac{x_{\min}}{S} \right) + q_{\min} $$
The forward quantization operator is:
$$ q = \text{quantize}(x; S, Z) = \text{clip}\left( \left\lfloor \frac{x}{S} \right\rceil + Z, \, q_{\min}, \, q_{\max} \right) $$
where $\lfloor \cdot \rceil$ denotes the round-to-nearest-even integer operator.

##### 2. Quantized Matrix Multiplication (Integer GEMM)
Let $X \in \mathbb{R}^{M \times K}$ be an activation matrix and $W \in \mathbb{R}^{K \times N}$ be a weight matrix.
Let their affine quantized representations be:
$$ X \approx S_X (Q_X - Z_X \mathbf{1}_{M \times K}), \quad W \approx S_W (Q_W - Z_W \mathbf{1}_{K \times N}) $$
The matrix product $Y = X W$ expands algebraically:
$$ Y = S_X S_W \left( Q_X - Z_X \mathbf{1} \right) \left( Q_W - Z_W \mathbf{1} \right) $$
Expanding the product of differences:
$$ Y = S_X S_W \left[ Q_X Q_W - Z_W Q_X \mathbf{1}_{K \times N} - Z_X \mathbf{1}_{M \times K} Q_W + Z_X Z_W K \mathbf{1}_{M \times N} \right] $$
Observe how this enables high-performance integer execution:
1. **Core Kernel ($Q_X Q_W$)**: Pure integer matrix-matrix multiplication ($\text{INT8} \times \text{INT8} \to \text{INT32}$ accumulator), executing at maximal hardware FLOP rates on Tensor Cores.
2. **Offline Weight Reduction ($Z_X \mathbf{1} Q_W$)**: The column-sum vector of weights $\sum_{k=1}^K Q_{W, kj}$ can be precomputed ahead of time during compilation.
3. **Runtime Activation Reduction ($Z_W Q_X \mathbf{1}$)**: The row-sum vector $\sum_{k=1}^K Q_{X, ik}$ is computed during the forward pass in $\mathcal{O}(M K)$ time.
4. **Rescaling ($S_X S_W$)**: The INT32 accumulated sum is converted back to FP16/BF16 via a single fused multiply-scale instruction before output.

#### Justification & Alternatives
- **Symmetric versus Affine Quantization**: Symmetric quantization constrains the zero-point $Z = 0$ and forces a symmetric range $[-x_{\max}, x_{\max}]$:
  $$ S_{\text{sym}} = \frac{\max(|x_{\min}|, |x_{\max}|)}{q_{\max}} $$
  Because $Z = 0$, the cross-terms $Z_W Q_X$ and $Z_X Q_W$ vanish completely, reducing the GEMM equation to $Y = S_X S_W (Q_X Q_W)$. While symmetric quantization is computationally simpler and faster, it wastes up to 50% of integer bit-levels on asymmetric activation distributions (e.g., post-ReLU activations where $x < 0$ is zero). Production engines use symmetric quantization for weights (which are zero-centered) and affine quantization for activations.

---

## 2. NormalFloat4 (NF4) & Information-Theoretic Optimal Quantization

### 2.1 The QLoRA Quantile Frontier for Normal Distributions

#### Real-World Problem Context
While INT8 quantization cuts memory in half, fine-tuning massive models on consumer hardware requires 4-bit precision (reducing a 70B model to ~35 GB VRAM, fitting onto a single 48GB GPU). However, standard uniform 4-bit integers (INT4) provide only $2^4 = 16$ discrete bins. Uniform spacing across the dynamic range leads to severe quantization error because neural network weights are *not* uniformly distributed; they follow a bell-shaped Gaussian distribution $\mathcal{N}(0, \sigma^2)$ centered at zero. 

Uniform bins allocate excessive representation capacity to sparse outliers in the tails while quantizing the densely populated region near zero with coarse, destructive steps. Dettmers et al. (2023) developed the **NormalFloat4 (NF4)** data type for QLoRA, deriving an information-theoretically optimal quantile quantization scheme.

#### Geometric Intuition
Imagine 1,000 people standing in a stadium. 900 people are clustered tightly in the center circle, while 100 people are scattered around the outer perimeter. If you place 16 equally spaced bus stops across the stadium (uniform quantization), 12 bus stops sit in empty fields serving almost nobody, while the 900 people in the center are jammed into only 2 bus stops. NF4 places the 16 bus stops so that *every single bus stop serves exactly the same number of people* ($1/16$-th of the population mass), minimizing total passenger walking distance (quantization error).

```mermaid
graph TD
    subgraph "Standard Normal Distribution N(0, 1)"
        Gauss["Weight Distribution P(X) ~ N(0, 1)"]
    end
    subgraph "Equal-Area Quantile Partitioning"
        Bins["16 Bins each containing exactly 1/16 (6.25%) Probability Mass"]
        Integral["q_i such that ∫_{q_i}^{q_{i+1}} p(x) dx = 1/16"]
    end
    subgraph "NF4 Discrete Codebook"
        Code["Exact 16 Constant Float Values in [-1.0, 1.0]"]
    end
    Gauss --> Bins --> Integral --> Code
```

#### Mathematical Mechanism
Information theory dictates that a discrete quantization codebook $\mathcal{Q} = \{q_0, q_1, \dots, q_{2^k - 1}\}$ achieves maximum Shannon entropy (and minimum reconstruction error) when every quantization bin has equal probability mass under the data distribution:
$$ \mathbb{P}(X \in [b_i, b_{i+1}]) = \frac{1}{2^k}, \quad \forall i \in \{0, 1, \dots, 2^k - 1\} $$

##### Derivation of NF4 Quantile Boundaries
Let $X \sim \mathcal{N}(0, 1)$ be a zero-mean, unit-variance standard normal variable with cumulative distribution function:
$$ \Phi(x) = \frac{1}{\sqrt{2\pi}} \int_{-\infty}^x e^{-u^2 / 2} du $$
Let $Q_X(p) = \Phi^{-1}(p)$ denote the quantile function (probit function).
For a 4-bit representation ($k = 4$, $2^k = 16$ levels), the quantile boundary points $b_i$ are:
$$ b_i = Q_X\left( \frac{i}{16} \right), \quad i \in \{0, 1, \dots, 16\} $$
The optimal codebook centroid $q_i$ for bin $i$ is calculated as the expected value or midpoint of the quantiles:
$$ q_i = \frac{1}{2} \left[ Q_X\left( \frac{i}{2^k} \right) + Q_X\left( \frac{i+1}{2^k} \right) \right] $$
To ensure that $0.0$ is represented exactly with zero error, the distribution is split into positive and negative halves, creating an asymmetric zero-point at codebook index 7. The resulting codebook is normalized so that values span $[-1.0, 1.0]$:
$$ \mathcal{Q}_{\text{NF4}} = \begin{bmatrix}
-1.0000, & -0.6962, & -0.5251, & -0.3949, \\
-0.2844, & -0.1848, & -0.0911, & 0.0000, \\
0.0796, & 0.1609, & 0.2461, & 0.3379, \\
0.4407, & 0.5626, & 0.7230, & 1.0000
\end{bmatrix} $$

##### Double Quantization (DQ) Footprint Reduction
In standard block-wise quantization (block size $B = 64$), each block of 64 weights stores an FP32 scale constant $S$, introducing an overhead of:
$$ \frac{32 \text{ bits}}{64} = 0.5 \text{ bits per parameter} $$
Double Quantization treats the scale constants $S$ as inputs to a second 8-bit FP8 quantization stage with block size $B_2 = 256$:
$$ \text{Overhead}_{\text{DQ}} = \frac{8 \text{ bits}}{64} + \frac{32 \text{ bits}}{64 \times 256} = 0.125 + 0.00195 \approx 0.127 \text{ bits per parameter} $$
This slashes memory overhead by $74\%$, saving 3 GB of VRAM on a 65B parameter model.

---

## 3. Pruning Saliency: Taylor Expansions & Optimal Brain Damage

### 3.1 First-Order versus Second-Order Saliency Metrics

#### Real-World Problem Context
Deep neural networks are heavily overparameterized: up to 80% of weight connections can be pruned to zero without degrading task accuracy. However, removing weights naively based on magnitude ($|w_i| < \epsilon$) degrades model performance when small-magnitude weights are critical to gradient flow (e.g., in normalization layers or residual skip projections). 

Engineers require a principled, mathematically rigorous saliency metric to predict exactly how much the loss function $\mathcal{L}$ will increase if weight $w_i$ is zeroed out.

#### Mathematical Mechanism
Let $W \in \mathbb{R}^N$ denote all network parameters. When weight $w_i$ is pruned to 0, the parameter perturbation vector is:
$$ \Delta W = [0, \dots, 0, -w_i, 0, \dots, 0]^T = -w_i e_i $$
Expanding the objective loss function $\mathcal{L}(W + \Delta W)$ in a multi-variable Taylor series around the trained local minimum $W^*$:
$$ \mathcal{L}(W + \Delta W) = \mathcal{L}(W^*) + g^T \Delta W + \frac{1}{2} \Delta W^T H \Delta W + \mathcal{O}(\|\Delta W\|^3) $$
where:
- $g = \nabla_W \mathcal{L} \in \mathbb{R}^N$ is the gradient vector.
- $H = \nabla_W^2 \mathcal{L} \in \mathbb{R}^{N \times N}$ is the Hessian curvature matrix: $H_{ij} = \frac{\partial^2 \mathcal{L}}{\partial w_i \partial w_j}$.

##### 1. First-Order Gradient-Weight Saliency
When pruning during training (or before full convergence, where $g \neq 0$), the first-order linear term dominates. The change in loss from pruning parameter $w_i$ is:
$$ \Delta \mathcal{L}_i^{(1)} \approx g^T (-w_i e_i) = -g_i w_i = -\frac{\partial \mathcal{L}}{\partial w_i} w_i $$
Taking the absolute magnitude yields the First-Order Taylor Saliency:
$$ S_i^{(1)} = \left| \frac{\partial \mathcal{L}}{\partial w_i} w_i \right| $$
**Interpretation:** A parameter has high saliency if both its magnitude $w_i$ is large and the loss function is highly sensitive to its variation ($\partial \mathcal{L} / \partial w_i$).

##### 2. Second-Order Optimal Brain Damage (OBD)
At a fully converged local minimum, the gradient vanishes: $g = \nabla_W \mathcal{L} = 0$.
The linear term disappears, and the second-order quadratic term governs loss sensitivity:
$$ \Delta \mathcal{L} \approx \frac{1}{2} \Delta W^T H \Delta W $$
LeCun, Denker, and Solla (1990) introduced the **Optimal Brain Damage** approximation, assuming the Hessian is diagonally dominant ($H_{ij} \approx 0$ for $i \neq j$):
$$ \Delta \mathcal{L}_i^{(2)} \approx \frac{1}{2} (-w_i e_i)^T \text{diag}(H) (-w_i e_i) = \frac{1}{2} H_{ii} w_i^2 $$
The diagonal Hessian element $H_{ii} = \frac{\partial^2 \mathcal{L}}{\partial w_i^2}$ measures the local curvature of the loss surface along coordinate axis $i$.
In modern deep networks where computing the full Hessian is intractable ($\mathcal{O}(N^2)$ memory), $H$ is approximated using the Empirical Fisher Information Matrix:
$$ H \approx F = \frac{1}{B} \sum_{k=1}^B \nabla_W \mathcal{L}_k \left( \nabla_W \mathcal{L}_k \right)^T \implies H_{ii} \approx \frac{1}{B} \sum_{k=1}^B \left( \frac{\partial \mathcal{L}_k}{\partial w_i} \right)^2 $$
This yields the Fisher-weighted second-order saliency:
$$ S_i^{\text{Fisher}} = \frac{1}{2} \left[ \frac{1}{B} \sum_{k=1}^B \left( \frac{\partial \mathcal{L}_k}{\partial w_i} \right)^2 \right] w_i^2 $$

---

## 4. Knowledge Distillation Gradient & Temperature Scaling ($T^2$)

### 4.1 Analytical Proof of the $T^2$ Gradient Normalization Factor

#### Real-World Problem Context
Knowledge Distillation (KD) compresses a massive teacher model (e.g., 70B parameters) into a compact student model (e.g., 8B parameters) for low-latency edge deployment. Hinton et al. (2015) discovered that when computing the cross-entropy loss between the softened outputs of the teacher and student, the distillation loss must be multiplied by a scaling factor of $T^2$, where $T$ is the softmax temperature. 

Engineers frequently treat this $T^2$ multiplier as a mysterious heuristic. However, without this exact factor, gradients flowing into the student network scale as $\mathcal{O}(1/T^2)$, causing gradients to vanish and completely stalling student convergence.

#### Mathematical Mechanism
Let $z_S, z_T \in \mathbb{R}^C$ denote the pre-softmax logits produced by the student and teacher networks over $C$ classes.
The temperature-softened probability distributions are:
$$ p_i = \frac{\exp(z_{S, i} / T)}{\sum_{j=1}^C \exp(z_{S, j} / T)}, \quad q_i = \frac{\exp(z_{T, i} / T)}{\sum_{j=1}^C \exp(z_{T, j} / T)} $$
The distillation loss is the Kullback-Leibler divergence between teacher distribution $q$ and student distribution $p$:
$$ \mathcal{L}_{\text{KD}} = T^2 D_{\text{KL}}(q \parallel p) = T^2 \sum_{i=1}^C q_i \ln\left( \frac{q_i}{p_i} \right) = -T^2 \sum_{i=1}^C q_i \ln p_i + T^2 \sum_{i=1}^C q_i \ln q_i $$
Differentiating with respect to the student logit $z_{S, k}$:
$$ \frac{\partial \mathcal{L}_{\text{KD}}}{\partial z_{S, k}} = -T^2 \sum_{i=1}^C q_i \frac{\partial \ln p_i}{\partial z_{S, k}} = -T^2 \sum_{i=1}^C \frac{q_i}{p_i} \frac{\partial p_i}{\partial z_{S, k}} $$
Recall the standard softmax derivative:
$$ \frac{\partial p_i}{\partial z_{S, k}} = \frac{1}{T} p_i (\delta_{ik} - p_k) $$
Substituting this into the gradient equation:
$$ \frac{\partial \mathcal{L}_{\text{KD}}}{\partial z_{S, k}} = -T^2 \sum_{i=1}^C \frac{q_i}{p_i} \left[ \frac{1}{T} p_i (\delta_{ik} - p_k) \right] = -T \sum_{i=1}^C q_i (\delta_{ik} - p_k) = -T \left( q_k - p_k \sum_{i=1}^C q_i \right) $$
Because $\sum_{i=1}^C q_i = 1$:
$$ \frac{\partial \mathcal{L}_{\text{KD}}}{\partial z_{S, k}} = T (p_k - q_k) $$

##### Taylor Approximation as $T \to \infty$
Now consider what happens when temperature $T$ is high relative to the logit magnitudes (the high-entropy regime where dark knowledge is extracted).
Expand the exponential using its first-order Taylor series: $e^u \approx 1 + u$:
$$ p_k = \frac{\exp(z_{S, k} / T)}{\sum_j \exp(z_{S, j} / T)} \approx \frac{1 + \frac{z_{S, k}}{T}}{C + \frac{\sum_j z_{S, j}}{T}} $$
Assuming logits are zero-mean centered ($\sum_j z_{S, j} = 0$):
$$ p_k \approx \frac{1}{C} \left( 1 + \frac{z_{S, k}}{T} \right), \quad q_k \approx \frac{1}{C} \left( 1 + \frac{z_{T, k}}{T} \right) $$
Substitute these approximations into the gradient expression:
$$ \frac{\partial \mathcal{L}_{\text{KD}}}{\partial z_{S, k}} = T (p_k - q_k) \approx T \left[ \frac{1}{C} \left( 1 + \frac{z_{S, k}}{T} \right) - \frac{1}{C} \left( 1 + \frac{z_{T, k}}{T} \right) \right] = T \cdot \frac{1}{C T} (z_{S, k} - z_{T, k}) = \frac{1}{C} (z_{S, k} - z_{T, k}) $$
**Rigorous Conclusion:**
Notice that if we had *omitted* the $T^2$ prefactor from $\mathcal{L}_{\text{KD}}$, the gradient would have been:
$$ \frac{\partial}{\partial z_{S, k}} D_{\text{KL}}(q \parallel p) \approx \frac{1}{C T^2} (z_{S, k} - z_{T, k}) $$
As temperature $T$ increases (e.g., $T = 5$ or $T = 10$), the gradient magnitude would collapse by a factor of $\frac{1}{T^2}$ ($1/25$ to $1/100$), suffocating the student model's learning updates. The $T^2$ multiplier cancels the denominator, keeping gradient magnitudes commensurate with standard hard-label cross-entropy loss.

---

## 5. System Integration & Algorithmic Implementation

#### System Integration
In an enterprise model optimization pipeline (e.g., TensorRT-LLM, ONNX Runtime, bitsandbytes):
1. **Calibration Engine**: Collects forward activations over representative datasets to determine affine scale $S$ and zero-point $Z$.
2. **NF4 Weight Compressor**: Quantizes stationary weights into 4-bit quantile indices, storing FP8 scale constants via Double Quantization.
3. **Saliency Pruning Filter**: Evaluates Taylor first-order $|g_i w_i|$ metrics to prune unneeded attention heads.
4. **Distillation Trainer**: Aligns compact student logits using $T^2$-scaled soft-target loss.

### Complete Python Implementation: Affine INT8, NF4 Lookup & Taylor Saliency

```python
"""
Production-grade implementations of:
1. Affine (Asymmetric) INT8 Quantization and Dequantization.
2. NormalFloat4 (NF4) Quantile lookup and dequantization.
3. First-order Taylor pruning saliency metric.
"""

from __future__ import annotations
from typing import Tuple
import numpy as np


class AffineQuantizer:
    @staticmethod
    def quantize(x: np.ndarray) -> Tuple[np.ndarray, float, int]:
        """
        Maps continuous FP32 tensor to 8-bit signed integer [-128, 127]:
        S = (x_max - x_min) / 255
        Z = round(-x_min / S) - 128
        q = clip(round(x / S) + Z, -128, 127)
        """
        x_min = float(np.min(x))
        x_max = float(np.max(x))
        
        # Prevent division by zero for constant tensors
        if x_max == x_min:
            return np.zeros_like(x, dtype=np.int8), 1.0, 0

        scale = (x_max - x_min) / 255.0
        zero_point = int(np.round(-x_min / scale) - 128)
        zero_point = int(np.clip(zero_point, -128, 127))

        q_x = np.round(x / scale) + zero_point
        q_x = np.clip(q_x, -128, 127).astype(np.int8)
        return q_x, scale, zero_point

    @staticmethod
    def dequantize(q: np.ndarray, scale: float, zero_point: int) -> np.ndarray:
        """Restores continuous values: x_hat = S * (q - Z)."""
        return scale * (q.astype(np.float32) - zero_point)


class NF4Quantizer:
    # Exact 16-level NormalFloat4 codebook from QLoRA (Dettmers et al.)
    NF4_CODEBOOK = np.array([
        -1.00000000, -0.69619280, -0.52507305, -0.39491749,
        -0.28444138, -0.18477343, -0.09105003,  0.00000000,
         0.07958030,  0.16093020,  0.24611230,  0.33791524,
         0.44070982,  0.56261700,  0.72295684,  1.00000000
    ], dtype=np.float32)

    @classmethod
    def quantize(cls, weights: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Normalizes weights to [-1, 1] and snaps each value to nearest NF4 codebook index.
        """
        abs_max = float(np.max(np.abs(weights)))
        if abs_max == 0:
            return np.zeros_like(weights, dtype=np.uint8), 1.0

        normalized = weights / abs_max
        # Find nearest codebook index: argmin |normalized - codebook|
        diffs = np.abs(normalized[..., np.newaxis] - cls.NF4_CODEBOOK)
        indices = np.argmin(diffs, axis=-1).astype(np.uint8)
        return indices, abs_max

    @classmethod
    def dequantize(cls, indices: np.ndarray, abs_max: float) -> np.ndarray:
        """Looks up codebook centroids and restores dynamic scale."""
        return cls.NF4_CODEBOOK[indices] * abs_max


def compute_taylor_pruning_saliency(
    weights: np.ndarray,
    gradients: np.ndarray,
) -> np.ndarray:
    """
    Computes first-order Taylor expansion pruning saliency:
    S_i = |g_i * w_i|
    """
    return np.abs(gradients * weights)


# Self-contained verification harness
if __name__ == "__main__":
    np.random.seed(42)
    
    # 1. Verify Affine INT8 Quantization
    raw_tensor = np.random.uniform(-5.0, 15.0, (100, 100)).astype(np.float32)
    q_int8, s, z = AffineQuantizer.quantize(raw_tensor)
    restored = AffineQuantizer.dequantize(q_int8, s, z)
    
    max_error = np.max(np.abs(raw_tensor - restored))
    print(f"Affine INT8 Scale: {s:.6f}, Zero-Point: {z}")
    print(f"Max Quantization Absolute Error: {max_error:.6f} (Expected <= Scale/2 = {s/2:.6f})")
    assert max_error <= (s / 2.0 + 1e-4), "INT8 rounding error cannot exceed half the step size."
    
    # 2. Verify NormalFloat4 (NF4) Quantization
    gaussian_weights = np.random.normal(0, 0.02, (64, 64)).astype(np.float32)
    nf4_indices, abs_max = NF4Quantizer.quantize(gaussian_weights)
    restored_nf4 = NF4Quantizer.dequantize(nf4_indices, abs_max)
    
    nf4_rmse = float(np.sqrt(np.mean((gaussian_weights - restored_nf4)**2)))
    print(f"NF4 Quantization RMSE: {nf4_rmse:.6f}")
    assert nf4_rmse < 0.005, "NF4 should maintain low RMSE on Gaussian distributed tensors."
    assert np.all(nf4_indices >= 0) and np.all(nf4_indices < 16), "4-bit indices must lie in [0, 15]."
    
    # 3. Verify Taylor Saliency
    w = np.array([0.5, 0.01, -2.0, 0.001])
    g = np.array([0.001, 10.0, 0.5, 0.0])
    saliency = compute_taylor_pruning_saliency(w, g)
    print("Taylor First-Order Saliency:", saliency)
    # Notice that w[1] has small magnitude (0.01) but huge gradient (10.0), giving high saliency 0.10
    assert saliency[1] > saliency[0], "High gradient parameter must have higher saliency despite small weight."
    print("Optimization & Quantization verification passed successfully.")
```
