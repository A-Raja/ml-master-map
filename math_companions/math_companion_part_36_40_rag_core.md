# Mathematical Companion to Parts 36–40: Retrieval-Augmented Generation (RAG) & Vector Search

This companion provides a rigorous mathematical and algorithmic treatment of the retrieval mechanisms powering modern Retrieval-Augmented Generation (RAG) systems as covered in Parts 36 through 40 of the ML/AI Master Curriculum. It covers Maximum Inner Product Search (MIPS) and its reduction to Euclidean Nearest Neighbor search via Neyshabur-Srebro spherical transformations, Asymmetric Locality-Sensitive Hashing (ALSH), Hierarchical Navigable Small World (HNSW) logarithmic skip-list graph routing, Reciprocal Rank Fusion (RRF) rank-invariance math, and Cross-Encoder temperature-scaled logit calibration.

---

## 1. Vector Search Geometry: MIPS to Euclidean Reduction

### 1.1 The Non-Metric Geometry of Inner Products

#### Real-World Problem Context
In enterprise RAG applications serving millions of customer queries over knowledge bases spanning billions of document chunks, retrieval latency is the critical bottleneck in the end-to-end inference pipeline. Bi-encoder embedding models (such as text-embedding-3-large, ColBERT, or BGE-M3) map both text queries $q$ and document passages $x$ into a high-dimensional continuous embedding space $\mathbb{R}^d$ (e.g., $d = 1536$ or $d = 3072$). 

The goal of the retrieval stage is Maximum Inner Product Search (MIPS):
$$ x^* = \arg\max_{x \in \mathcal{X}} \langle q, x \rangle = \arg\max_{x \in \mathcal{X}} \sum_{i=1}^d q_i x_i $$
While metric distance functions (such as Euclidean distance $\|q - x\|_2$) satisfy the triangle inequality $\|x - z\| \le \|x - y\| + \|y - z\|$, the inner product $\langle q, x \rangle$ is *not* a metric distance. It violates the triangle inequality and possesses unbounded positive and negative values. Standard spatial indexing algorithms—such as $k$-d trees, Vantage-Point trees, and ball trees—rely strictly on the metric triangle inequality for sub-linear branch-and-bound pruning. Running naive linear scans across $N = 10^7$ un-normalized vectors incurs $\mathcal{O}(N \cdot d)$ floating-point operations per query, introducing intolerable query latency (>500ms) and crushing server throughput.

#### Geometric Intuition
Think of documents as stars scattered in a 3D celestial sphere, with their brightness corresponding to vector norm $\|x\|$. Euclidean distance measures the physical ruler distance between two stars. Cosine similarity measures the angle between telescopes pointed at the stars, completely ignoring their brightness. Inner product $\langle q, x \rangle = \|q\| \|x\| \cos \theta$ rewards stars that both align with your telescope angle and are intensely bright. An unaligned supergiant star can outscore a perfectly aligned dwarf star. To make spatial trees work, we must embed the stars onto a higher-dimensional spherical shell where every star has identical brightness.

```mermaid
graph TD
    subgraph "Inner Product vs Euclidean Distance"
        IP["Inner Product: ⟨q, x⟩ = ||q|| ||x|| cos θ (Non-Metric, Length-Biased)"]
        Cos["Cosine Similarity: cos θ = ⟨q, x⟩ / (||q|| ||x||) (Spherical Angle Only)"]
        L2["Euclidean L2: ||q - x||^2 = ||q||^2 + ||x||^2 - 2⟨q, x⟩ (True Metric)"]
    end
    subgraph "Neyshabur-Srebro Transformation"
        Orig["Original Space R^d: Varying Norms ||x|| ≤ M"]
        Aug["Augmented Space R^{d+1}: Extra Coordinate x_{d+1} = √(M^2 - ||x||^2)"]
        Sphere["Constant Norm: ||x̃||_2 = M for all x ∈ X"]
    end
    IP --> L2
    Orig --> Aug --> Sphere
```

#### Mathematical Mechanism
Expanding the squared Euclidean distance between query $q$ and document $x$:
$$ \|q - x\|_2^2 = \|q\|_2^2 + \|x\|_2^2 - 2 \langle q, x \rangle \implies \langle q, x \rangle = \frac{1}{2} \left( \|q\|_2^2 + \|x\|_2^2 - \|q - x\|_2^2 \right) $$
Because $\|x\|_2^2$ varies across documents, minimizing $\|q - x\|_2^2$ is *not* equivalent to maximizing $\langle q, x \rangle$.

##### The Neyshabur-Srebro Spherical Embedding Reduction
To reduce MIPS to Euclidean Nearest Neighbor Search (NNS), Neyshabur and Srebro (2015) introduced an asymmetric coordinate augmentation that maps any arbitrary bounded vector collection in $\mathbb{R}^d$ onto a sphere of fixed radius $M$ in $\mathbb{R}^{d+1}$.

Let $M = \max_{x \in \mathcal{X}} \|x\|_2$ be the maximum L2 norm across the dataset. Define the transformation $\phi: \mathbb{R}^d \to \mathbb{R}^{d+1}$ for document vectors:
$$ \tilde{x} = \phi(x) = \left[ x_1, x_2, \dots, x_d, \sqrt{M^2 - \|x\|_2^2} \right]^T \in \mathbb{R}^{d+1} $$
Notice that the L2 norm of the augmented vector $\tilde{x}$ is identically constant for every single vector in the database:
$$ \|\tilde{x}\|_2^2 = \|x\|_2^2 + \left( \sqrt{M^2 - \|x\|_2^2} \right)^2 = \|x\|_2^2 + M^2 - \|x\|_2^2 = M^2 $$
Now define the asymmetric transformation $\psi: \mathbb{R}^d \to \mathbb{R}^{d+1}$ for query vectors:
$$ \tilde{q} = \psi(q) = \left[ q_1, q_2, \dots, q_d, 0 \right]^T \in \mathbb{R}^{d+1} $$
Now compute the squared Euclidean distance between $\tilde{q}$ and $\tilde{x}$ in $\mathbb{R}^{d+1}$:
$$ \|\tilde{q} - \tilde{x}\|_2^2 = \|\tilde{q}\|_2^2 + \|\tilde{x}\|_2^2 - 2 \langle \tilde{q}, \tilde{x} \rangle = \|q\|_2^2 + M^2 - 2 \left( \langle q, x \rangle + 0 \cdot \sqrt{M^2 - \|x\|_2^2} \right) = \|q\|_2^2 + M^2 - 2 \langle q, x \rangle $$
Solving for the inner product $\langle q, x \rangle$:
$$ \langle q, x \rangle = \frac{\|q\|_2^2 + M^2 - \|\tilde{q} - \tilde{x}\|_2^2}{2} $$
Because $\|q\|_2^2$ and $M^2$ are constant with respect to the document choice $x$:
$$ \arg\max_{x \in \mathcal{X}} \langle q, x \rangle = \arg\min_{x \in \mathcal{X}} \|\tilde{q} - \tilde{x}\|_2^2 $$
**Result:** By padding document vectors with one additional scalar coordinate $\sqrt{M^2 - \|x\|_2^2}$ and query vectors with $0$, Maximum Inner Product Search is mapped *exactly and without approximation error* to standard Euclidean Nearest Neighbor Search.

#### Justification & Alternatives
- **L2 Normalization (Cosine Similarity) versus MIPS**: Unit-normalizing all vectors ($\|x\|_2 = 1$) makes inner product and Euclidean distance monotonic: $\|q - x\|_2^2 = 2 - 2 \langle q, x \rangle$. However, modern multi-task embedding models encode passage length, semantic confidence, and document importance into the vector norm $\|x\|$. Forcing unit-norm projection discards document frequency and confidence signals.
- **Asymmetric Coordinate Augmentation versus Inverted File Index (IVF)**: The Neyshabur-Srebro augmentation allows utilizing any off-the-shelf metric tree or graph index (e.g., Annoy, FLANN, BallTree) directly on unnormalized embeddings without structural redesign.

---

## 2. Hierarchical Navigable Small World (HNSW) Graphs

### 2.1 Multi-Layer Skip-List Routing in High-Dimensional Manifolds

#### Real-World Problem Context
In production vector databases (Milvus, Pinecone, Qdrant, FAISS, pgvector), graph-based approximate nearest neighbor (ANN) indexes dominate all other indexing methods. Traditional tree-based approaches suffer from the "curse of dimensionality": as vector dimension $d > 50$, the volume of space concentrates in the shell of high-dimensional spheres, causing branch-and-bound pruning to degenerate into exhaustive search ($\mathcal{O}(N)$).

Inverted File (IVF) indexes cluster space into Voronoi cells, but suffer severe recall degradation unless the search visits a large number of probe clusters (`nprobe`), spiking memory bus traffic and query latency. Hierarchical Navigable Small World (HNSW) graphs solve this by constructing a multi-layer geometric graph with navigable small-world properties, achieving sub-linear $\mathcal{O}(\log N)$ logarithmic search complexity with high recall (>98%).

#### Geometric Intuition
Think of an airline transportation network. If you want to travel from a small town in Oregon to a remote village in the Bavarian Alps, you do not drive along local dirt roads the entire way. You take a local road to Portland airport, take an express transcontinental flight (top layer) to Frankfurt, take a regional hopper (middle layer) to Munich, and finally take local roads (bottom layer 0) to your destination village. HNSW organizes vectors into a hierarchy of highway networks: the top layers have sparse nodes with long-range edges for high-speed routing across vector space, while layer 0 contains all vectors connected with dense local neighborhoods.

```mermaid
graph TD
    subgraph "Layer 2: Express Highway (P = 1/M^2)"
        L2_Entry["Entry Node"] --> L2_A["Vector A"]
    end
    subgraph "Layer 1: Regional Corridors (P = 1/M)"
        L2_A --> L1_B["Vector B"]
        L1_B --> L1_C["Vector C"]
    end
    subgraph "Layer 0: Local Neighborhoods (All N Vectors)"
        L1_C --> L0_D["Vector D"]
        L0_D --> L0_NN["Nearest Neighbor Found!"]
    end
```

#### Mathematical Mechanism
HNSW generalizes the 1D Skip-List data structure to high-dimensional proximity graphs. Let $\mathcal{V}$ be the set of $N$ vector nodes. The graph consists of $L+1$ layers indexed $l \in \{0, 1, \dots, L\}$.

##### 1. Probabilistic Layer Assignment
When inserting a new vector $v$, its maximum layer $l_v$ is drawn from an exponential decay distribution parameterized by normalization factor $m_L$:
$$ l_v = \lfloor -\ln(\text{uniform}(0, 1)) \cdot m_L \rfloor $$
where:
$$ m_L = \frac{1}{\ln(M)} $$
with $M$ denoting the maximum number of bidirectional connection edges per node in layers $l > 0$ (layer 0 has maximum edges $M_0 = 2M$).
The probability that a node reaches at least layer $l$ is:
$$ \mathbb{P}(\text{layer} \ge l) = \exp\left( -\frac{l}{m_L} \right) = \exp(-l \ln M) = M^{-l} $$
This guarantees that the number of nodes decays exponentially across layers: layer $l$ contains approximately $N / M^l$ nodes.

##### 2. Greedy Search Routing Complexity
At layer $l$, search proceeds greedily. Let $v_c$ be the current entry node and $q$ be the query vector. The algorithm inspects all neighbors $\mathcal{N}_l(v_c)$ of $v_c$ in layer $l$:
$$ v_{\text{next}} = \arg\min_{u \in \mathcal{N}_l(v_c) \cup \{v_c\}} \|q - u\| $$
If $\|q - v_{\text{next}}\| < \|q - v_c\|$, update $v_c \leftarrow v_{\text{next}}$ and repeat. If no neighbor is closer to $q$ than $v_c$, the algorithm has reached a local minimum at layer $l$. The node $v_c$ then serves as the entry node for layer $l - 1$.

**Theorem (Logarithmic Search Complexity):** In an HNSW graph satisfying the Kleinberg small-world condition with edge clustering coefficient bounded by constant $\kappa$, the expected number of distance evaluations for finding the nearest neighbor is:
$$ \mathbb{E}[\text{Steps}] \le \sum_{l=0}^L \mathbb{E}[\text{Steps}_l] = \sum_{l=0}^{\lfloor \log_M N \rfloor} \mathcal{O}(M) = \mathcal{O}(M \log_M N) = \mathcal{O}(\log N) $$

##### 3. Heuristic Edge Pruning (Shrinking the Diameter)
When connecting node $v$ to candidate neighbors $\mathcal{C}$ at layer $l$, naive selection picks the $M$ closest neighbors. However, this creates clustered cliques with redundant edges. HNSW enforces a diverse geometric heuristic: candidate $u \in \mathcal{C}$ is connected to $v$ only if $u$ is closer to $v$ than to any already-selected neighbor $e \in \mathcal{E}$:
$$ \mathcal{E} \leftarrow \mathcal{E} \cup \{u\} \quad \iff \quad \forall e \in \mathcal{E}, \quad \|u - v\| < \|u - e\| $$
This heuristic actively prevents parallel redundant edges, maximizing the angular coverage of edges and ensuring the graph diameter scales as $\mathcal{O}(\log N)$.

---

## 3. Hybrid Search Fusion: Reciprocal Rank Fusion (RRF)

### 3.1 Overcoming Score Incomparability Across Retrieval Engines

#### Real-World Problem Context
Production RAG systems rarely rely exclusively on dense vector embeddings. Dense retrieval excels at semantic capture ("causes of cardiac arrest" retrieves "myocardial infarction etiology") but fails catastrophically on exact lexical identifiers, product SKU codes, transaction IDs, and rare jargon ("Error 0x80070005"). 

Consequently, production architectures implement **Hybrid Search**, executing both:
1. **Sparse Lexical Search**: BM25 or SPLADE, producing unbounded positive scores $S_{\text{BM25}} \in [0, \infty)$.
2. **Dense Semantic Search**: Cosine or Inner Product, producing bounded scores $S_{\text{dense}} \in [-1, 1]$.

Merging these results via raw score addition is mathematically invalid: BM25 scores follow a heavy-tailed distribution dependent on document length and term frequency, whereas dense cosine scores follow a concentrated Gaussian-like distribution. Linear combination $S_{\text{hybrid}} = \alpha S_{\text{dense}} + (1-\alpha) S_{\text{BM25}}$ requires constant re-tuning of $\alpha$ per query type and breaks under distribution drift. Reciprocal Rank Fusion (RRF) resolves this by discarding raw scores in favor of rank orderings.

#### Mathematical Mechanism
Let $R_1, R_2, \dots, R_M$ denote ranked lists returned by $M$ disparate retrieval models over a document corpus $\mathcal{D}$. For any document $d \in \mathcal{D}$, let $r_m(d) \in \{1, 2, \dots, |\mathcal{D}|\}$ denote the 1-indexed rank of document $d$ in system $m$. If document $d$ is not retrieved by system $m$, set $r_m(d) = \infty$.

##### 1. The RRF Formula
The Reciprocal Rank Fusion score of document $d$ is defined as:
$$ \text{RRF}(d) = \sum_{m=1}^M \frac{1}{k + r_m(d)} $$
where $k \in \mathbb{Z}^+$ is a smoothing hyperparameter (standard default $k = 60$).

```mermaid
graph TD
    subgraph "Heterogeneous Retrieval"
        Q["User Query"] --> BM25["Sparse BM25: Ranks r_1(d)"]
        Q --> Dense["Dense HNSW: Ranks r_2(d)"]
    end
    subgraph "Rank Normalization"
        BM25 --> Score1["Score: 1 / (60 + r_1(d))"]
        Dense --> Score2["Score: 1 / (60 + r_2(d))"]
    end
    subgraph "Reciprocal Rank Fusion"
        Score1 --> Sum["Sum: RRF(d) = ∑ 1 / (k + r_m)"]
        Score2 --> Sum
        Sum --> FinalRank["Fused Ranking"]
    end
```

##### 2. Mathematical Properties & Damping Analysis
Why does RRF utilize reciprocal ranks $1 / (k + r)$ rather than linear Borda count $\sum (N - r_m(d))$?
Consider the sensitivity derivative of the score contribution with respect to rank $r$:
$$ \frac{\partial}{\partial r} \left( \frac{1}{k + r} \right) = -\frac{1}{(k + r)^2} $$
1. **High Rank Dominance**: For top-ranked documents ($r = 1$ vs $r = 2$), the gradient magnitude is $-\frac{1}{(k+1)^2}$, meaning moving from rank 1 to rank 2 creates a substantial score penalty.
2. **Tail Rank Insensitivity**: For low-ranked documents ($r = 100$ vs $r = 101$), the gradient magnitude collapses to $-\frac{1}{(k+100)^2} \approx \frac{1}{25600}$, rendering differences in the long tail virtually negligible.
3. **Consensus Reward**: If a document appears at rank 1 in BM25 and rank 1 in Dense, its score is $\frac{1}{61} + \frac{1}{61} \approx 0.0328$. If a document appears at rank 1 in BM25 but is absent from Dense, its score is $\frac{1}{61} \approx 0.0164$. Thus, multi-system consensus doubles the score, heavily penalizing single-engine outliers.

#### Justification & Alternatives
- **RRF versus Borda Count**: The Borda count scores documents linearly: $\text{Borda}(d) = \sum_m (K - r_m(d))$. Borda count suffers from the "tyranny of the tail": a document ranked 50th across 5 engines can easily beat a document ranked 1st in one engine and 55th in another. RRF's harmonic decay guarantees that top-3 placement in any engine strongly out-prioritizes mediocre placement across multiple engines.
- **RRF versus Z-Score Normalization**: Z-score normalization computes $z = (s - \mu) / \sigma$ for each engine. While statistically appealing, BM25 score distributions are non-Gaussian and heavily right-skewed; extreme outliers heavily distort $\mu$ and $\sigma$, leading to unstable fusion. RRF is non-parametric and invariant to arbitrary monotonic score transformations.

---

## 4. Cross-Encoder Calibration & Temperature Scaling

### 4.1 Logit Probability Calibration for Reranking

#### Real-World Problem Context
While first-stage retrieval (HNSW + BM25) filters millions of documents down to top-$K$ candidates ($K \approx 50$), it lacks fine-grained token-level cross-attention. The second stage deploys a **Cross-Encoder Reranker** (such as BGE-Reranker-Large or Cohere Rerank), feeding the concatenated string `[CLS] Query [SEP] Document [SEP]` through full bidirectional transformer self-attention layers.

The raw scalar output of a cross-encoder is an unbounded logit $z \in \mathbb{R}$. In production agentic pipelines, downstream components need to make autonomous threshold decisions: *Is this retrieved passage sufficiently relevant to answer the prompt, or should the agent fall back to a live web search?* Naive sigmoid conversion $\sigma(z) = \frac{1}{1 + e^{-z}}$ produces severely overconfident probabilities (e.g., predicting 0.99 for inaccurate passages), degrading agent decision boundaries.

#### Mathematical Mechanism
Let $(q, d_i)$ be a query-document pair with ground-truth binary relevance $y_i \in \{0, 1\}$. The cross-encoder outputs raw logit $z_i \in \mathbb{R}$.

##### 1. Temperature Scaling & Platt Calibration
Temperature scaling introduces a single learned scalar parameter $T > 0$ that modifies logit scale before the logistic sigmoid activation:
$$ \hat{p}_i(T) = \sigma\left( \frac{z_i}{T} \right) = \frac{1}{1 + \exp\left( -z_i / T \right)} $$
The optimal temperature $T^*$ is obtained by minimizing negative log-likelihood (binary cross-entropy) on a held-out calibration validation set $\mathcal{D}_{\text{calib}}$ while keeping the model weights frozen:
$$ T^* = \arg\min_{T > 0} -\sum_{i=1}^{N_{\text{calib}}} \left[ y_i \ln \hat{p}_i(T) + (1 - y_i) \ln(1 - \hat{p}_i(T)) \right] $$

##### 2. Expected Calibration Error (ECE)
To verify calibration quality, the confidence range $[0, 1]$ is partitioned into $M$ equal-width bins $B_1, B_2, \dots, B_M$. The Expected Calibration Error (ECE) is computed as the weighted average discrepancy between bin confidence and bin empirical accuracy:
$$ \text{ECE} = \sum_{m=1}^M \frac{|B_m|}{N} \left| \text{acc}(B_m) - \text{conf}(B_m) \right| $$
where:
$$ \text{conf}(B_m) = \frac{1}{|B_m|} \sum_{i \in B_m} \hat{p}_i, \quad \text{acc}(B_m) = \frac{1}{|B_m|} \sum_{i \in B_m} y_i $$
Temperature scaling reliably reduces ECE from over 25% down to under 3%, allowing production RAG pipelines to set reliable rejection thresholds (e.g., "Reject and fallback to web search if $\max_i \hat{p}_i < 0.75$").

---

## 5. System Integration & Algorithmic Implementation

#### System Integration
The complete multi-stage RAG retrieval pipeline integrates MIPS-augmented vector indices, sparse lexical inverted indexes, Reciprocal Rank Fusion, and temperature-calibrated reranking:

```mermaid
graph TD
    UserQuery["User Natural Language Query"] --> Fork["Parallel Query Dispatch"]
    Fork --> BM25["Sparse BM25 Inverted Index"]
    Fork --> HNSW["Dense HNSW MIPS Index"]
    BM25 --> TopK_Sparse["Top-100 Lexical Candidates"]
    HNSW --> TopK_Dense["Top-100 Dense Candidates"]
    TopK_Sparse --> RRF["Reciprocal Rank Fusion (k=60)"]
    TopK_Dense --> RRF
    RRF --> TopK_Fused["Top-30 Candidate Passages"]
    TopK_Fused --> Reranker["Cross-Encoder Transformer"]
    Reranker --> TempScale["Temperature Scaling Calibrator (T*)"]
    TempScale --> Gate{"Relevance Confidence > τ ?"}
    Gate -->|Yes| Prompt["Inject into LLM Context"]
    Gate -->|No| Fallback["Trigger Agent Search Fallback"]
```

### Complete Python Implementation: Production Hybrid Search & RRF Pipeline

```python
"""
Production-grade implementation of Hybrid Vector Retrieval combining:
1. Neyshabur-Srebro MIPS to Euclidean coordinate augmentation.
2. Reciprocal Rank Fusion (RRF) with configurable smoothing factor k.
3. Temperature-calibrated Cross-Encoder probability scoring.
"""

from __future__ import annotations
import math
from typing import List, Dict, Tuple, Any
import numpy as np


def augment_vectors_neyshabur_srebro(
    vectors: np.ndarray,
) -> Tuple[np.ndarray, float]:
    """
    Transforms arbitrary bounded vectors in R^d to constant-norm vectors in R^{d+1}.
    Ensures that Maximum Inner Product Search (MIPS) is mathematically equivalent
    to Euclidean Nearest Neighbor Search (L2).
    """
    norms = np.linalg.norm(vectors, axis=1)
    max_norm = float(np.max(norms))
    
    # Compute extra dimension: sqrt(M^2 - ||x||^2)
    diff = np.maximum(0.0, max_norm**2 - norms**2)
    extra_dim = np.sqrt(diff).reshape(-1, 1)
    
    augmented_vectors = np.hstack([vectors, extra_dim])
    return augmented_vectors, max_norm


def augment_query_vector(query: np.ndarray) -> np.ndarray:
    """Appends 0 to query vector to match augmented dimension."""
    return np.append(query, 0.0)


def reciprocal_rank_fusion(
    ranked_lists: List[List[str]],
    k: int = 60,
) -> List[Tuple[str, float]]:
    """
    Executes Reciprocal Rank Fusion across M heterogeneous retrieval rankings.
    RRF(d) = sum_{m=1}^M 1 / (k + rank_m(d))
    """
    rrf_scores: Dict[str, float] = {}
    
    for ranked_list in ranked_lists:
        for rank_idx, doc_id in enumerate(ranked_list, start=1):
            score = 1.0 / (k + rank_idx)
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + score
            
    # Sort descending by fused score
    sorted_docs = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    return sorted_docs


def calibrate_cross_encoder_logits(
    raw_logits: np.ndarray,
    temperature: float = 1.5,
) -> np.ndarray:
    """
    Applies temperature scaling to cross-encoder logits for calibrated probability estimation.
    p_calibrated = sigmoid(z / T)
    """
    scaled_logits = raw_logits / temperature
    probabilities = 1.0 / (1.0 + np.exp(-scaled_logits))
    return probabilities


# Self-contained verification harness
if __name__ == "__main__":
    np.random.seed(42)
    d = 128
    num_docs = 1000
    
    # Generate random document embeddings with heterogeneous norms
    docs = np.random.randn(num_docs, d)
    query = np.random.randn(d)
    
    # 1. Verify Neyshabur-Srebro MIPS reduction
    aug_docs, M = augment_vectors_neyshabur_srebro(docs)
    aug_query = augment_query_vector(query)
    
    # Exact Inner Product
    true_mips_scores = docs @ query
    best_mips_idx = int(np.argmax(true_mips_scores))
    
    # Euclidean distance in R^{d+1}
    l2_distances = np.linalg.norm(aug_docs - aug_query, axis=1)
    best_l2_idx = int(np.argmin(l2_distances))
    
    assert best_mips_idx == best_l2_idx, "MIPS reduction must identically match Euclidean minimum!"
    print(f"MIPS reduction verified: best doc index = {best_mips_idx}")
    
    # 2. Verify Reciprocal Rank Fusion
    dense_ranking = [f"doc_{i}" for i in np.argsort(-true_mips_scores)[:50]]
    # Simulate BM25 ranking with some shared candidates and some distinct
    bm25_candidates = list(dense_ranking[:10]) + [f"doc_{i}" for i in range(500, 540)]
    np.random.shuffle(bm25_candidates)
    
    fused_results = reciprocal_rank_fusion([dense_ranking, bm25_candidates], k=60)
    print(f"Top-1 Fused Document: {fused_results[0][0]} with RRF score: {fused_results[0][1]:.6f}")
    assert fused_results[0][1] > (1.0 / 61), "Top doc with consensus must exceed single-list upper bound."
    
    # 3. Verify Logit Temperature Calibration
    logits = np.array([4.2, 1.1, -0.8, -3.5])
    calibrated_probs = calibrate_cross_encoder_logits(logits, temperature=1.8)
    print("Calibrated probabilities:", np.round(calibrated_probs, 4))
    assert 0.0 <= np.min(calibrated_probs) and np.max(calibrated_probs) <= 1.0
    print("Hybrid RAG verification passed successfully.")
```
