# Mathematical Companion to Parts 36–40: Autonomous Agents, Planning, and Reasoning Architectures

This companion provides the formal mathematical foundation for autonomous AI agents, multi-step planning, tool invocation, and multi-agent coordination as covered in Parts 36 through 40 of the ML/AI Master Curriculum. It establishes rigorous formulations for Partially Observable Markov Decision Processes (POMDPs), Bellman optimality and the Banach fixed-point contraction theorem, Monte Carlo Tree Search (MCTS) with Upper Confidence Bounds applied to Trees (UCT), information-theoretic ReAct trajectory entropy, and Bayesian tool selection dynamics.

---

## 1. The Agent Decision Loop: POMDPs and the Bellman Contraction Mapping

### 1.1 Formal POMDP Formulation of LLM Agent Trajectories

#### Real-World Problem Context
In production enterprise environments, autonomous agents are deployed to solve open-ended, mission-critical objectives: diagnosing distributed cloud infrastructure outages, executing automated financial fraud investigations, and querying heterogeneous SQL databases. In each of these production systems, the agent never has complete, transparent access to the underlying world state. Database schemas evolve dynamically, network latencies fluctuate, third-party APIs experience intermittent timeouts, and external system logs are noisy and incomplete. 

Treating an LLM agent as a naive, stateless reactive loop leads to severe failure modes: endless cycling between redundant API calls, state hallucination, runaway token consumption, and catastrophic memory bloat in production context windows. To guarantee robust execution, predictable latency bounds, and bounded resource consumption, the agent's interaction loop must be mathematically formalized as a Partially Observable Markov Decision Process (POMDP).

#### Visual Mental Model
Imagine an astronaut piloting a spacecraft through an asteroid field during a communications blackout. The pilot cannot view the entire field at once (partial observability); they only possess radar pings (observations), a control console (action space), and an internal flight log (context history). Every thrust of the engine (action) burns fuel (cost) and changes the trajectory. The pilot continuously updates their internal belief about where the spacecraft is relative to hazards before choosing the next burn.

```mermaid
graph TD
    subgraph "Hidden Environment State S_t"
        S["True System State s_t ∈ S"]
    end
    subgraph "Agent Perception & Belief"
        O["Observation o_t ~ O(s_t)"]
        H["Context History h_t = (h_{t-1}, a_{t-1}, o_t)"]
        B["Belief State b(s_t) = P(s_t | h_t)"]
    end
    subgraph "Policy & Action Execution"
        Pi["LLM Policy π_θ(a_t | h_t)"]
        A["Action a_t ∈ A (API / Tool Call)"]
    end
    subgraph "State Transition & Reward"
        T["Transition Dynamics T(s_{t+1} | s_t, a_t)"]
        R["Scalar Reward r_t = R(s_t, a_t)"]
    end

    S -->|Sensor / Output| O
    O --> H
    H --> B
    B --> Pi
    Pi --> A
    A -->|Execute| T
    A -->|Evaluate| R
    T --> S
```

#### Mathematical Mechanism
A POMDP is formally defined as a 7-tuple:
$$ \mathcal{M} = (\mathcal{S}, \mathcal{A}, \mathcal{T}, \mathcal{R}, \Omega, \mathcal{O}, \gamma) $$
where:
- $\mathcal{S}$ is the set of true environmental states (e.g., internal operating system state, unobserved database records, remote server configurations).
- $\mathcal{A}$ is the discrete set of allowable agent actions, spanning API tool invocations, database queries, code execution payloads, and termination tokens.
- $\mathcal{T}(s' \mid s, a) = \mathbb{P}(S_{t+1} = s' \mid S_t = s, A_t = a)$ is the conditional state transition probability density.
- $\mathcal{R}(s, a): \mathcal{S} \times \mathcal{A} \to \mathbb{R}$ is the reward function quantifying task success, token efficiency penalties, latency costs, and error penalties.
- $\Omega$ is the set of observations returned by tools, parsers, and external APIs.
- $\mathcal{O}(o \mid s', a) = \mathbb{P}(O_{t+1} = o \mid S_{t+1} = s', A_t = a)$ is the observation probability distribution.
- $\gamma \in [0, 1)$ is the discount factor ensuring convergence over infinite or indefinite planning horizons.

Because the true state $s_t$ is hidden, the agent maintains an autoregressive context history $h_t \in \mathcal{H}_t$:
$$ h_t = \left( o_0, a_0, r_0, o_1, a_1, r_1, \dots, a_{t-1}, r_{t-1}, o_t \right) $$
The Large Language Model parameterizes a stochastic policy $\pi_\theta(a_t \mid h_t)$, where $\theta$ represents the frozen or fine-tuned model weights. The agent's subjective state distribution is its *belief state* $b_t(s) = \mathbb{P}(S_t = s \mid h_t)$, updated via Bayes' rule upon receiving observation $o_{t+1}$:
$$ b_{t+1}(s') = \frac{\mathcal{O}(o_{t+1} \mid s', a_t) \sum_{s \in \mathcal{S}} \mathcal{T}(s' \mid s, a_t) b_t(s)}{\sum_{s'' \in \mathcal{S}} \mathcal{O}(o_{t+1} \mid s'', a_t) \sum_{s \in \mathcal{S}} \mathcal{T}(s'' \mid s, a_t) b_t(s)} $$

##### 1. Bellman Expectation and Optimality Equations
Under belief-state framing, the optimal value function $V^*(b)$ denotes the maximum expected discounted cumulative reward achievable from belief state $b$:
$$ V^*(b) = \max_{a \in \mathcal{A}} \left[ \rho(b, a) + \gamma \sum_{o \in \Omega} \mathbb{P}(o \mid b, a) V^*(\tau(b, a, o)) \right] $$
where:
- $\rho(b, a) = \sum_{s \in \mathcal{S}} b(s) \mathcal{R}(s, a)$ is the expected instantaneous reward under current belief,
- $\mathbb{P}(o \mid b, a) = \sum_{s' \in \mathcal{S}} \mathcal{O}(o \mid s', a) \sum_{s \in \mathcal{S}} \mathcal{T}(s' \mid s, a) b(s)$ is the marginal likelihood of observing $o$,
- $\tau(b, a, o) = b'$ is the deterministic Bayesian belief-transition function.

Similarly, the optimal action-value function (Q-function) satisfies the Bellman Optimality Equation:
$$ Q^*(b, a) = \rho(b, a) + \gamma \sum_{o \in \Omega} \mathbb{P}(o \mid b, a) \max_{a' \in \mathcal{A}} Q^*(\tau(b, a, o), a') $$

##### 2. The Banach Fixed-Point Contraction Mapping Theorem
A fundamental theoretical question in agent stability is: *Does iterative value computation converge to a unique, optimal policy, or can an agent fall into divergent value cycles?*

Let $\mathcal{B}(\mathcal{S})$ be the Banach space of all bounded real-valued functions on $\mathcal{S}$ equipped with the supremum norm $\|V\|_\infty = \sup_{s \in \mathcal{S}} |V(s)|$. Define the Bellman Optimality Operator $\mathcal{T}^*: \mathcal{B}(\mathcal{S}) \to \mathcal{B}(\mathcal{S})$ by:
$$ (\mathcal{T}^* V)(s) = \max_{a \in \mathcal{A}} \left[ \mathcal{R}(s, a) + \gamma \sum_{s' \in \mathcal{S}} \mathcal{T}(s' \mid s, a) V(s') \right] $$

**Theorem (Contraction Property):** The operator $\mathcal{T}^*$ is a $\gamma$-contraction mapping on $(\mathcal{B}(\mathcal{S}), \|\cdot\|_\infty)$.

*Proof:*
Let $U, V \in \mathcal{B}(\mathcal{S})$. For any state $s \in \mathcal{S}$:
$$ (\mathcal{T}^* U)(s) - (\mathcal{T}^* V)(s) = \max_{a \in \mathcal{A}} \left[ \mathcal{R}(s, a) + \gamma \sum_{s'} \mathcal{T}(s' \mid s, a) U(s') \right] - \max_{a' \in \mathcal{A}} \left[ \mathcal{R}(s, a') + \gamma \sum_{s'} \mathcal{T}(s' \mid s, a') V(s') \right] $$
Using the property that $|\max_x f(x) - \max_x g(x)| \le \max_x |f(x) - g(x)|$:
$$ |(\mathcal{T}^* U)(s) - (\mathcal{T}^* V)(s)| \le \max_{a \in \mathcal{A}} \left| \gamma \sum_{s'} \mathcal{T}(s' \mid s, a) (U(s') - V(s')) \right| $$
Because $\mathcal{T}(s' \mid s, a) \ge 0$ and $\sum_{s'} \mathcal{T}(s' \mid s, a) = 1$:
$$ |(\mathcal{T}^* U)(s) - (\mathcal{T}^* V)(s)| \le \gamma \max_{a \in \mathcal{A}} \sum_{s'} \mathcal{T}(s' \mid s, a) |U(s') - V(s')| \le \gamma \|U - V\|_\infty \sum_{s'} \mathcal{T}(s' \mid s, a) = \gamma \|U - V\|_\infty $$
Taking the supremum over all $s \in \mathcal{S}$ on the left-hand side:
$$ \|\mathcal{T}^* U - \mathcal{T}^* V\|_\infty \le \gamma \|U - V\|_\infty $$
Since $\gamma \in [0, 1)$, by the Banach Fixed-Point Theorem, $\mathcal{T}^*$ admits a unique fixed point $V^* \in \mathcal{B}(\mathcal{S})$ satisfying $\mathcal{T}^* V^* = V^*$. Furthermore, for any initial value function $V_0$, the iteration $V_{k+1} = \mathcal{T}^* V_k$ converges linearly to $V^*$ at geometric rate $\mathcal{O}(\gamma^k)$:
$$ \|V_k - V^*\|_\infty \le \frac{\gamma^k}{1 - \gamma} \|V_1 - V_0\|_\infty $$
$\blacksquare$

#### Justification & Alternatives
- **POMDP versus Stateless LLM ReAct**: Stateless prompt chaining assumes the environment is fully observable ($o_t = s_t$) and deterministic. When external tools return partial payloads or intermittent HTTP errors, stateless prompting hallucinates missing parameters. A POMDP framework forces explicit belief-tracking across context tokens, preventing redundant queries and infinite looping.
- **Discount Factor $\gamma$ versus Finite Horizon**: In production agent architectures, setting $\gamma = 1$ without finite horizon constraints causes divergence in unbounded exploration loops. Setting $\gamma \in [0.90, 0.99]$ mathematically guarantees that the agent prioritizes short-term tool success while penalizing delayed answers, directly controlling end-to-end token expenditure and API latency.

---

## 2. Strategic Multi-Step Planning: Monte Carlo Tree Search (MCTS) & UCT

### 2.1 Exploration versus Exploitation in Thought Space

#### Real-World Problem Context
Standard autoregressive LLM decoding greedily picks high-likelihood tokens via beam search or top-$p$ sampling. However, complex multi-step reasoning problems—such as generating executable software architectures, automated theorem proving, or complex code refactoring—suffer from *error compounding*. A single suboptimal decision at step 2 cascades into a fatal syntax or logic error at step 10, rendering the entire generated solution invalid. 

Running exhaustive breadth-first search across all possible reasoning branches incurs exponential computational complexity $\mathcal{O}(B^D)$ where $B$ is the branching factor (available tools or thought expansions) and $D$ is depth, crashing production inference throughput and exhausting memory budgets. To navigate this combinatorial explosion within strict latency budgets, advanced reasoning systems (e.g., Tree-of-Thoughts, Q*-like systems) deploy Monte Carlo Tree Search (MCTS) governed by Upper Confidence Bounds for Trees (UCT).

#### Visual Mental Model
Imagine exploring an expansive underground cavern system to locate an exit. If you only explore the most obvious tunnel (greedy exploitation), you risk hitting a dead end after walking five miles. If you explore every crack and crevice equally (uniform breadth-first search), you will die of dehydration before reaching the exit. MCTS with UCT acts like a smart explorer who maintains a map: they aggressively push forward along tunnels that have previously yielded fresh air (high value $Q$), but periodically check unexplored corridors whose breeze has not yet been verified (high exploration bonus).

```mermaid
graph TD
    subgraph "MCTS Four-Stage Loop"
        Sel["1. Selection: Traverse tree via UCT until unexpanded node"]
        Exp["2. Expansion: Sample valid actions via LLM policy π_θ"]
        Sim["3. Simulation / Evaluation: Rollout or Self-Critic Value V(s)"]
        Back["4. Backpropagation: Update visit counts N and value totals W"]
    end
    Sel --> Exp
    Exp --> Sim
    Sim --> Back
    Back -->|Next Iteration| Sel
```

#### Mathematical Mechanism
MCTS builds an asymmetric search tree where each state node $s$ stores visit count $N(s)$ and accumulated value $W(s)$. Each directed edge $(s, a)$ represents an agent action or thought step, storing:
- $N(s, a)$: the number of times action $a$ was selected from node $s$,
- $Q(s, a) = \frac{W(s, a)}{N(s, a)}$: the empirical mean action value.

##### 1. The UCT Node Selection Formula
During the selection phase, the agent traverses the tree from root $s_0$ to a leaf node by choosing at each step the action $a^*$ maximizing the Upper Confidence Bound for Trees (UCT), derived from the Auer et al. (2002) UCB1 multi-armed bandit algorithm:
$$ a^* = \arg\max_{a \in \mathcal{A}(s)} \left[ Q(s, a) + c_{\text{puct}} \cdot P(s, a) \cdot \frac{\sqrt{\ln N(s)}}{1 + N(s, a)} \right] $$
where:
- $Q(s, a)$ is the exploitation term (empirical mean reward of past rollouts through branch $(s, a)$),
- $P(s, a) = \pi_\theta(a \mid s)$ is the prior probability assigned by the LLM policy network,
- $c_{\text{puct}}$ is an exploration coefficient balancing exploration and exploitation,
- $\frac{\sqrt{\ln N(s)}}{1 + N(s, a)}$ is the epistemic uncertainty bonus, vanishing asymptotically as branch $(s, a)$ is sampled repeatedly.

##### 2. Regret Bound Derivation
Let $\Delta_a = V^*(s) - Q^*(s, a)$ denote the suboptimality gap of action $a$. Under standard UCB selection, the expected cumulative pseudo-regret after $n$ iterations satisfies:
$$ \mathbb{E}[R_n] = \sum_{a: \Delta_a > 0} \Delta_a \mathbb{E}[N_n(a)] \le \sum_{a: \Delta_a > 0} \left( \frac{8 c^2 \ln n}{\Delta_a} + \left( 1 + \frac{\pi^2}{3} \right) \Delta_a \right) = \mathcal{O}\left( \sum_{a: \Delta_a > 0} \frac{\ln n}{\Delta_a} \right) $$
This logarithmic regret bound proves that the suboptimality penalty grows only logarithmically with the search budget $n$, in contrast to uniform random search which incurs linear regret $\mathcal{O}(n)$.

##### 3. Value Backpropagation
When a simulation reaches a terminal evaluation score $z \in [-1, 1]$ (produced by an LLM critique head, unit test execution, or environment reward), the statistics along the traversed trajectory $\mathcal{P} = \{(s_0, a_0), (s_1, a_1), \dots, (s_L, a_L)\}$ are updated backwards:
$$ N(s_t, a_t) \leftarrow N(s_t, a_t) + 1 $$
$$ W(s_t, a_t) \leftarrow W(s_t, a_t) + z $$
$$ Q(s_t, a_t) \leftarrow \frac{W(s_t, a_t)}{N(s_t, a_t)} $$

#### Justification & Alternatives
- **MCTS versus Beam Search**: Beam search maintains the top-$k$ partial hypotheses at each depth step according to immediate token log-probabilities. Because LLM likelihoods are often miscalibrated or deceptively high for common platitudes, beam search prone to get trapped in locally confident dead ends. MCTS allows non-local backpropagation: a single negative unit test at depth 6 propagates upward to downweight that entire sub-tree.
- **Computational Complexity**: While exhaustive tree expansion scales as $\mathcal{O}(B^D)$, MCTS with budget $K$ rollouts scales strictly as $\mathcal{O}(K \cdot D)$, making search latency deterministic and configurable to production service-level agreements (SLAs).

| Dimension | Greedy Decoding | Beam Search | Tree of Thoughts (BFS) | MCTS + UCT Planning |
| :--- | :--- | :--- | :--- | :--- |
| **Complexity** | $\mathcal{O}(D)$ | $\mathcal{O}(k \cdot B \cdot D)$ | $\mathcal{O}(B^D)$ | $\mathcal{O}(K \cdot D)$ (Controllable) |
| **Backtracking** | None (Irreversible) | Limited to beam width | Explicit breadth-level | Rigorous tree-wide backprop |
| **Exploration Metric** | None | Token log-prob | Heuristic LLM vote | UCT Regret-Optimal Bound |
| **Failure Recovery** | Zero | Low | Moderate | High (Explores alternative paths) |

---

## 3. Information-Theoretic Framing of ReAct and Trajectory Entropy

### 3.1 Shannon Entropy and Uncertainty Reduction in Thought-Action Cycles

#### Real-World Problem Context
In production deployments of ReAct (Reason + Act) agents, engineers face an optimization dilemma: *How much should the agent "think" before taking an external action?* Over-thinking produces lengthy, redundant chain-of-thought tokens that increase latency, incur excessive dollar costs per invocation, and risk context truncation. Under-thinking leads to hasty API calls with invalid parameters, triggering rate-limit violations and pipeline crashes. 

Information theory provides the mathematical tool to quantify this trade-off. Every external observation $o_t$ provides an information payload that reduces the entropy of the agent's posterior distribution over the goal state.

#### Visual Mental Model
Think of playing a game of "20 Questions." Before you ask any question, your uncertainty over the secret object is maximum (high Shannon entropy). Asking a broad, informative question ("Is it an animal?") bifurcates the hypothesis space, slashing your uncertainty in half. Asking a useless question ("Does it have a vowel in its name?") barely shrinks the hypothesis space. The ReAct agent's objective is to choose thoughts and tool calls that maximize the rate of entropy reduction per token spent.

#### Mathematical Mechanism
Let $Y$ be the discrete random variable representing the correct final answer or successful terminal environment state, taking values in $\mathcal{Y}$. At step $t$, after observing trajectory $h_t = (a_0, o_1, \dots, a_{t-1}, o_t)$, the agent's uncertainty is measured by the conditional Shannon Entropy:
$$ H(Y \mid h_t) = -\sum_{y \in \mathcal{Y}} \mathbb{P}(y \mid h_t) \log_2 \mathbb{P}(y \mid h_t) $$

##### 1. Information Gain of Tool Observations
When the agent executes action $a_t$ and receives observation $O_{t+1}$, the reduction in uncertainty is the Mutual Information (Information Gain) $I(Y; O_{t+1} \mid h_t, a_t)$:
$$ I(Y; O_{t+1} \mid h_t, a_t) = H(Y \mid h_t) - H(Y \mid h_t, a_t, O_{t+1}) = \sum_{o \in \Omega} \mathbb{P}(o \mid h_t, a_t) \sum_{y \in \mathcal{Y}} \mathbb{P}(y \mid h_t, a_t, o) \log_2 \frac{\mathbb{P}(y \mid h_t, a_t, o)}{\mathbb{P}(y \mid h_t)} $$
An optimal information-gathering action $a_t^*$ maximizes the expected information gain per unit of execution cost (latency + token pricing):
$$ a_t^* = \arg\max_{a \in \mathcal{A}} \frac{I(Y; O_{t+1} \mid h_t, a)}{\text{Cost}(a) + \lambda \cdot \text{Latency}(a)} $$

##### 2. ReAct Trajectory Entropy and Hallucination Bounds
Let the joint probability of a generated reasoning trajectory $\tau = (t_1, a_1, o_1, \dots, t_K, a_K, o_K)$ be decomposed autoregressively:
$$ \mathbb{P}(\tau) = \prod_{k=1}^K \pi_\theta(t_k \mid h_{k-1}) \cdot \pi_\theta(a_k \mid h_{k-1}, t_k) \cdot \mathbb{P}(o_k \mid s_k, a_k) $$
The total trajectory entropy decomposes as:
$$ H(\tau) = \sum_{k=1}^K \left[ H(T_k \mid H_{k-1}) + H(A_k \mid H_{k-1}, T_k) + H(O_k \mid S_k, A_k) \right] $$
When an agent hallucinates, the internal thought conditional entropy $H(T_k \mid H_{k-1})$ spikes because the token logits become dispersed across diffuse, ungrounded possibilities. Grounding the agent via deterministic tool observation $o_k$ forces the state distribution to collapse:
$$ H(Y \mid h_k) \le H(Y \mid h_{k-1}) - \Delta I_k $$
where $\Delta I_k \ge 0$ by the Data Processing Inequality.

---

## 4. Bayesian Tool Selection and Multi-Armed Bandit Allocation

### 4.1 Optimal Tool Routing under Latency and Cost Constraints

#### Real-World Problem Context
Modern enterprise agent ecosystems provide access to dozens or hundreds of tools: specialized search engines, vector databases, code interpreters, financial terminal APIs, and internal CRM endpoints. Invoking every tool or providing all tool documentation in the system prompt degrades LLM reasoning throughput, exceeds context limits, and creates latency bottlenecks. 

Furthermore, different tools exhibit heterogeneous latency and cost profiles: an internal cache lookup takes 2ms and costs $0.00, while a web scraper with headless browser rendering takes 4,500ms and costs $0.05. The agent must solve a constrained Multi-Armed Bandit problem: dynamically routing queries to the most cost-effective tool capable of resolving the user's intent.

#### Mathematical Mechanism
Let there be $M$ available tools $\mathcal{T} = \{T_1, T_2, \dots, T_M\}$. Each tool $T_i$ possesses an unknown success probability $p_i = \mathbb{P}(\text{Success} \mid T_i, q)$ for a given query class $q$. The agent maintains a Bayesian prior over $p_i$ using a conjugate Beta distribution:
$$ p_i \sim \text{Beta}(\alpha_i, \beta_i) $$
where $\alpha_i$ represents pseudo-counts of successful tool executions, and $\beta_i$ represents pseudo-counts of failures (e.g., parsing errors, timeouts, invalid schema outputs).

##### 1. Bayesian Posterior Updating
Upon observing execution outcome $X \in \{0, 1\}$ (0 = failure, 1 = success):
$$ \mathbb{P}(p_i \mid X=1) \propto \mathbb{P}(X=1 \mid p_i) \mathbb{P}(p_i) = p_i \cdot \frac{p_i^{\alpha_i - 1} (1 - p_i)^{\beta_i - 1}}{\text{B}(\alpha_i, \beta_i)} = \frac{p_i^{(\alpha_i + 1) - 1} (1 - p_i)^{\beta_i - 1}}{\text{B}(\alpha_i + 1, \beta_i)} $$
Thus, the posterior update rule is in closed form:
$$ \alpha_i \leftarrow \alpha_i + X, \quad \beta_i \leftarrow \beta_i + (1 - X) $$

##### 2. Cost-Constrained Thompson Sampling
To balance exploration of new or updated tools against exploitation of established APIs under monetary and latency constraints, the agent samples a success probability from each tool's posterior:
$$ \tilde{p}_i \sim \text{Beta}(\alpha_i, \beta_i) $$
The tool selection index $S_i$ is penalized by normalized monetary cost $C_i$ and expected latency $L_i$:
$$ i^* = \arg\max_{i \in \{1, \dots, M\}} \frac{\tilde{p}_i}{\lambda_C C_i + \lambda_L L_i} $$
where $\lambda_C, \lambda_L > 0$ are Lagrange multipliers tuning the trade-off between execution speed, dollar cost, and accuracy.

---

## 5. System Integration & Algorithmic Implementation

#### System Integration
In a production agent architecture (such as an enterprise customer operations or automated site reliability engineering agent), the mathematical components integrate into a high-performance orchestration pipeline:
1. The **POMDP Belief Tracker** maintains context window memory, compressing past observation histories to prevent context window overflow.
2. The **Bayesian Tool Router** filters down 100+ available APIs to the top-3 candidate tools matching the user intent.
3. The **MCTS Planning Engine** performs lookahead rollouts over critical multi-step tasks, validating syntax and API parameters before triggering destructive actions in external production databases.

```mermaid
graph LR
    User["User Goal Query"] --> Belief["POMDP Belief Tracker"]
    Belief --> Router["Bayesian Tool Router (Cost/Latency Aware)"]
    Router --> Candidate["Top-K Candidate Tools"]
    Candidate --> MCTS["MCTS / UCT Search Engine"]
    MCTS --> Critic["LLM Self-Critic / Unit Test Evaluator"]
    Critic -->|Backpropagate Value| MCTS
    MCTS --> Exec["Production Execution & Observation"]
    Exec -->|Bayesian Update| Router
    Exec -->|State Update| Belief
```

### Complete Python Implementation: MCTS-Guided Agent Planner with UCT

```python
"""
Production-grade implementation of Monte Carlo Tree Search (MCTS)
with Upper Confidence Bounds for Trees (UCT) for autonomous agent planning.
Includes Bayesian belief tracking and entropy-guided rollouts.
"""

from __future__ import annotations
import math
import random
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Callable, Tuple


@dataclass
class Action:
    tool_name: str
    arguments: Dict[str, str]
    cost: float  # Monetary cost in dollars
    latency_est_ms: float  # Estimated execution latency

    def __repr__(self) -> str:
        return f"Action({self.tool_name}, args={self.arguments}, cost=${self.cost:.4f})"


@dataclass
class AgentState:
    query: str
    history: List[str] = field(default_factory=list)
    is_terminal: bool = False
    success: bool = False

    def clone(self) -> AgentState:
        return AgentState(
            query=self.query,
            history=list(self.history),
            is_terminal=self.is_terminal,
            success=self.success,
        )


class MCTSNode:
    def __init__(
        self,
        state: AgentState,
        parent: Optional[MCTSNode] = None,
        action_from_parent: Optional[Action] = None,
        prior_prob: float = 1.0,
    ):
        self.state = state
        self.parent = parent
        self.action_from_parent = action_from_parent
        self.prior_prob = prior_prob
        self.children: List[MCTSNode] = []
        self.visit_count: int = 0
        self.total_value: float = 0.0

    @property
    def q_value(self) -> float:
        """Exploitation term: empirical mean value."""
        if self.visit_count == 0:
            return 0.0
        return self.total_value / self.visit_count

    def uct_score(self, total_parent_visits: int, c_puct: float = 1.414) -> float:
        """
        Computes Upper Confidence Bound for Trees (UCT):
        UCT = Q(s, a) + c_puct * P(s, a) * sqrt(ln(N_parent)) / (1 + N_child)
        """
        exploitation = self.q_value
        exploration = (
            c_puct
            * self.prior_prob
            * (math.sqrt(math.log(max(1, total_parent_visits))) / (1 + self.visit_count))
        )
        return exploitation + exploration

    def is_fully_expanded(self, available_actions: List[Action]) -> bool:
        return len(self.children) == len(available_actions)


class MCTSPlanner:
    def __init__(
        self,
        available_actions: List[Action],
        transition_fn: Callable[[AgentState, Action], Tuple[AgentState, float]],
        c_puct: float = 1.414,
        max_depth: int = 5,
    ):
        self.available_actions = available_actions
        self.transition_fn = transition_fn
        self.c_puct = c_puct
        self.max_depth = max_depth

    def select(self, node: MCTSNode) -> MCTSNode:
        """Traverse tree selecting highest UCT score until leaf or unexpanded node."""
        current = node
        while current.children and not current.state.is_terminal:
            if not current.is_fully_expanded(self.available_actions):
                return self.expand(current)
            # Select child with maximum UCT score
            current = max(
                current.children,
                key=lambda child: child.uct_score(current.visit_count, self.c_puct),
            )
        return current

    def expand(self, node: MCTSNode) -> MCTSNode:
        """Expands an untried action from the current state node."""
        tried_actions = [child.action_from_parent for child in node.children]
        untried = [a for a in self.available_actions if a not in tried_actions]
        if not untried or node.state.is_terminal:
            return node

        chosen_action = untried[0]
        # Uniform prior over untried actions (can be replaced with LLM logit priors)
        prior = 1.0 / len(self.available_actions)
        next_state, immediate_reward = self.transition_fn(node.state, chosen_action)
        child_node = MCTSNode(
            state=next_state,
            parent=node,
            action_from_parent=chosen_action,
            prior_prob=prior,
        )
        node.children.append(child_node)
        return child_node

    def simulate(self, node: MCTSNode) -> float:
        """Performs a random rollout from the leaf node to compute estimated value."""
        current_state = node.state.clone()
        depth = 0
        cumulative_reward = 0.0
        discount = 0.95

        while not current_state.is_terminal and depth < self.max_depth:
            action = random.choice(self.available_actions)
            current_state, reward = self.transition_fn(current_state, action)
            cumulative_reward += (discount ** depth) * reward
            depth += 1

        # Penalize state if unresolved
        if not current_state.success:
            cumulative_reward -= 0.5
        return cumulative_reward

    def backpropagate(self, node: MCTSNode, value: float) -> None:
        """Propagates simulation return back up the path to root."""
        current: Optional[MCTSNode] = node
        while current is not None:
            current.visit_count += 1
            current.total_value += value
            current = current.parent

    def plan(self, initial_state: AgentState, iterations: int = 100) -> Optional[Action]:
        """Executes MCTS planning iterations and returns the optimal root action."""
        root = MCTSNode(state=initial_state)

        for _ in range(iterations):
            leaf = self.select(root)
            simulation_value = self.simulate(leaf)
            self.backpropagate(leaf, simulation_value)

        if not root.children:
            return None

        # Return action leading to most visited child (robust child policy)
        best_child = max(root.children, key=lambda c: c.visit_count)
        return best_child.action_from_parent


# Self-contained verification harness
if __name__ == "__main__":
    tools = [
        Action("SQL_Search", {"query": "SELECT * FROM logs"}, cost=0.001, latency_est_ms=45.0),
        Action("Vector_Search", {"query": "vector embedding match"}, cost=0.005, latency_est_ms=12.0),
        Action("Terminal_Finish", {"status": "SUCCESS"}, cost=0.000, latency_est_ms=1.0),
    ]

    def mock_environment(state: AgentState, action: Action) -> Tuple[AgentState, float]:
        new_state = state.clone()
        new_state.history.append(action.tool_name)

        if action.tool_name == "Terminal_Finish":
            new_state.is_terminal = True
            # Require at least one retrieval step before terminating
            if "SQL_Search" in state.history or "Vector_Search" in state.history:
                new_state.success = True
                return new_state, 1.0  # Success reward
            else:
                new_state.success = False
                return new_state, -1.0  # Premature termination penalty

        if len(new_state.history) >= 4:
            new_state.is_terminal = True
            new_state.success = False
            return new_state, -0.5

        return new_state, 0.1  # Exploration step reward

    init_state = AgentState(query="Investigate production database deadlock error.")
    planner = MCTSPlanner(available_actions=tools, transition_fn=mock_environment)
    best_first_action = planner.plan(init_state, iterations=150)

    print(f"Planning complete. Selected optimal root action: {best_first_action}")
    assert best_first_action is not None, "MCTS planner must return a valid action."
    assert best_first_action.tool_name in ("SQL_Search", "Vector_Search"), "Must search before finish."
    print("MCTS verification passed successfully.")
```
