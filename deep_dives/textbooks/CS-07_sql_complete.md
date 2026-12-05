# CS-07: SQL Complete: Relational Algebra, Engine Execution & Advanced Analytical Engineering

> **Topic Index:** CS-07  
> **Formal Title:** Relational Engine Architecture, ANSI SQL Pipelines, Window Mechanics & Staff Query Optimization  
> **Domain Phase:** Phase 1: CS & Mathematical Computing Foundations  
> **Target Audience:** Senior Data Engineers, Analytics Engineers, Database Architects, Staff Software Engineers  
> **Companion Notebook:** `../notebooks/CS-07_sql_complete.ipynb`  
> **Prerequisites:** Python Core (`CS-01`), Pandas Data Manipulation (`CS-04`)

---

## 1. Executive Summary & High-Level Architecture

### 1.1 The Mental Model: The Relational Execution Factory
To write high-performance SQL at a staff-engineer level, one must transcend viewing SQL as simple string querying and recognize it as **a formal declarative language compiled by a Cost-Based Optimizer (CBO) into a directed physical execution plan**.

Consider the factory pipeline analogy:
1. **The Blueprint (Declarative AST):** You declare *what* data shape you require, not the procedural algorithms to fetch it.
2. **The Planner & Optimizer (The Factory Foreman):** The database parses the query string, transforms it into canonical Relational Algebra, applies cost heuristics based on disk page statistics, and chooses concrete physical access paths (e.g. Sequential Scan vs. B-Tree Index Scan) and join algorithms (Hash Join vs. Nested Loop vs. Sort-Merge).
3. **The Execution Engine (The Assembly Line):** Executes an iterator pull model (Volcano iterator / pipeline processing), streaming row batches through filter, join, window, and aggregation operators.

### 1.2 System Architecture & Logical Pipeline Diagram

```mermaid
flowchart TD
    subgraph DeclarativeSQL [Lexical SQL Query Input]
        Q["SELECT DISTINCT ... FROM R JOIN S ON ... WHERE ... GROUP BY ... HAVING ... WINDOW ... ORDER BY ... LIMIT ..."]
    end

    subgraph LogicalOrder [Physical Relational Engine Execution Pipeline]
        P1["Step 1: FROM & JOIN (Cartesian Product / Join Filters)"]
        P2["Step 2: WHERE (Filter Base Rows via 3VL Logic)"]
        P3["Step 3: GROUP BY (Partition Tuples into Hash Buckets)"]
        P4["Step 4: HAVING (Filter Group Aggregates)"]
        P5["Step 5: WINDOW FUNCTIONS (Compute Moving Frames over Partitions)"]
        P6["Step 6: SELECT (Project Column Expressions / Aliases)"]
        P7["Step 7: DISTINCT (Deduplicate Projected Tuples)"]
        P8["Step 8: ORDER BY (Sort Tuples via External / Memory Sort)"]
        P9["Step 9: LIMIT / OFFSET (Slice Result Stream & Emit)"]
    end

    Q --> P1
    P1 --> P2
    P2 --> P3
    P3 --> P4
    P4 --> P5
    P5 --> P6
    P6 --> P7
    P7 --> P8
    P8 --> P9
```

---

## 2. Motivation & First-Principles Intuition

### 2.1 The Crisis of Procedural Iteration vs. Declarative Relational Sets
In early data engineering architectures, querying was performed imperatively: application code looped through records, followed foreign key pointers sequentially, and performed in-memory hashing.

This procedural approach collapses under enterprise scale:
1. **The $N+1$ Query Latency Disaster:** Traversing foreign keys via procedural loops generates thousands of independent network roundtrips to the database storage engine.
2. **Missing Global Optimization:** Application-side loops cannot exploit disk block caching, page pre-fetching, parallel columnar vectorization, or B-tree indexing.
3. **Lack of Formal Closure:** Imperative operations lack mathematical guarantees regarding equivalence, preventing automated query rewrite transformations.

The **Relational Model (Codd, 1970)** solves this by treating data as mathematical relations (sets of tuples) operated on by a closed Relational Algebra. Because relational operations are closed (the input is a relation, and the output is a relation), queries can be reordered, simplified, and parallelized with mathematical correctness guarantees.

### 2.2 Paradigm Comparison Matrix

| Architectural Feature | Procedural / Imperative Loop Processing | Declarative Relational Engine (ANSI SQL) |
|---|---|---|
| **Programming Model** | How to execute (step-by-step pointers & loops) | What to retrieve (declarative predicate specification) |
| **Optimization Boundary** | Fixed at compile-time by application code | Dynamic at runtime by Cost-Based Optimizer (CBO) |
| **Data Access Strategy** | Explicit pointer dereferencing ($O(N)$ scans) | Cost-driven: Index Seek ($O(\log N)$), Hash Join ($O(M+N)$) |
| **Logic Foundation** | Boolean Two-Valued Logic (True / False) | Kleene Three-Valued Logic (True / False / Unknown) |
| **Scaling Horizon** | Constrained by application heap memory | Scales from embedded SQLite to multi-petabyte MPP engines |

---

## 3. First-Principles Mathematical Formulation

### 3.1 Relational Algebra Foundations
Formal SQL queries compile directly into Relational Algebra expressions over relations $R, S$.

#### Fundamental Operators:
1. **Selection ($\sigma_{\varphi}$):** Extracts tuples satisfying propositional formula $\varphi$:

$$\sigma_{\varphi}(R) = \{ t \in R \mid \varphi(t) \text{ is true} \}$$

2. **Projection ($\pi_{a_1, \dots, a_k}$):** Slices specified attributes, eliminating omitted columns and duplicate tuples:

$$\pi_{a_1, \dots, a_k}(R) = \{ (t.a_1, \dots, t.a_k) \mid t \in R \}$$

3. **Theta Join ($R \bowtie_{\theta} S$):** Cartesian product conditioned on predicate $\theta$:

$$R \bowtie_{\theta} S = \sigma_{\theta}(R \times S) = \{ t_R \circ t_S \mid t_R \in R, t_S \in S, \theta(t_R, t_S) \text{ is true} \}$$

4. **Aggregate Extension ($\gamma_{\mathbf{G}, F(\mathbf{A})}$):** Partitions relation by group attributes $\mathbf{G}$ and evaluates aggregation function $F$ over attribute $\mathbf{A}$:

$$\gamma_{\mathbf{G}, F(\mathbf{A})}(R) = \{ (\mathbf{g}, F(\{ t.\mathbf{A} \mid t \in R, t.\mathbf{G} = \mathbf{g} \})) \mid \mathbf{g} \in \pi_{\mathbf{G}}(R) \}$$

### 3.2 Kleene Three-Valued Logic (3VL) & NULL Algebra
In relational theory, `NULL` represents missing or inapplicable information. Consequently, equality comparisons against `NULL` evaluate neither to `TRUE` nor `FALSE`, but to `UNKNOWN`.

Let the truth values be mapped to ordered numerical states:

$$\text{FALSE} = 0, \quad \text{UNKNOWN} = \frac{1}{2}, \quad \text{TRUE} = 1$$

Under Kleene's strong three-valued logic, logical conjunction ($\land$), disjunction ($\lor$), and negation ($\neg$) are defined algebraically:

$$\text{val}(A \land B) = \min(\text{val}(A), \text{val}(B))$$

$$\text{val}(A \lor B) = \max(\text{val}(A), \text{val}(B))$$

$$\text{val}(\neg A) = 1 - \text{val}(A)$$

#### 3VL Truth Table:

| Expression $A$ | Expression $B$ | $A \land B$ | $A \lor B$ | $\neg A$ |
|:---:|:---:|:---:|:---:|:---:|
| `TRUE` ($1$) | `TRUE` ($1$) | `TRUE` | `TRUE` | `FALSE` |
| `TRUE` ($1$) | `UNKNOWN` ($0.5$) | `UNKNOWN` | `TRUE` | `FALSE` |
| `TRUE` ($1$) | `FALSE` ($0$) | `FALSE` | `TRUE` | `FALSE` |
| `UNKNOWN` ($0.5$) | `UNKNOWN` ($0.5$) | `UNKNOWN` | `UNKNOWN` | `UNKNOWN` |
| `UNKNOWN` ($0.5$) | `FALSE` ($0$) | `FALSE` | `UNKNOWN` | `UNKNOWN` |
| `FALSE` ($0$) | `FALSE` ($0$) | `FALSE` | `FALSE` | `TRUE` |

**Crucial Filtering Invariant:** A `WHERE` clause retains a tuple $t$ if and only if:

$$\text{val}(\varphi(t)) = 1 \quad (\text{Strictly TRUE})$$

Tuples evaluating to `UNKNOWN` ($0.5$) or `FALSE` ($0$) are silently rejected!

### 3.3 Cost-Based Optimizer (CBO) Disk & CPU Cost Model
Relational engines select the cheapest execution plan by estimating the total physical cost $\mathcal{C}$ in terms of disk I/O pages and CPU cycle units:

$$\mathcal{C}_{\text{total}} = N_{\text{seq\_pages}} \cdot c_{\text{page}} + N_{\text{rand\_pages}} \cdot c_{\text{rand}} + N_{\text{tuples}} \cdot c_{\text{cpu}} + N_{\text{ops}} \cdot c_{\text{op}}$$

Where:
- $c_{\text{page}}$: Sequential I/O page fetch cost (normalized to $1.0$).
- $c_{\text{rand}}$: Random I/O page seek cost (typically $4.0$ on spinning disk, $1.1$ on NVMe SSD).
- $c_{\text{cpu}}$: CPU cost to evaluate a tuple predicate (typically $0.01$).
- $c_{\text{op}}$: CPU cost to evaluate an operator function (typically $0.0025$).

### 3.4 Physical Join Algorithm Complexities
Given outer relation $R$ with $|R|$ tuples ($P_R$ pages) and inner relation $S$ with $|S|$ tuples ($P_S$ pages):

1. **Nested Loop Join:**
   - Time: $O(|R| \cdot |S|)$
   - I/O Cost (Block Nested): $P_R + \frac{P_R}{B-2} \cdot P_S$ disk page transfers, where $B$ is buffer pool memory pages.
2. **Hash Join:**
   - Pre-condition: Equi-join ($R.k = S.k$).
   - Time: $O(|R| + |S|)$
   - I/O Cost: $3(P_R + P_S)$ page transfers under Grace Hash Join partitioning.
   - Space: $O(\min(|R|, |S|))$ in memory to hold the in-memory hash table.
3. **Sort-Merge Join:**
   - Time: $O(|R| \log |R| + |S| \log |S|)$
   - I/O Cost: $2(P_R + P_S)$ after initial run sorting.
   - Space: $O(1)$ auxiliary memory if pre-sorted by clustered indexes.

### 3.5 B-Tree Index Geometry & Search Asymptotics
For a $B^+$-Tree index of order (fanout) $B$ indexing $N$ relational keys:
- Tree height $h$:

$$h = \left\lceil \log_B \left( \frac{N + 1}{2} \right) \right\rceil$$

- Point lookup I/O complexity: Exactly $h$ page reads ($O(\log_B N)$).
- Range scan over $K$ matching keys:

$$\text{I/O}_{\text{range}} = h + \left\lceil \frac{K}{\text{keys\_per\_leaf\_page}} \right\rceil$$

---

## 4. Algorithmic Mechanics & Step-by-Step Computational Workflow

### 4.1 Window Function Frame Computation Mechanics
Window functions (`OVER (PARTITION BY ... ORDER BY ... FRAME)`) compute analytics over a localized subset without collapsing distinct tuples.

```mermaid
flowchart LR
    A[Incoming Tuple Stream] --> B[Partition Sorter: Split into Buckets]
    B --> C[Order Sorter: Sort Tuples within Bucket]
    C --> D{Evaluate Frame Clause}
    D -->|ROWS Frame| E[Physical Row Offset Bounds]
    D -->|RANGE Frame| F[Logical Value Offset Bounds]
    E --> G[Sliding Aggregation Kernel: Incremental Sum / Window Monoid]
    F --> G
    G --> H[Emit Tuple with Appended Analytical Scalar]
```

#### ROWS vs. RANGE Semantic Distinction:
- `ROWS BETWEEN 1 PRECEDING AND CURRENT ROW`: Evaluates exactly the single physically preceding record and the current record ($2$ rows total).
- `RANGE BETWEEN INTERVAL '1' DAY PRECEDING AND CURRENT ROW`: Evaluates all tuples whose timestamp value falls within $[t_{\text{current}} - 1\text{ day}, t_{\text{current}}]$, accommodating arbitrary tie counts and gaps.

### 4.2 The Canonical Gaps & Islands Algorithm Trace
The **Gaps & Islands problem** detects contiguous periods of activity (islands) separated by missing intervals (gaps).

```sql
-- Step 1: Compute Row Number Difference Anchor
WITH NumberedEvents AS (
    SELECT
        user_id,
        event_date,
        ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY event_date) AS seq,
        -- The mathematical breakthrough: (date - seq * 1 day) is invariant across contiguous streaks!
        DATE(event_date, '-' || ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY event_date) || ' day') AS island_group
    FROM UserDailyLogins
)
-- Step 2: Collapse Contiguous Islands
SELECT
    user_id,
    island_group,
    MIN(event_date) AS streak_start,
    MAX(event_date) AS streak_end,
    COUNT(*) AS streak_length_days
FROM NumberedEvents
GROUP BY user_id, island_group
HAVING COUNT(*) >= 3;
```

---

## 5. Real-World Architecture & Production Systems

### 5.1 Query Optimizer Execution Plans & Scan Primitives
When tuning queries in production databases (PostgreSQL, MySQL, CockroachDB, DuckDB), running `EXPLAIN (ANALYZE, BUFFERS)` reveals the optimizer's selected primitives:

1. **Sequential Scan (Seq Scan):** Reads every raw heap page sequentially. Optimal only for small tables ($<1,000$ rows) or queries returning $>25\%$ of the table.
2. **Index Scan:** Traverses B-Tree to find tuple pointers (TIDs) and fetches individual heap pages. Suffers from random disk I/O when matching many records.
3. **Index Only Scan:** Satisfies query entirely from index leaves without touching heap memory (Covering Index / Index-Organized Table). Delivers maximum throughput.
4. **Bitmap Index Scan:** Scans B-Tree to construct a compact in-memory bitmap of matched heap pages, sorts page numbers to make I/O sequential, then reads heap blocks in physical order.

### 5.2 SARGability & Index Invalidation
A predicate is **SARGable** (Search Argument Able) if the engine can leverage a B-Tree index range seek rather than scanning the entire relation.

$$\text{Non-SARGable: } \sigma_{f(A) = c}(R) \implies \text{Full Table Scan}$$

$$\text{SARGable: } \sigma_{A = f^{-1}(c)}(R) \implies \text{Index Range Seek } O(\log_B N)$$

```sql
-- NON-SARGABLE (Destroys B-Tree Seek): Wraps indexed column in a function
SELECT * FROM transactions WHERE EXTRACT(YEAR FROM created_at) = 2026;

-- SARGABLE (Optimized): Isolate raw column on left side of comparison
SELECT * FROM transactions 
WHERE created_at >= '2026-01-01 00:00:00' 
  AND created_at <  '2027-01-01 00:00:00';
```

---

## 6. Comparative Decision Matrix & Trade-Off Analysis

### 6.1 Relational Architecture Decision Matrix

| Engine Class | Representative Technologies | Storage Architecture | Join Strengths | Concurrency Model | Ideal Workload Scale |
|---|---|---|---|---|---|
| **Transactional OLTP** | PostgreSQL, MySQL, Aurora | Row-oriented (Heap pages + WAL) | Fast B-Tree nested loop, single-row lookups | Strict ACID, MVCC, row-level locks | Latency-critical transactional queries ($<5\text{ ms}$) |
| **Analytical OLAP** | Snowflake, ClickHouse, BigQuery | Columnar (Parquet, ORC, Vectorized) | High-throughput distributed hash joins | Append-only micro-partitions, snapshot isolation | Large batch analytical aggregates ($10^8 - 10^{12}$ rows) |
| **In-Memory / Embedded** | DuckDB, SQLite | In-process vectorized C++ execution | Vectorized sort-merge & SIMD hash joins | Single-writer / multi-reader locks | Serverless pipelines, local data science, embedded SDKs |
| **Distributed Hybrid (HTAP)**| CockroachDB, TiDB | Raft-replicated distributed LSM / B-Tree | Distributed 2-phase commit joins | Serialized distributed snapshot isolation | Global multi-region high-availability systems |

### 6.2 When to Use CTEs vs. Temporary Tables vs. Materialized Views
- **Common Table Expressions (CTEs):** Use for modular readability, recursive tree traversals, and queries where the optimizer can inline/push predicates down into the CTE.
- **Temporary Tables (`CREATE TEMP TABLE`):** Use when an intermediate result set is referenced multiple times across a complex multi-stage ELT pipeline and requires an independent index or statistics analyze step.
- **Materialized Views:** Use for pre-computing computationally expensive analytical queries across large underlying tables where read latency must be sub-second and write staleness can be tolerated via periodic refresh.

---

## 7. Failure Modes, Edge Cases & Antipatterns

### 7.1 Diagnostic and Remediation Matrix

| Failure Mode | Root Cause | Observable Symptom | Detection Method | Mitigation Strategy |
|---|---|---|---|---|
| **Cartesian Fan-Out Trap** | Joining one-to-many relationship without proper composite key or pre-aggregation | Aggregate metrics (`SUM`, `COUNT`) multiply by $2\times - 100\times$ | Audit `COUNT(*)` before and after join | Pre-aggregate child relation in a CTE before executing the join |
| **NOT IN vs. NULL Trap** | Subquery in `WHERE x NOT IN (SELECT y ...)` contains a single `NULL` value | Query returns $0$ rows (empty result set) unexpectedly | Check if subquery returns `NULL` | Use `WHERE NOT EXISTS (SELECT 1 ...)` or filter `WHERE y IS NOT NULL` |
| **Silent Implicit Casting** | Comparing `VARCHAR` column to an integer literal | Optimizer disables B-Tree index; query latency spikes $100\times$ | `EXPLAIN` indicates `Seq Scan` with `Filter: (col::text = 123)` | Ensure literal data type matches column schema exactly |
| **Over-Partitioning Window Spill** | Running high-cardinality `PARTITION BY` with large row payloads | Engine exhausts `work_mem`; spills temp files to disk | `EXPLAIN ANALYZE` logs `Sort Method: external merge Disk: 450MB` | Increase `work_mem` or prune unnecessary columns from `SELECT` |
| **Window Frame Unbounded Default** | Writing `OVER (ORDER BY date)` without frame specification | Defaults to `RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW`, buffering duplicates | Query runs orders of magnitude slower than expected | Explicitly specify `ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW` |
| **Phantom Reads / Skew** | Transaction executes at `Read Committed` isolation during concurrent batch inserts | Inconsistent aggregate counts observed between successive reads | Automated concurrency unit tests with synthetic threads | Elevate transaction isolation level to `Repeatable Read` or `Serializable` |

---

## 8. Senior-Level System Design & Staff Interview Questions

### Scenario 1: Multi-Tenant Real-Time Ledger Deduplication & Balance Audit
**Question:** Design a mission-critical SQL pipeline for a digital bank that processes $100,000,000$ ledger transactions. Due to distributed payment gateway retries, the raw stream contains duplicate transactions sharing identical `idempotency_key` attributes. Construct a query that deduplicates events deterministically, reconstructs chronological user balances, and flags anomalous accounts where a running balance ever dropped below zero.

**Solution Architecture:**
```sql
WITH RankedTransactions AS (
    -- Step 1: Deterministic Deduplication via Row Number
    SELECT
        account_id,
        idempotency_key,
        amount,
        transaction_timestamp,
        ROW_NUMBER() OVER (
            PARTITION BY idempotency_key 
            ORDER BY transaction_timestamp ASC, internal_id ASC
        ) AS dedup_rank
    FROM RawLedgerIngestion
),
CleanLedger AS (
    SELECT
        account_id,
        amount,
        transaction_timestamp
    FROM RankedTransactions
    WHERE dedup_rank = 1
),
RunningBalances AS (
    -- Step 2: Compute Incremental Running Balance with Strict ROWS Frame
    SELECT
        account_id,
        transaction_timestamp,
        amount,
        SUM(amount) OVER (
            PARTITION BY account_id
            ORDER BY transaction_timestamp ASC
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ) AS current_balance
    FROM CleanLedger
)
-- Step 3: Flag Accounts Breaching Invariants
SELECT
    account_id,
    MIN(current_balance) AS lowest_balance_recorded,
    COUNT(*) AS total_transactions,
    CASE WHEN MIN(current_balance) < 0.0 THEN 'OVERDRAFT_VIOLATION' ELSE 'COMPLIANT' END AS compliance_status
FROM RunningBalances
GROUP BY account_id
HAVING MIN(current_balance) < 0.0;
```

### Scenario 2: Dynamic Cohort Retention & Churn Rate Matrix
**Question:** Given a raw user events table (`user_id`, `event_timestamp`), construct an analytical SQL query that computes monthly cohort retention up to 6 months without using dialect-specific proprietary PIVOT keywords.

**Solution Architecture:**
```sql
WITH UserActivity AS (
    SELECT
        user_id,
        DATE_TRUNC('month', event_timestamp) AS activity_month
    FROM Events
    GROUP BY user_id, DATE_TRUNC('month', event_timestamp)
),
UserFirstCohort AS (
    SELECT
        user_id,
        MIN(activity_month) AS cohort_month
    FROM UserActivity
    GROUP BY user_id
),
CohortLtvMatrix AS (
    SELECT
        C.cohort_month,
        -- Compute month difference
        CAST((EXTRACT(YEAR FROM A.activity_month) - EXTRACT(YEAR FROM C.cohort_month)) * 12 +
             (EXTRACT(MONTH FROM A.activity_month) - EXTRACT(MONTH FROM C.cohort_month)) AS INT) AS month_number,
        COUNT(DISTINCT A.user_id) AS active_users
    FROM UserFirstCohort C
    JOIN UserActivity A ON C.user_id = A.user_id
    GROUP BY C.cohort_month, month_number
),
CohortBaseSizes AS (
    SELECT cohort_month, active_users AS cohort_size
    FROM CohortLtvMatrix
    WHERE month_number = 0
)
-- Step 4: Universal ANSI Dynamic Pivot via Conditional Aggregation
SELECT
    B.cohort_month,
    B.cohort_size,
    ROUND(100.0 * MAX(CASE WHEN M.month_number = 1 THEN M.active_users ELSE 0 END) / B.cohort_size, 2) AS m1_retention_pct,
    ROUND(100.0 * MAX(CASE WHEN M.month_number = 2 THEN M.active_users ELSE 0 END) / B.cohort_size, 2) AS m2_retention_pct,
    ROUND(100.0 * MAX(CASE WHEN M.month_number = 3 THEN M.active_users ELSE 0 END) / B.cohort_size, 2) AS m3_retention_pct,
    ROUND(100.0 * MAX(CASE WHEN M.month_number = 6 THEN M.active_users ELSE 0 END) / B.cohort_size, 2) AS m6_retention_pct
FROM CohortBaseSizes B
JOIN CohortLtvMatrix M ON B.cohort_month = M.cohort_month
GROUP BY B.cohort_month, B.cohort_size
ORDER BY B.cohort_month ASC;
```

### Candidate Evaluation Rubric

| Competency Area | Junior Candidate Expectation | Senior Candidate Expectation | Staff / Principal Architect Expectation |
|---|---|---|---|
| **Execution Mechanics** | Memorizes syntax; confuses `WHERE` and `HAVING`. | Explains logical execution order and knows when window functions evaluate. | Dissects CBO physical plans, Volcano iterator models, and Cost Formulas ($N_{\text{pages}} + c_{\text{cpu}} N_{\text{tuples}}$). |
| **Logic & Correctness** | Fails to account for `NULL` handling in `NOT IN` or joins. | Uses `NOT EXISTS` and handles 3VL truth propagation correctly. | Formalizes queries in Relational Algebra; designs idempotent deduplication systems. |
| **Performance Tuning** | Adds indexes blindly on every column in the `WHERE` clause. | Explains SARGability, index selectivity, and B-Tree vs Hash index trade-offs. | Diagnoses disk spill in `work_mem`, eliminates fan-out traps, and designs distributed HTAP/OLAP schemas. |

---

## 9. Laboratory Walkthrough & Notebook Companion Guide

The companion notebook `../notebooks/CS-07_sql_complete.ipynb` provides concrete, executable demonstrations of every query architecture discussed:

1. **Cell 1–2: In-Memory Relational Engine Setup:** Instantiates an isolated in-memory SQLite database instance via Python's standard `sqlite3` driver.
2. **Cell 3: Schema DDL & High-Throughput Synthetic Generator:** Creates normalized relational schemas (`users`, `accounts`, `transactions`, `events`) and populates 10,000 synthetic records with deterministic foreign key relationships and known edge cases (intentional duplicates, null attributes, and date gaps).
3. **Cell 4: Window Functions Mastery:** Demonstrates `ROW_NUMBER`, `DENSE_RANK`, `LAG`, `LEAD`, and moving-frame running totals.
4. **Cell 5: The Gaps & Islands Solution:** Executes the date subtraction sequence pattern to identify contiguous login streaks.
5. **Cell 6: User Retention Cohort Analysis:** Implements conditional aggregation to construct an end-to-end cohort retention matrix.
6. **Cell 7: Query Plan Introspection & SARGability Benchmark:** Executes `EXPLAIN QUERY PLAN` on non-SARGable vs. SARGable queries, demonstrating index seek acceleration.
