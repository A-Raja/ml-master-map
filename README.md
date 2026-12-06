# Grok ML Master Map — Interactive ML, Deep Learning & Data Engineering Knowledge Graph

[![CI](https://github.com/A-Raja/grok-ml-master-map/actions/workflows/ci.yml/badge.svg)](https://github.com/A-Raja/grok-ml-master-map/actions/workflows/ci.yml)

An interactive, self-contained **Machine Learning, Deep Learning, GenAI & Data Engineering Educational Platform** featuring **63 HTML interactive cheatsheets**, runnable **Jupyter Notebooks**, **KaTeX mathematical companions**, and an embedded **⚡ Ask Grok AI Tutor** (`grok-4.3`).

👉 **Live Interactive App (GitHub Pages):** **[https://a-raja.github.io/grok-ml-master-map/](https://a-raja.github.io/grok-ml-master-map/)**

---

## Live Custom-Domain Portals on `ramethi.com` (Open Access — No Login Required)

| Portal | Live URL |
| :--- | :--- |
| **Machine Learning Master Map** | https://stocks.ramethi.com/ml-master-map |
| **Complete Data Engineering Master Syllabus** *(19 Parts • 60 Sections • 53+ Visuals)* | https://stocks.ramethi.com/de-syllabus |
| **Master GenAI, LLMs & AI Agents Syllabus** | https://stocks.ramethi.com/genai-syllabus |
| **AWS Data Engineering Console & Architecture Guide** | https://stocks.ramethi.com/aws-console-guide |
| **Enterprise Data Engineering Production Projects Hub** | https://stocks.ramethi.com/de-projects |

---

## Features

- **Interactive Knowledge Graph (`index.html` / `master_map.html`)**: Explore algorithms, loss functions, optimization theory, probability/statistics, transformers, and data pipelines visually—100% functional offline with zero server dependencies.
- **⚡ Embedded Ask Grok AI Tutor**: Floating in-browser study drawer wired to `https://api.x.ai/v1/chat/completions` (`grok-4.3`). Enter your own `XAI_API_KEY` (stored locally in `localStorage`) to ask for intuitive derivations, interview follow-ups, or NumPy/PyTorch examples on any node you click.
- **63 Deep-Dive Cheatsheets, Notebooks & Textbooks**:
  - `cheatsheets/` — 63 standalone visual HTML cheatsheets (`CS-01` Python Core through Advanced Deep Learning & Transformers).
  - `deep_dives/notebooks/` — Companion `.ipynb` practice notebooks.
  - `deep_dives/textbooks/` — Long-form conceptual guides.
  - `math_companions/` — KaTeX math companions covering Linear Algebra, Calculus, Optimization, Probability, Statistics & GenAI.
- **Grok Curriculum Chapter Generator (`grok_curriculum_generator.py`)**: CLI tool using `grok-4.7` to author new 5-part Mathematical Companion chapters with LaTeX proofs, NumPy code, and Mermaid diagrams.

---

## Generate a New Chapter via xAI Grok CLI

```bash
export XAI_API_KEY="xai-your-key-here"
python grok_curriculum_generator.py \
  --topic "Grouped Query Attention (GQA) and KV Cache Memory Reduction" \
  --out math_companions/gqa_kv_cache.md
```
