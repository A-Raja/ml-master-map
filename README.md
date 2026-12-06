# ML Master Map — Interactive ML, GenAI & Data Engineering Knowledge Suite

[![CI](https://github.com/A-Raja/ml-master-map/actions/workflows/ci.yml/badge.svg)](https://github.com/A-Raja/ml-master-map/actions/workflows/ci.yml)

An interactive, self-contained **Machine Learning, Deep Learning, GenAI & Data Engineering Educational Suite** hosted on GitHub Pages—featuring the **v35 ML Master Map**, **19-Part Data Engineering Syllabus**, **GenAI & Agents Syllabus**, **16-Service AWS Console Simulator**, **4 Enterprise DE Production Blueprints**, **63 HTML cheatsheets**, **KaTeX mathematical companions**, and an embedded **⚡ Ask Grok AI Tutor** (`grok-4.3`).

---

## 🌐 Live Interactive Portals on GitHub Pages (Open Access — Zero Login)

| Interactive Portal | Live GitHub Pages URL |
| :--- | :--- |
| **Machine Learning & Data Science Master Map (v35)** | **[a-raja.github.io/ml-master-map/](https://a-raja.github.io/ml-master-map/)** |
| **Complete Data Engineering Master Syllabus** *(19 Parts • 60 Sections • 53+ Visuals)* | **[a-raja.github.io/ml-master-map/de-syllabus/](https://a-raja.github.io/ml-master-map/de-syllabus/)** |
| **Master GenAI, LLMs & AI Agents Syllabus** | **[a-raja.github.io/ml-master-map/genai-syllabus/](https://a-raja.github.io/ml-master-map/genai-syllabus/)** |
| **AWS Data Engineering Console & Architecture Simulator** *(16 Services)* | **[a-raja.github.io/ml-master-map/aws-console-guide/](https://a-raja.github.io/ml-master-map/aws-console-guide/)** |
| **Enterprise Data Engineering Production Projects Hub** *(4 Blueprints)* | **[a-raja.github.io/ml-master-map/de-projects/](https://a-raja.github.io/ml-master-map/de-projects/)** |

---

## Repository Contents

- **`index.html` (`master_map.html`)**: Full v35 Interactive ML & Data Science Knowledge Graph (100% functional offline).
- **`de-syllabus/`**: Complete 19-Part Data Engineering Master Syllabus.
- **`genai-syllabus/`**: Master GenAI, Transformers, RAG & AI Agents Syllabus.
- **`aws-console-guide/`**: Interactive AWS Data Engineering Console Simulator & Topology Explorer across 16 AWS services.
- **`de-projects/`**: Interactive Production Projects Hub (`FinTech CDC Streaming`, `Medallion Lakehouse + dbt`, `100k/sec Clickstream`, `Self-Healing Data Quality`).
- **`cheatsheets/` & `deep_dives/` & `math_companions/`**: 63 standalone visual HTML cheatsheets, companion `.ipynb` practice notebooks, textbooks, and KaTeX math companions.
- **⚡ Embedded Ask Grok AI Tutor (`grok-4.3`)**: Floating in-browser study drawer across all 5 portals (`localStorage` API key).
- **`grok_curriculum_generator.py`**: CLI tool using `grok-4.7` to author new 5-part Mathematical Companion chapters.

---

## Generate a New Chapter via xAI Grok CLI

```bash
export XAI_API_KEY="xai-your-key-here"
python grok_curriculum_generator.py \
  --topic "Grouped Query Attention (GQA) and KV Cache Memory Reduction" \
  --out math_companions/gqa_kv_cache.md
```
