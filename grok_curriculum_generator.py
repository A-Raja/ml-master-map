#!/usr/bin/env python3
"""
grok_curriculum_generator.py - Generate 5-Part Mathematical Companion Chapters via xAI Grok API.

Produces structured Markdown chapters with:
1. Real-World Problem Context
2. KaTeX Mathematical Mechanism
3. Justification & Alternatives
4. NumPy / Python Architectural Integration
5. Mermaid Visual Mental Model
"""

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

XAI_API_URL = "https://api.x.ai/v1/chat/completions"
DEFAULT_MODEL = os.getenv("XAI_MODEL", "grok-4.7")


def generate_math_companion_chapter(topic: str, out_path: Path, model: str = DEFAULT_MODEL) -> str:
    """Generate a structured 5-section ML mathematical companion chapter using xAI Grok."""
    api_key = os.getenv("XAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("XAI_API_KEY environment variable is required to generate chapters.")

    prompt = (
        f"Write an exhaustive, production-grade ML Mathematical Companion chapter on: {topic}.\n"
        "Include all 5 exact sections:\n"
        "1. ### Real-World Problem Context\n"
        "2. ### Mathematical Mechanism (use crisp LaTeX $$...$$ equations)\n"
        "3. ### Justification & Alternatives\n"
        "4. ### Architectural Integration (clean NumPy or PyTorch implementation)\n"
        "5. ### Visual Mental Model (a valid ```mermaid flowchart TD``` diagram)\n"
    )

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a Principal ML Scientist and textbook author."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.2,
    }
    req = urllib.request.Request(
        XAI_API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "GrokMLMasterMap/1.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            content = json.loads(resp.read().decode("utf-8"))["choices"][0]["message"]["content"]
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"xAI API HTTP {exc.code}: {exc.read().decode('utf-8', errors='replace')}") from exc

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(content, encoding="utf-8")
    print(f"[GrokCurriculum] Saved chapter -> {out_path}")
    return content


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate ML Math Companion Chapters with xAI Grok")
    parser.add_argument("--topic", required=True, help="ML/DL topic to author (e.g., 'Rotary Position Embeddings (RoPE)')")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("math_companions/custom_grok_chapter.md"),
        help="Output Markdown path",
    )
    args = parser.parse_args()
    generate_math_companion_chapter(args.topic, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
