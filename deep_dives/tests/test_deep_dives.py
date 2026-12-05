#!/usr/bin/env python3
"""
test_deep_dives.py
==================
Comprehensive Unit and Integration Test Suite for Deep Dives Curriculum
Verification Suite and 4-Tier Testing Architecture.

Test Coverage:
- Tier 1: Feature Coverage & Quota Thresholds
- Tier 2: Boundary & Corner Cases (JSON corruption, missing IDs, empty cells)
- Tier 3: Cross-Feature Combinations & Python AST Syntax
- Tier 4: Real-World Scenarios & Domain Invariants (Zero External Dependencies)
"""

import os
import sys
import json
import tempfile
import shutil
import unittest

# Add parent directory to sys.path to import verify_deep_dives
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from verify_deep_dives import (
    validate_textbook,
    validate_notebook,
    TOPIC_REGISTRY,
    TOPIC_BY_ID,
    MIN_TEXTBOOK_BYTES,
    MIN_TEXTBOOK_WORDS,
    MIN_MERMAID_DIAGRAMS,
    MIN_DISPLAY_LATEX,
    MIN_MARKDOWN_TABLES,
    MIN_NOTEBOOK_CELLS,
)


class TestTier1FeatureCoverage(unittest.TestCase):
    """Tests for Tier 1: Existence, Quotas, Word Count, Sections, and Pipeline Quotas."""

    def setUp(self):
        self.test_dir = tempfile.mkdtemp(prefix="tier1_test_")
        self.tb_dir = os.path.join(self.test_dir, "textbooks")
        self.nb_dir = os.path.join(self.test_dir, "notebooks")
        os.makedirs(self.tb_dir, exist_ok=True)
        os.makedirs(self.nb_dir, exist_ok=True)
        self.mock_topic = TOPIC_BY_ID["CS-01"]

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def _create_valid_textbook(self, extra_content: str = "") -> str:
        content = (
            "# CS-01: Python Core Architecture\n\n"
            + "## 1. Executive Summary & High-Level Architecture\n"
            + "ELI5 explanation of Python internals.\n\n"
            + "```mermaid\nflowchart TD\n  A[Source] --> B[Bytecode]\n  B --> C[VM]\n```\n\n"
            + "## 2. Motivation & First-Principles Intuition\n"
            + "Detailed motivation and architectural necessity.\n\n"
            + "| Feature | Dynamic | Static |\n|---|---|---|\n| Type | Runtime | Compile |\n\n"
            + "## 3. First-Principles Mathematical Formulation\n"
            + "Mathematical equations defining memory and asymptotic bounds:\n\n"
            + "$$\n\\mathcal{M}(N) = \\sum_{i=1}^N \\text{size}(x_i)\n$$\n\n"
            + "$$\n\\mathcal{T}(N) = O(N \\log N)\n$$\n\n"
            + "$$\n\\mathbb{E}[X] = \\int x p(x) dx\n$$\n\n"
            + "$$\n\\nabla_\\theta \\mathcal{L}(\\theta) = 0\n$$\n\n"
            + "## 4. Algorithmic Mechanics & Step-by-Step Computational Workflow\n"
            + "```mermaid\nflowchart LR\n  In --> Step1 --> Out\n```\n\n"
            + "Computational breakdown and tensor shape transformations.\n\n"
            + "## 5. Real-World Architecture & Engineering Implementation\n"
            + "In-depth discussion of CPython memory allocators (pymalloc).\n\n"
            + "## 6. Comparative Decision Matrix & Trade-Off Analysis\n"
            + "| System | Speed | Memory | Concurrency |\n|---|---|---|---|\n| CPython | Fast | Medium | GIL |\n\n"
            + "## 7. Failure Modes, Edge Cases & Antipatterns\n"
            + "| Failure Mode | Root Cause | Observable Symptom | Detection Method | Mitigation Strategy |\n|---|---|---|---|---|\n| Mem Leak | Cycle | Growth | tracemalloc | gc.collect() |\n\n"
            + "## 8. Senior-Level System Design & Staff Interview Questions\n"
            + "FAANG level architectural scenarios with candidate scoring rubric.\n\n"
            + "## 9. Laboratory Walkthrough & Notebook Companion Guide\n"
            + "Interactive laboratory companion at `../notebooks/CS-01_python_core.ipynb`.\n\n"
            + ("Comprehensive technical deep dive discussion exploring internals. " * 320)
            + extra_content
        )
        file_path = os.path.join(self.tb_dir, "CS-01_python_core.md")
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(content)
        return file_path

    def test_missing_files_detected(self):
        """Missing textbook and notebook are detected and flagged as non-existent."""
        res_tb = validate_textbook(self.mock_topic, self.tb_dir)
        self.assertFalse(res_tb.exists)
        self.assertFalse(res_tb.passed)
        self.assertIn("Missing textbook file", res_tb.errors[0])

        res_nb = validate_notebook(self.mock_topic, self.nb_dir)
        self.assertFalse(res_nb.exists)
        self.assertFalse(res_nb.passed)
        self.assertIn("Missing notebook file", res_nb.errors[0])

    def test_valid_textbook_passes(self):
        """Fully compliant textbook meeting all quotas passes."""
        self._create_valid_textbook()
        res = validate_textbook(self.mock_topic, self.tb_dir)
        self.assertTrue(res.exists)
        self.assertTrue(res.passed, f"Validation errors: {res.errors}")
        self.assertGreaterEqual(res.metrics["size_bytes"], MIN_TEXTBOOK_BYTES)
        self.assertGreaterEqual(res.metrics["word_count"], MIN_TEXTBOOK_WORDS)
        self.assertGreaterEqual(res.metrics["mermaid_count"], MIN_MERMAID_DIAGRAMS)
        self.assertGreaterEqual(res.metrics["display_latex_count"], MIN_DISPLAY_LATEX)
        self.assertGreaterEqual(res.metrics["table_count"], MIN_MARKDOWN_TABLES)

    def test_undersized_textbook_fails(self):
        """Textbook smaller than 15KB fails size assertion."""
        file_path = os.path.join(self.tb_dir, "CS-01_python_core.md")
        with open(file_path, "w", encoding="utf-8") as f:
            f.write("# Short Stub\n## Executive Summary\nShort content")
        res = validate_textbook(self.mock_topic, self.tb_dir)
        self.assertFalse(res.passed)
        self.assertTrue(any("below required minimum" in e for e in res.errors))

    def test_missing_section_fails(self):
        """Textbook missing one of the 9 mandatory sections fails."""
        file_path = os.path.join(self.tb_dir, "CS-01_python_core.md")
        # Generate valid content but omit Section 7 (Failure Modes)
        valid_path = self._create_valid_textbook()
        with open(valid_path, "r", encoding="utf-8") as f:
            c = f.read()
        c_modified = c.replace("## 7. Failure Modes, Edge Cases & Antipatterns", "## Other Content")
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(c_modified)
        res = validate_textbook(self.mock_topic, self.tb_dir)
        self.assertFalse(res.passed)
        self.assertTrue(any("Missing" in e and "mandatory sections" in e for e in res.errors))


class TestTier2BoundaryAndCornerCases(unittest.TestCase):
    """Tests for Tier 2: Schema integrity, cell IDs, empty cells, corrupted JSON."""

    def setUp(self):
        self.test_dir = tempfile.mkdtemp(prefix="tier2_test_")
        self.nb_dir = os.path.join(self.test_dir, "notebooks")
        os.makedirs(self.nb_dir, exist_ok=True)
        self.mock_topic = TOPIC_BY_ID["CS-01"]

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def _get_base_notebook_data(self):
        return {
            "nbformat": 4,
            "nbformat_minor": 5,
            "metadata": {"language_info": {"name": "python"}},
            "cells": [
                {"id": f"cell-{i}", "cell_type": "code", "metadata": {}, "execution_count": None, "source": ["x = 1\n"], "outputs": []}
                for i in range(7)
            ],
        }

    def test_corrupted_json_detected(self):
        """Malformed JSON string causes clean error reporting."""
        nb_path = os.path.join(self.nb_dir, "CS-01_python_core.ipynb")
        with open(nb_path, "w", encoding="utf-8") as f:
            f.write("{ invalid json [ unbalanced brackets ...")
        res = validate_notebook(self.mock_topic, self.nb_dir)
        self.assertFalse(res.passed)
        self.assertTrue(any("Corrupted or invalid JSON" in e for e in res.errors))

    def test_missing_cell_id_detected(self):
        """Cell missing 'id' key violates nbformat v4.5 schema."""
        data = self._get_base_notebook_data()
        del data["cells"][3]["id"]
        nb_path = os.path.join(self.nb_dir, "CS-01_python_core.ipynb")
        with open(nb_path, "w", encoding="utf-8") as f:
            json.dump(data, f)
        res = validate_notebook(self.mock_topic, self.nb_dir)
        self.assertFalse(res.passed)
        self.assertTrue(any("missing required 'id' attribute" in e for e in res.errors))

    def test_empty_cell_source_detected(self):
        """Cell with empty whitespace-only source fails validation."""
        data = self._get_base_notebook_data()
        data["cells"][2]["source"] = ["   \n", "   "]
        nb_path = os.path.join(self.nb_dir, "CS-01_python_core.ipynb")
        with open(nb_path, "w", encoding="utf-8") as f:
            json.dump(data, f)
        res = validate_notebook(self.mock_topic, self.nb_dir)
        self.assertFalse(res.passed)
        self.assertTrue(any("empty or whitespace-only" in e for e in res.errors))


class TestTier3CrossFeatureAndAST(unittest.TestCase):
    """Tests for Tier 3: Python AST validation and magic stripping."""

    def setUp(self):
        self.test_dir = tempfile.mkdtemp(prefix="tier3_test_")
        self.nb_dir = os.path.join(self.test_dir, "notebooks")
        os.makedirs(self.nb_dir, exist_ok=True)
        self.mock_topic = TOPIC_BY_ID["CS-01"]

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def _get_base_notebook_data(self):
        return {
            "nbformat": 4,
            "nbformat_minor": 5,
            "metadata": {"language_info": {"name": "python"}},
            "cells": [
                {"id": f"cell-{i}", "cell_type": "code", "metadata": {}, "execution_count": None, "source": ["rng = np.random.default_rng(42)\n"], "outputs": []}
                for i in range(7)
            ],
        }

    def test_ast_syntax_error_detected(self):
        """Invalid Python syntax in code cell triggers AST error."""
        data = self._get_base_notebook_data()
        data["cells"][2]["source"] = ["def broken_func(a, b:\n", "    return a + b\n"]
        nb_path = os.path.join(self.nb_dir, "CS-01_python_core.ipynb")
        with open(nb_path, "w", encoding="utf-8") as f:
            json.dump(data, f)
        res = validate_notebook(self.mock_topic, self.nb_dir)
        self.assertFalse(res.passed)
        self.assertTrue(any("AST SyntaxError" in e for e in res.errors))

    def test_ipython_magics_safely_parsed(self):
        """IPython magics (%...) and shell commands (!...) are sanitized for AST parsing."""
        data = self._get_base_notebook_data()
        data["cells"][1]["source"] = [
            "%matplotlib inline\n",
            "%timeit [x*2 for x in range(100)]\n",
            "!ls -la\n",
            "val = 42\n",
        ]
        nb_path = os.path.join(self.nb_dir, "CS-01_python_core.ipynb")
        with open(nb_path, "w", encoding="utf-8") as f:
            json.dump(data, f)
        res = validate_notebook(self.mock_topic, self.nb_dir)
        self.assertTrue(res.passed, f"Failed on magics: {res.errors}")


class TestTier4RealWorldInvariants(unittest.TestCase):
    """Tests for Tier 4: Zero external file/network dependencies & synthetic generation."""

    def setUp(self):
        self.test_dir = tempfile.mkdtemp(prefix="tier4_test_")
        self.nb_dir = os.path.join(self.test_dir, "notebooks")
        os.makedirs(self.nb_dir, exist_ok=True)
        self.mock_topic = TOPIC_BY_ID["CS-01"]

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def _get_base_notebook_data(self):
        return {
            "nbformat": 4,
            "nbformat_minor": 5,
            "metadata": {"language_info": {"name": "python"}},
            "cells": [
                {"id": f"cell-{i}", "cell_type": "code", "metadata": {}, "execution_count": None, "source": ["rng = np.random.default_rng(42)\n"], "outputs": []}
                for i in range(7)
            ],
        }

    def test_banned_pd_read_csv_rejection(self):
        """Calling pd.read_csv triggers Zero External Dependency violation."""
        data = self._get_base_notebook_data()
        data["cells"][2]["source"] = [
            "import pandas as pd\n",
            "df = pd.read_csv('housing_data.csv')\n",
        ]
        nb_path = os.path.join(self.nb_dir, "CS-01_python_core.ipynb")
        with open(nb_path, "w", encoding="utf-8") as f:
            json.dump(data, f)
        res = validate_notebook(self.mock_topic, self.nb_dir)
        self.assertFalse(res.passed)
        self.assertTrue(any("Zero External Dependency Violation" in e and "read_csv" in e for e in res.errors))

    def test_banned_network_requests_rejection(self):
        """Calling requests.get triggers Zero External Dependency violation."""
        data = self._get_base_notebook_data()
        data["cells"][2]["source"] = [
            "import requests\n",
            "resp = requests.get('https://raw.githubusercontent.com/data.csv')\n",
        ]
        nb_path = os.path.join(self.nb_dir, "CS-01_python_core.ipynb")
        with open(nb_path, "w", encoding="utf-8") as f:
            json.dump(data, f)
        res = validate_notebook(self.mock_topic, self.nb_dir)
        self.assertFalse(res.passed)
        self.assertTrue(any("Zero External Dependency Violation" in e and "network" in e for e in res.errors))

    def test_synthetic_data_patterns_recognized(self):
        """Notebook utilizing np.random.default_rng is recognized as having synthetic data."""
        data = self._get_base_notebook_data()
        nb_path = os.path.join(self.nb_dir, "CS-01_python_core.ipynb")
        with open(nb_path, "w", encoding="utf-8") as f:
            json.dump(data, f)
        res = validate_notebook(self.mock_topic, self.nb_dir)
        self.assertTrue(res.passed)
        self.assertFalse(any("No explicit synthetic data generation" in w for w in res.warnings))


if __name__ == "__main__":
    unittest.main()
