import json


def markdown(source):
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def code(source):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


nb = {
    "cells": [
        markdown(
            """# Pakistan NHDR 2017 Local LLM Analyzer

This notebook is a compact run guide for the Assignment 1 template. It uses `pk-nhdr.pdf` and the same Python modules as the Streamlit dashboard.
"""
        ),
        markdown(
            """## 1. Project Settings

The main country/report/model settings are stored in `project_config.py` so the pipeline can be reused for another assigned report later.
"""
        ),
        code(
            """from project_config import PDF_PATH, REPORT_COUNTRY, REPORT_YEAR, REPORT_TITLE, MODELS

print(PDF_PATH)
print(REPORT_COUNTRY, REPORT_YEAR)
print(REPORT_TITLE)
print(MODELS)
"""
        ),
        markdown(
            """## 2. Create Template Cache

Use this step when you want the dashboard to open quickly without waiting for Ollama. For final submission evidence, run the full `pipeline.py` step afterwards.
"""
        ),
        code(
            """from scratch.generate_fallback_cache import generate_fallback

generate_fallback()
"""
        ),
        markdown(
            """## 3. Optional Full Local LLM Pipeline

Run this after pulling the Ollama models listed in the README. It regenerates `results/*.json` from the Pakistan PDF and uses a different model as the judge.
"""
        ),
        code(
            """# Uncomment to run the full pipeline.
# %run pipeline.py
"""
        ),
        markdown("""## 4. Inspect Cached JSON Outputs"""),
        code(
            """import json

with open("results/summary.json", encoding="utf-8") as f:
    summary = json.load(f)

print(summary["country"], summary["year"])
print(summary["theme_counts"])
print(summary["models_tested"])
"""
        ),
        markdown("""## 5. Generate Static Figures"""),
        code("""%run visualize.py\n"""),
        markdown(
            """## 6. Dashboard

Run this in a terminal:

```bash
streamlit run analyzer_app.py
```

The dashboard includes theme plots, indicator comparison, a radar chart, youth-specific visualisations and LLM-as-a-judge evaluation.
"""
        ),
        markdown(
            """## Report Notes

For the written report, explain:

- PDF parsing and cleaning method.
- Chunking and retrieval strategy.
- Prompts used in `src/llm_client.py` and `src/evaluator.py`.
- Why a separate judge model was used.
- Interpretation of theme distribution, structured indicators and cross-model differences.
- Dashboard figures selected from `results/plots/`.
"""
        ),
    ],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}


with open("run_pipeline.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2)

print("run_pipeline.ipynb regenerated for Pakistan NHDR 2017.")
