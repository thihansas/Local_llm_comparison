# Young Pakistan LLM Workbench

This repository contains my Assignment 1 coding case study for the Pakistan National Human Development Report 2017, *Unleashing the Potential of a Young Pakistan*.

The aim is to turn the PDF into structured data that can be inspected in a dashboard. The project uses local LLMs through Ollama for summarisation, JSON extraction and model comparison.

## Main Idea

The Pakistan report is centred on a simple question: can the country's large youth population become a human development advantage? I built the dashboard around that question rather than only listing generic PDF summaries.

The workflow is:

1. Read `pk-nhdr.pdf`.
2. Clean and chunk the extracted text.
3. Count required themes in the document.
4. Ask local LLMs to extract summaries, strengths, challenges, indicators and time-based values.
5. Ask a different local LLM to judge output quality.
6. Save the outputs as JSON and visualise them in Streamlit.

## Files

```text
.
|-- pk-nhdr.pdf
|-- project_config.py
|-- pipeline.py
|-- analyzer_app.py
|-- visualize.py
|-- run_pipeline.ipynb
|-- requirements.txt
|-- src/
|   |-- pdf_processor.py
|   |-- vector_store.py
|   |-- llm_client.py
|   `-- evaluator.py
|-- scratch/
|   |-- generate_fallback_cache.py
|   `-- create_notebook.py
`-- results/
    |-- summary.json
    |-- llama3_2_results.json
    |-- qwen2_5_3b_results.json
    |-- phi3_mini_results.json
    `-- plots/
```

## Install

```bash
python -m pip install -r requirements.txt
```

Install Ollama, then pull the local models:

```bash
ollama pull nomic-embed-text
ollama pull llama3.2
ollama pull qwen2.5:3b
ollama pull phi3:mini
```

## Run

Generate real local-LLM outputs and then open the dashboard:

```bash
python pipeline.py
streamlit run analyzer_app.py
```

`pipeline.py` regenerates model outputs by default. Use `python pipeline.py --use-cache`
only when you intentionally want to reuse already-generated real Ollama outputs.

Static report figures:

```bash
python visualize.py
```

## Dashboard Pages

The Streamlit app is organised as a workbench:

- Report Snapshot
- Theme Evidence
- Indicator Lab
- Youth Dividend
- Model Audit

This gives the dashboard a Pakistan youth-development structure instead of copying the layout of the sample project.

## Report Evidence

The report can refer to:

- prompt templates in `src/llm_client.py`;
- judge prompt in `src/evaluator.py`;
- structured outputs in `results/*.json`;
- figures in `results/plots/`;
- implementation notes in `pipeline.py`, `src/pdf_processor.py` and `src/vector_store.py`.

Do not use `scratch/generate_fallback_cache.py` for submitted analysis. It creates a
transparent demo cache only and does not represent real model comparison results.
