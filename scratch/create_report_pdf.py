import json
import os
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_DIR = os.path.join(ROOT, "reports")
OUT_PATH = os.path.join(OUT_DIR, "Pakistan_NHDR_2017_LLM_Report.pdf")
PLOTS = os.path.join(ROOT, "results", "plots")

BLUE = "#1d4ed8"
LIGHT_BLUE = "#eff6ff"
INK = "#102033"
MUTED = "#475569"
LINE = "#bfdbfe"


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def wrap(text, width=94):
    lines = []
    for para in str(text).split("\n"):
        para = para.strip()
        if not para:
            lines.append("")
        else:
            lines.extend(textwrap.wrap(para, width=width))
    return "\n".join(lines)


def add_text(ax, x, y, text, size=9.2, color=INK, weight="normal", width=94, line_gap=0.028):
    wrapped = wrap(text, width)
    ax.text(x, y, wrapped, ha="left", va="top", fontsize=size, color=color, fontweight=weight, linespacing=1.28)
    return y - (wrapped.count("\n") + 1) * line_gap


def title_page(ax, title, subtitle):
    ax.add_patch(plt.Rectangle((0, 0.86), 1, 0.14, transform=ax.transAxes, color=LIGHT_BLUE, zorder=-1))
    ax.text(0.055, 0.94, title, ha="left", va="top", fontsize=18, fontweight="bold", color=INK)
    ax.text(0.055, 0.895, subtitle, ha="left", va="top", fontsize=10.5, color=MUTED)


def page_header(ax, heading, page_no):
    ax.text(0.055, 0.965, heading, ha="left", va="top", fontsize=13.5, fontweight="bold", color=INK)
    ax.plot([0.055, 0.945], [0.935, 0.935], color=LINE, lw=1.1)
    ax.text(0.945, 0.965, f"{page_no}", ha="right", va="top", fontsize=8.5, color=MUTED)


def add_image(ax, path, x, y, w, h, title=None):
    if title:
        ax.text(x, y + h + 0.02, title, ha="left", va="bottom", fontsize=9.0, fontweight="bold", color=INK)
    if not os.path.exists(path):
        ax.text(x, y + h / 2, f"Missing figure:\n{os.path.basename(path)}", ha="center", va="center", fontsize=8, color="red")
        return
    img = Image.open(path)
    ax.imshow(img, extent=(x, x + w, y, y + h), aspect="auto")
    ax.add_patch(plt.Rectangle((x, y), w, h, fill=False, edgecolor=LINE, linewidth=0.8))


def add_table(ax, rows, x, y, w, row_h=0.033, col_fracs=None, size=8.4):
    if col_fracs is None:
        col_fracs = [0.42, 0.58]
    norm = sum(col_fracs)
    widths = [w * frac / norm for frac in col_fracs]
    for i, row in enumerate(rows):
        yy = y - i * row_h
        bg = LIGHT_BLUE if i == 0 else ("#ffffff" if i % 2 else "#f8fbff")
        ax.add_patch(plt.Rectangle((x, yy - row_h + 0.003), w, row_h, color=bg, ec=LINE, lw=0.5))
        cursor = x
        for j, cell in enumerate(row):
            ax.text(
                cursor + 0.008,
                yy - 0.009,
                str(cell),
                ha="left",
                va="top",
                fontsize=size,
                color=INK,
                fontweight="bold" if i == 0 else "normal",
            )
            cursor += widths[min(j, len(widths) - 1)]


def cleaned_key_result_lines(result):
    raw_text = result.get("key_results", "") or ""
    lines = []
    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        lowered = line.lower()
        if lowered.startswith("here are ") and "key results" in lowered:
            continue
        line = line.lstrip("-*• ").strip()
        if not line:
            continue
        if "only non-african country amongst the bottom ten commonwealth countries" in lowered:
            continue
        lines.append(line)
    return lines


def synthesized_list(results, key, target_count=5):
    merged = []
    seen = set()
    for result in results.values():
        for item in result.get("strengths_challenges", {}).get(key, []):
            cleaned = " ".join(str(item).split())
            token = cleaned.lower()
            if not cleaned or token in seen:
                continue
            seen.add(token)
            merged.append(cleaned)
            if len(merged) >= target_count:
                return merged
    return merged


def rounded_seconds(value):
    if value is None:
        return "null"
    return f"{float(value):.1f}"


def fmt_value(value, suffix=""):
    if value is None:
        return "null"
    return f"{value}{suffix}"


def indicator_compare_rows(models):
    rows = [("Indicator", "llama3.2", "qwen2.5:3b", "phi3:mini", "Note")]
    field_specs = [
        ("HDI value", "hdi_value", ""),
        ("HDI rank", "hdi_rank", ""),
        ("Expected years of schooling", "expected_schooling", ""),
        ("Mean years of schooling", "mean_schooling", "llama3.2 value 62.2 is implausible"),
        ("Population (million)", "population", ""),
        ("Life expectancy", "life_expectancy", ""),
        ("GNI per capita", "gni_per_capita", ""),
    ]
    for label, field, note in field_specs:
        rows.append(
            (
                label,
                fmt_value(models["llama3.2"]["numerical_indicators"].get(field)),
                fmt_value(models["qwen2.5:3b"]["numerical_indicators"].get(field)),
                fmt_value(models["phi3:mini"]["numerical_indicators"].get(field)),
                note,
            )
        )
    return rows


def model_audit_sentence(bench):
    ordered = sorted(
        bench.items(),
        key=lambda item: ((item[1].get("faithfulness") or 0), -(item[1].get("total_latency") or 0)),
        reverse=True,
    )
    fastest = min(bench.items(), key=lambda item: item[1].get("total_latency") or float("inf"))[0]
    slowest = max(bench.items(), key=lambda item: item[1].get("total_latency") or 0)[0]
    strongest = ordered[0][0] if ordered else "No model"
    return (
        f"The clean rerun shows stronger qualitative coverage than numeric stability. {strongest} achieved the strongest judge score in this run, "
        f"{fastest} was the fastest model, and {slowest} was the slowest. Across the three models, structured indicator extraction remained inconsistent, "
        "so the figures should be read as a comparison of model behaviour rather than a settled statistical table."
    )


def new_page(heading, page_no):
    fig, ax = plt.subplots(figsize=(8.27, 11.69))
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    page_header(ax, heading, page_no)
    return fig, ax


def save_page(pdf, fig):
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    summary = load_json(os.path.join(ROOT, "results", "summary.json"))
    model_files = {
        "llama3.2": "llama3_2_results.json",
        "qwen2.5:3b": "qwen2_5_3b_results.json",
        "phi3:mini": "phi3_mini_results.json",
    }
    models = {m: load_json(os.path.join(ROOT, "results", f)) for m, f in model_files.items()}
    primary = models["llama3.2"]
    bench = summary["benchmark_summary"]

    with PdfPages(OUT_PATH) as pdf:
        fig, ax = plt.subplots(figsize=(8.27, 11.69))
        ax.set_axis_off()
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        title_page(
            ax,
            "Local LLM Country Development Intelligence: Pakistan NHDR 2017",
            "PDF processing, prompt-based extraction, cross-model evaluation and dashboard visualisation",
        )
        y = 0.82
        y = add_text(
            ax,
            0.055,
            y,
            "Report analysed: Pakistan National Human Development Report 2017, Unleashing the Potential of a Young Pakistan. "
            "The project builds a local LLM pipeline that converts the PDF into summaries, structured indicators, thematic counts and dashboard figures.",
            size=10,
            width=92,
        )
        y -= 0.02
        key_points = "\n".join([f"- {line}" for line in cleaned_key_result_lines(primary)])
        y = add_text(ax, 0.055, y, "Key extracted results", size=11, weight="bold", width=90, line_gap=0.03)
        y = add_text(ax, 0.075, y, key_points, size=9.2, width=88, line_gap=0.026)
        y = add_text(ax, 0.055, y - 0.004, "Note: raw LLM scaffolding text and one unsupported Commonwealth-ranking claim were removed from this section because the judge model explicitly flagged them as unfaithful to the retrieved context.", size=8.5, width=100, line_gap=0.022)
        rows = [
            ("Component", "Implementation"),
            ("PDF parsing", "pypdf extraction, cleaning, line-break normalisation"),
            ("Chunking", "800 character sliding windows with 150 character overlap"),
            ("Retrieval", "Local vector store using nomic-embed-text embeddings"),
            ("LLMs compared", "llama3.2, qwen2.5:3b and phi3:mini"),
            ("Evaluation", "LLM-as-a-judge scoring for faithfulness and relevance"),
            ("Dashboard", "Streamlit workbench with theme, indicator, youth and model-audit pages"),
        ]
        add_table(ax, rows, 0.055, 0.34, 0.89, row_h=0.04, col_fracs=[0.28, 0.72], size=8.5)
        ax.text(0.055, 0.075, "Repository: https://github.com/thihansas/Local_llm_comparison", fontsize=8.5, color=BLUE)
        save_page(pdf, fig)

        fig, ax = new_page("1. Method and Prompt Design", 2)
        y = 0.90
        y = add_text(ax, 0.055, y, "The PDF pipeline separates the problem into reproducible steps: load the report, clean text, segment the document, build a vector index, retrieve relevant chunks and then call local LLMs with task-specific prompts. This design was chosen because the report is long, contains tables and narrative sections, and cannot be handled reliably as one prompt on a local model.", size=9.2, width=96)
        y = add_text(ax, 0.055, y - 0.01, "RAG design rationale: chunks are 800 characters with 150-character overlap so each retrieval unit stays small enough for local models while still preserving sentence continuity. Retrieval uses compact top-k context windows per task to keep prompts focused on likely evidence rather than flooding the model with loosely related pages.", size=9.0, width=97)
        prompt_rows = [
            ("Task", "Optimised prompt pattern used"),
            ("Executive summary", "Act as a UN development analyst. Use only verified retrieved context. Return 4-5 concise bullet findings."),
            ("Chapter summaries", "Act as a strict technical writer. Summarise each chapter in fewer than 100 words with no intro or outro."),
            ("Strengths/challenges", "Return strict JSON with 5-8 strengths and 5-8 challenges, grounded in retrieved text."),
            ("Numerical indicators", "Return strict JSON for HDI, rank, life expectancy, schooling, GNI and population; use null if absent."),
            ("Time trends", "Return strict JSON records: year, value and indicator_name for values that can be plotted over time."),
            ("Judge prompt", "Score faithfulness and relevance from 1-5 against ground-truth context; return JSON with justification."),
        ]
        add_table(ax, prompt_rows, 0.055, 0.73, 0.89, row_h=0.056, col_fracs=[0.26, 0.74], size=7.8)
        y = add_text(ax, 0.055, 0.31, "Why these prompts were used", size=10.5, weight="bold", width=95)
        y = add_text(ax, 0.055, y, "The prompts use role setting, context restriction and explicit output schemas. The context restriction reduces hallucination, while JSON schemas make the outputs machine-readable for plotting. Temperature is kept low for extraction tasks because numeric indicators and evaluation scores need consistency more than creativity.", size=9.0, width=96)
        y = add_text(ax, 0.055, y - 0.015, "Chapter summaries produced", size=10.5, weight="bold", width=95)
        chapter_text = " ".join([f"Ch. {k}: {v}" for k, v in primary["chapter_summaries"].items()])
        add_text(ax, 0.055, y, chapter_text, size=8.2, width=112, line_gap=0.020)
        save_page(pdf, fig)

        fig, ax = new_page("2. Thematic Extraction and Qualitative Findings", 3)
        counts = summary["theme_counts"]
        total = sum(counts.values())
        ordered = sorted(counts.items(), key=lambda item: item[1], reverse=True)
        theme_text = ", ".join([f"{k}: {v}" for k, v in ordered])
        y = add_text(ax, 0.055, 0.90, f"The seven required themes were counted using deterministic regular-expression stems so that the visualisation is reproducible. The strongest themes were {ordered[0][0]} and {ordered[1][0]}. Counts were: {theme_text}. Total theme mentions counted: {total}.", size=9.0, width=98)
        add_image(ax, os.path.join(PLOTS, "theme_frequencies.png"), 0.055, 0.47, 0.42, 0.30, "Figure 1. Theme frequency distribution")
        add_image(ax, os.path.join(PLOTS, "theme_timeline.png"), 0.525, 0.47, 0.42, 0.30, "Figure 2. Theme positions by PDF page")
        strengths = "; ".join(synthesized_list(models, "strengths", target_count=5))
        challenges = "; ".join(synthesized_list(models, "challenges", target_count=5))
        y = add_text(ax, 0.055, 0.41, "Strengths extracted", size=10, weight="bold", width=90)
        y = add_text(ax, 0.055, y, strengths, size=8.4, width=105, line_gap=0.020)
        y = add_text(ax, 0.055, y - 0.008, "Challenges extracted", size=10, weight="bold", width=90)
        y = add_text(ax, 0.055, y, challenges, size=8.4, width=105, line_gap=0.020)
        y = add_text(ax, 0.055, y - 0.008, "No single model produced the requested 5-8 strengths cleanly, so these lists synthesise repeated strengths and challenges across the three model outputs instead of pretending one short list met the target.", size=8.5, width=104, line_gap=0.021)
        add_text(ax, 0.055, y, "Interpretation: the clean rerun keeps the report's core story intact. Education and employment still dominate the thematic signal, while gender remains prominent because the report repeatedly links youth disadvantage to unequal opportunities for young women.", size=8.7, width=103)
        save_page(pdf, fig)

        fig, ax = new_page("3. Structured Indicators and Trends", 4)
        add_table(ax, indicator_compare_rows(models), 0.055, 0.90, 0.89, row_h=0.043, col_fracs=[0.22, 0.14, 0.14, 0.14, 0.36], size=7.3)
        add_text(ax, 0.055, 0.53, "This side-by-side table is shown to make extraction failures visible. It is not a consensus estimate.", size=8.4, width=105, line_gap=0.021)
        add_image(ax, os.path.join(PLOTS, "development_radar_profile.png"), 0.055, 0.21, 0.28, 0.22, "Figure 3. Normalised development radar")
        add_image(ax, os.path.join(PLOTS, "hdi_historical_trend.png"), 0.365, 0.21, 0.28, 0.22, "Figure 4. HDI trend over time")
        add_image(ax, os.path.join(PLOTS, "regional_hdi_2015.png"), 0.675, 0.21, 0.25, 0.22, "Figure 5. Regional HDI comparison")
        add_text(ax, 0.055, 0.16, "Interpretation: the figures still support a regional inequality story, but the clean rerun also makes the pipeline limitation obvious. Trend extraction is usable only for the model that produced a plausible HDI-like series, so the trend figure is best read as an extraction example rather than a consensus estimate.", size=8.6, width=106)
        save_page(pdf, fig)

        fig, ax = new_page("4. Dashboard and Cross-LLM Evaluation", 5)
        add_text(ax, 0.055, 0.90, "The Streamlit dashboard is organised as a workbench rather than a static report. It includes pages for report snapshot, theme evidence, indicator lab, youth dividend and model audit. This design lets the user switch between one model's outputs and cross-model comparison views.", size=9.0, width=96)
        add_table(
            ax,
            [("Model", "Faithfulness / Relevance / Latency / Verbosity")]
            + [
                (model, f"{data['faithfulness']} / {data['relevance']} / {rounded_seconds(data['total_latency'])} sec / {data['verbosity']} words")
                for model, data in bench.items()
            ],
            0.055,
            0.80,
            0.89,
            row_h=0.032,
            col_fracs=[0.22, 0.78],
            size=7.7,
        )
        add_text(ax, 0.055, 0.66, model_audit_sentence(bench), size=8.1, width=108, line_gap=0.020)
        add_image(ax, os.path.join(PLOTS, "dashboard_snapshot.png"), 0.055, 0.40, 0.89, 0.18, "Figure 6. Dashboard overview collage")
        add_image(ax, os.path.join(PLOTS, "model_benchmark_quality.png"), 0.055, 0.12, 0.42, 0.20, "Figure 7. Judge quality scores")
        add_image(ax, os.path.join(PLOTS, "model_benchmark_efficiency.png"), 0.525, 0.12, 0.42, 0.20, "Figure 8. Latency and verbosity")
        save_page(pdf, fig)

        fig, ax = new_page("5. Discussion, Limitations and References", 6)
        y = add_text(ax, 0.055, 0.90, "Main interpretation", size=10.5, weight="bold", width=95)
        y = add_text(ax, 0.055, y, "The pipeline still shows that Pakistan's 2017 NHDR is focused on converting a large youth population into a human development advantage. Education and employment dominate the report language, and the qualitative outputs broadly reflect that emphasis. After the clean rerun, the strongest evidence comes from thematic counts, chapter summaries and regional comparison rather than from a consensus numeric extraction.", size=9.0, width=100)
        y = add_text(ax, 0.055, y - 0.01, "Quality of extraction", size=10.5, weight="bold", width=95)
        y = add_text(ax, 0.055, y, "The strongest outputs in the clean rerun are the qualitative summaries and theme counts. Structured indicator extraction remains fragile: llama3.2 returns an implausible mean years of schooling value of 62.2, qwen2.5:3b produces partial but questionable indicator values such as HDI rank 2, and phi3:mini leaves most indicator fields null. That weakness is still informative, because it shows exactly where small local models struggle on table-heavy development reports.", size=9.0, width=100)
        y = add_text(ax, 0.055, y - 0.01, "The judge model mattered in practice here: it explicitly flagged one unsupported Commonwealth-ranking claim in llama3.2's key results, and that claim has been removed rather than repeated as a report fact.", size=9.0, width=100)
        y = add_text(ax, 0.055, y - 0.01, "Limitations and improvements", size=10.5, weight="bold", width=95)
        y = add_text(ax, 0.055, y, "The current evaluation uses LLM-as-a-judge scoring on representative key-result outputs, so a stronger version would evaluate every JSON field against exact source snippets. Further improvements would include table-specific extraction, page-number citations for each indicator, and repeated runs to measure model stability.", size=9.0, width=100)
        y = add_text(ax, 0.055, y - 0.01, "References", size=10.5, weight="bold", width=95)
        refs = (
            "United Nations Development Programme Pakistan. (2017). Pakistan National Human Development Report: Unleashing the Potential of a Young Pakistan. UNDP.\n"
            "Ollama. Local model runtime used for llama3.2, qwen2.5:3b, phi3:mini and nomic-embed-text.\n"
            "McKinney, W. (2010). Data structures for statistical computing in Python. Proceedings of SciPy.\n"
            "Plotly Technologies Inc. Plotly Python graphing library.\n"
            "Streamlit. Open-source Python framework for interactive data apps."
        )
        add_text(ax, 0.055, y, refs, size=8.5, width=108, line_gap=0.022)
        ax.text(0.055, 0.08, "Code and figures are available in the submitted repository and results/plots directory.", fontsize=8.5, color=MUTED)
        save_page(pdf, fig)

    print(OUT_PATH)


if __name__ == "__main__":
    main()
