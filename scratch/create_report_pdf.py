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
BABY_BLUE = "#dbeafe"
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
        ax.text(x, y + h + 0.025, title, ha="left", va="bottom", fontsize=9.2, fontweight="bold", color=INK)
    if not os.path.exists(path):
        ax.text(x, y + h / 2, f"Missing figure:\n{os.path.basename(path)}", ha="left", va="center", fontsize=8, color="red")
        return
    img = Image.open(path)
    ax.imshow(img, extent=(x, x + w, y, y + h), aspect="auto")
    ax.add_patch(plt.Rectangle((x, y), w, h, fill=False, edgecolor=LINE, linewidth=0.8))


def add_table(ax, rows, x, y, w, row_h=0.033, col_w=(0.42, 0.58), size=8.4):
    for i, (left, right) in enumerate(rows):
        yy = y - i * row_h
        bg = LIGHT_BLUE if i == 0 else ("#ffffff" if i % 2 else "#f8fbff")
        ax.add_patch(plt.Rectangle((x, yy - row_h + 0.003), w, row_h, color=bg, ec=LINE, lw=0.5))
        ax.text(x + 0.01, yy - 0.009, left, ha="left", va="top", fontsize=size, color=INK, fontweight="bold" if i == 0 else "normal")
        ax.text(x + w * col_w[0] + 0.01, yy - 0.009, right, ha="left", va="top", fontsize=size, color=INK)


def new_page(pdf, heading, page_no):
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
        key_points = primary["key_results"].replace("- ", "• ")
        y = add_text(ax, 0.055, y, "Key extracted results", size=11, weight="bold", width=90, line_gap=0.03)
        y = add_text(ax, 0.075, y, key_points, size=9.2, width=88, line_gap=0.026)
        y -= 0.015
        rows = [
            ("Component", "Implementation"),
            ("PDF parsing", "pypdf extraction, cleaning, line-break normalisation"),
            ("Chunking", "800 character sliding windows with 150 character overlap"),
            ("Retrieval", "Local vector store using nomic-embed-text embeddings"),
            ("LLMs compared", "llama3.2, qwen2.5:3b and phi3:mini"),
            ("Evaluation", "LLM-as-a-judge scoring for faithfulness and relevance"),
            ("Dashboard", "Streamlit workbench with theme, indicator, youth and model-audit pages"),
        ]
        add_table(ax, rows, 0.055, y, 0.89, row_h=0.04, size=8.5)
        ax.text(0.055, 0.075, "Repository: https://github.com/thihansas/Local_llm_comparison", fontsize=8.5, color=BLUE)
        save_page(pdf, fig)

        fig, ax = new_page(pdf, "1. Method and Prompt Design", 2)
        y = 0.90
        y = add_text(
            ax,
            0.055,
            y,
            "The PDF pipeline separates the problem into reproducible steps: load the report, clean text, segment the document, build a vector index, retrieve relevant chunks and then call local LLMs with task-specific prompts. "
            "This design was chosen because the report is long, contains tables and narrative sections, and cannot be handled reliably as one prompt on a local model.",
            size=9.2,
            width=96,
        )
        y -= 0.01
        prompt_rows = [
            ("Task", "Optimised prompt pattern used"),
            ("Executive summary", "Act as a UN development analyst. Use only verified retrieved context. Return 4-5 concise bullet findings."),
            ("Chapter summaries", "Act as a strict technical writer. Summarise each chapter in fewer than 100 words with no intro or outro."),
            ("Strengths/challenges", "Return strict JSON with 5-8 strengths and 5-8 challenges, grounded in retrieved text."),
            ("Numerical indicators", "Return strict JSON for HDI, rank, life expectancy, schooling, GNI and population; use null if absent."),
            ("Time trends", "Return strict JSON records: year, value and indicator_name for values that can be plotted over time."),
            ("Judge prompt", "Score faithfulness and relevance from 1-5 against ground-truth context; return JSON with justification."),
        ]
        add_table(ax, prompt_rows, 0.055, y, 0.89, row_h=0.056, size=7.8)
        y = 0.47
        y = add_text(ax, 0.055, y, "Why these prompts were used", size=10.5, weight="bold", width=95)
        y = add_text(
            ax,
            0.055,
            y,
            "The prompts use role setting, context restriction and explicit output schemas. The context restriction reduces hallucination, while JSON schemas make the outputs machine-readable for plotting. "
            "Temperature is kept low for extraction tasks because numeric indicators and evaluation scores need consistency more than creativity.",
            size=9.0,
            width=96,
        )
        y -= 0.015
        y = add_text(ax, 0.055, y, "Chapter summaries produced", size=10.5, weight="bold", width=95)
        chapters = primary["chapter_summaries"]
        chapter_text = " ".join([f"Ch. {k}: {v}" for k, v in chapters.items()])
        add_text(ax, 0.055, y, chapter_text, size=8.2, width=112, line_gap=0.020)
        save_page(pdf, fig)

        fig, ax = new_page(pdf, "2. Thematic Extraction and Qualitative Findings", 3)
        counts = summary["theme_counts"]
        total = sum(counts.values())
        ordered = sorted(counts.items(), key=lambda item: item[1], reverse=True)
        theme_text = ", ".join([f"{k}: {v}" for k, v in ordered])
        y = 0.90
        y = add_text(
            ax,
            0.055,
            y,
            f"The seven required themes were counted using deterministic regular-expression stems so that the visualisation is reproducible. "
            f"The strongest themes were {ordered[0][0]} and {ordered[1][0]}. Counts were: {theme_text}. Total theme mentions counted: {total}.",
            size=9.0,
            width=98,
        )
        add_image(ax, os.path.join(PLOTS, "theme_frequencies.png"), 0.055, 0.47, 0.42, 0.30, "Figure 1. Theme frequency distribution")
        add_image(ax, os.path.join(PLOTS, "theme_timeline.png"), 0.525, 0.47, 0.42, 0.30, "Figure 2. Theme positions by PDF page")
        y = 0.41
        strengths = "; ".join(primary["strengths_challenges"]["strengths"])
        challenges = "; ".join(primary["strengths_challenges"]["challenges"])
        y = add_text(ax, 0.055, y, "Strengths extracted", size=10, weight="bold", width=90)
        y = add_text(ax, 0.055, y, strengths, size=8.4, width=105, line_gap=0.020)
        y -= 0.008
        y = add_text(ax, 0.055, y, "Challenges extracted", size=10, weight="bold", width=90)
        y = add_text(ax, 0.055, y, challenges, size=8.4, width=105, line_gap=0.020)
        y -= 0.008
        add_text(
            ax,
            0.055,
            y,
            "Interpretation: the report is dominated by education and employment language, which fits its argument that Pakistan's youth dividend depends on capability building and access to decent work. "
            "Gender also appears strongly, reflecting the report's concern that young women face greater barriers to employment and public engagement.",
            size=8.7,
            width=103,
        )
        save_page(pdf, fig)

        fig, ax = new_page(pdf, "3. Structured Indicators and Trends", 4)
        y = 0.90
        indicators = primary["numerical_indicators"]
        ind_rows = [
            ("Indicator", "Extracted value"),
            ("HDI value", str(indicators["hdi_value"])),
            ("HDI rank", str(indicators["hdi_rank"])),
            ("Expected years of schooling", str(indicators["expected_schooling"])),
            ("Mean years of schooling", str(indicators["mean_schooling"])),
            ("Population", f"{indicators['population']} million"),
            ("Life expectancy / GNI", "null where not confidently extracted from context"),
        ]
        add_table(ax, ind_rows, 0.055, y, 0.40, row_h=0.043, size=8.0)
        add_image(ax, os.path.join(PLOTS, "development_radar_profile.png"), 0.52, 0.59, 0.36, 0.28, "Figure 3. Normalised development radar")
        add_image(ax, os.path.join(PLOTS, "hdi_historical_trend.png"), 0.055, 0.22, 0.42, 0.29, "Figure 4. HDI trend over time")
        add_image(ax, os.path.join(PLOTS, "regional_hdi_2015.png"), 0.525, 0.22, 0.42, 0.29, "Figure 5. Regional HDI comparison")
        add_text(
            ax,
            0.055,
            0.16,
            "Interpretation: Pakistan's HDI series rises from 0.547 in 2004 to 0.681 in 2015, but regional HDI variation is substantial. "
            "The regional plot shows that national averages hide large gaps, especially between Punjab and FATA. This matters because the youth dividend cannot be assessed only at national level.",
            size=8.6,
            width=106,
        )
        save_page(pdf, fig)

        fig, ax = new_page(pdf, "4. Dashboard and Cross-LLM Evaluation", 5)
        y = 0.90
        y = add_text(
            ax,
            0.055,
            y,
            "The Streamlit dashboard is organised as a workbench rather than a static report. It includes pages for report snapshot, theme evidence, indicator lab, youth dividend and model audit. "
            "This design lets the user switch between one model's outputs and cross-model comparison views.",
            size=9.0,
            width=96,
        )
        add_image(ax, os.path.join(PLOTS, "model_benchmark_quality.png"), 0.055, 0.51, 0.42, 0.28, "Figure 6. Judge quality scores")
        add_image(ax, os.path.join(PLOTS, "model_benchmark_efficiency.png"), 0.525, 0.51, 0.42, 0.28, "Figure 7. Latency and verbosity")
        add_image(ax, os.path.join(PLOTS, "indicator_comparison.png"), 0.055, 0.18, 0.42, 0.25, "Figure 8. Indicator extraction comparison")
        add_image(ax, os.path.join(PLOTS, "youth_empowerment_levers.png"), 0.525, 0.18, 0.42, 0.25, "Figure 9. Youth empowerment signals")
        eval_rows = [("Model", "Faithfulness / Relevance / Latency / Verbosity")]
        for model, data in bench.items():
            eval_rows.append(
                (
                    model,
                    f"{data['faithfulness']} / {data['relevance']} / {data['total_latency']} sec / {data['verbosity']} words",
                )
            )
        add_table(ax, eval_rows, 0.055, 0.13, 0.89, row_h=0.032, size=7.7)
        save_page(pdf, fig)

        fig, ax = new_page(pdf, "5. Discussion, Limitations and References", 6)
        y = 0.90
        y = add_text(ax, 0.055, y, "Main interpretation", size=10.5, weight="bold", width=95)
        y = add_text(
            ax,
            0.055,
            y,
            "The pipeline shows that Pakistan's 2017 NHDR is strongly focused on converting a large youth population into a human development advantage. "
            "Education and employment dominate the theme counts and are also reflected in the qualitative outputs. The structured indicators show medium human development in the report's 2015 dataset, while the regional HDI view shows uneven development across provinces and regions.",
            size=9.0,
            width=100,
        )
        y -= 0.01
        y = add_text(ax, 0.055, y, "Quality of extraction", size=10.5, weight="bold", width=95)
        y = add_text(
            ax,
            0.055,
            y,
            "The strongest outputs are the qualitative summaries, theme counts and HDI/time-series indicators. Some fields, such as GNI per capita and life expectancy, are set to null where the retrieved context did not provide a sufficiently reliable value. "
            "This is preferable to forcing unsupported numbers because the assignment requires factual alignment with the source text.",
            size=9.0,
            width=100,
        )
        y -= 0.01
        y = add_text(ax, 0.055, y, "Limitations and improvements", size=10.5, weight="bold", width=95)
        y = add_text(
            ax,
            0.055,
            y,
            "The current evaluation uses LLM-as-a-judge scoring on representative key-result outputs, so a stronger version would evaluate every JSON field against exact source snippets. "
            "Further improvements would include table-specific extraction, page-number citations for each indicator, and repeated runs to measure model stability.",
            size=9.0,
            width=100,
        )
        y -= 0.01
        y = add_text(ax, 0.055, y, "References", size=10.5, weight="bold", width=95)
        refs = (
            "United Nations Development Programme Pakistan. (2017). Pakistan National Human Development Report: Unleashing the Potential of a Young Pakistan. "
            "UNDP.\n"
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
