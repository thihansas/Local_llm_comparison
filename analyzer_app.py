import json
import os

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from project_config import EMBEDDING_MODEL, MODELS, REPORT_FOCUS


st.set_page_config(
    page_title="Young Pakistan LLM Workbench",
    page_icon="PK",
    layout="wide",
    initial_sidebar_state="expanded",
)


PALETTE = {
    "ink": "#102033",
    "muted": "#475569",
    "green": "#0f766e",
    "gold": "#9a6a16",
    "red": "#b42318",
    "blue": "#2563eb",
    "sky": "#38bdf8",
    "baby": "#dbeafe",
    "mist": "#eff6ff",
    "purple": "#6d5bd0",
    "panel": "#ffffff",
    "soft": "#f8fbff",
    "line": "#b9d8ff",
}

CHART_COLORS = ["#2563eb", "#38bdf8", "#0ea5e9", "#60a5fa", "#93c5fd", "#1e40af", "#0f766e"]
REPORT_FACTS = {
    "under_30_share": 64.0,
    "youth_15_29_millions": 54.0,
    "national_hdi_2015": 0.681,
    "regional_hdi_2015": [
        {"Region": "Punjab", "HDI": 0.732},
        {"Region": "Pakistan", "HDI": 0.681},
        {"Region": "Sindh", "HDI": 0.640},
        {"Region": "Khyber Pakhtunkhwa", "HDI": 0.628},
        {"Region": "Balochistan", "HDI": 0.421},
        {"Region": "FATA", "HDI": 0.216},
    ],
}


st.markdown(
    f"""
    <style>
        html, body, [class*="css"] {{
            color: {PALETTE["ink"]} !important;
        }}
        .stApp {{
            background: #ffffff !important;
            color: {PALETTE["ink"]} !important;
        }}
        .block-container {{
            padding-top: 1.6rem;
            padding-bottom: 2.5rem;
        }}
        [data-testid="stSidebar"] {{
            background: linear-gradient(180deg, #f8fbff 0%, #eff6ff 100%) !important;
            border-right: 1px solid {PALETTE["line"]};
        }}
        [data-testid="stSidebar"] * {{
            color: {PALETTE["ink"]} !important;
        }}
        h1, h2, h3, h4, h5, h6, p, li, label, span {{
            color: {PALETTE["ink"]} !important;
        }}
        div[data-testid="stMarkdownContainer"] {{
            color: {PALETTE["ink"]} !important;
        }}
        div[data-testid="stCaptionContainer"] {{
            color: {PALETTE["muted"]} !important;
        }}
        div[data-baseweb="select"], div[data-baseweb="select"] * {{
            background-color: #ffffff !important;
            color: {PALETTE["ink"]} !important;
        }}
        div[data-baseweb="popover"], div[data-baseweb="popover"] * {{
            background-color: #ffffff !important;
            color: {PALETTE["ink"]} !important;
        }}
        div[role="radiogroup"] label, div[role="radiogroup"] label * {{
            color: {PALETTE["ink"]} !important;
        }}
        input, textarea, select {{
            background-color: #ffffff !important;
            color: {PALETTE["ink"]} !important;
            border-color: {PALETTE["line"]} !important;
        }}
        .workbench-title {{
            color: #12365f !important;
            font-size: 2.15rem;
            font-weight: 760;
            margin-bottom: 0.15rem;
        }}
        .workbench-subtitle {{
            color: {PALETTE["muted"]} !important;
            font-size: 1rem;
            margin-bottom: 1.25rem;
        }}
        .report-banner {{
            background: linear-gradient(90deg, #ffffff 0%, #eff6ff 100%);
            border: 1px solid {PALETTE["line"]};
            border-left: 6px solid {PALETTE["blue"]};
            border-radius: 7px;
            padding: 0.85rem 1rem;
            margin: 0.4rem 0 1.15rem 0;
            color: {PALETTE["ink"]} !important;
        }}
        .kpi {{
            background: linear-gradient(180deg, #ffffff 0%, #f8fbff 100%);
            border: 1.5px solid {PALETTE["line"]};
            border-radius: 7px;
            padding: 0.8rem 0.9rem;
            min-height: 5.5rem;
            color: {PALETTE["ink"]} !important;
            box-shadow: 0 3px 10px rgba(37, 99, 235, 0.08);
        }}
        .kpi-label {{
            color: {PALETTE["muted"]} !important;
            font-size: 0.8rem;
            text-transform: uppercase;
            letter-spacing: 0.03rem;
        }}
        .kpi-value {{
            color: #1d4ed8 !important;
            font-size: 1.45rem;
            font-weight: 760;
            margin-top: 0.15rem;
        }}
        .note-box {{
            background: #eff6ff;
            border: 1.5px solid #93c5fd;
            border-radius: 7px;
            padding: 0.8rem 0.95rem;
            color: {PALETTE["ink"]} !important;
        }}
        .good-item {{
            background: #f0f9ff;
            border: 1px solid #bae6fd;
            border-left: 5px solid #0284c7;
            padding: 0.55rem 0.75rem;
            margin-bottom: 0.45rem;
            border-radius: 5px;
            color: {PALETTE["ink"]} !important;
        }}
        .risk-item {{
            background: #eff6ff;
            border: 1px solid #bfdbfe;
            border-left: 5px solid #2563eb;
            padding: 0.55rem 0.75rem;
            margin-bottom: 0.45rem;
            border-radius: 5px;
            color: {PALETTE["ink"]} !important;
        }}
        div[data-testid="stExpander"] {{
            background: #ffffff;
            border: 1px solid {PALETTE["line"]};
            border-radius: 7px;
        }}
        div[data-testid="stExpander"]:hover {{
            border-color: #60a5fa;
        }}
        div[data-testid="stExpander"] * {{
            color: {PALETTE["ink"]} !important;
        }}
        .stDataFrame, .stDataFrame * {{
            color: {PALETTE["ink"]} !important;
        }}
        [data-testid="stTable"] * {{
            color: {PALETTE["ink"]} !important;
        }}
        [data-testid="stMetric"], [data-testid="stMetric"] * {{
            color: {PALETTE["ink"]} !important;
            background: #ffffff !important;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_cached_results():
    summary_path = os.path.join("results", "summary.json")
    if not os.path.exists(summary_path):
        return None

    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    benchmarks = {}
    for model in summary.get("models_tested", []):
        safe_name = model.replace(":", "_").replace(".", "_")
        model_path = os.path.join("results", f"{safe_name}_results.json")
        if os.path.exists(model_path):
            with open(model_path, "r", encoding="utf-8") as f:
                benchmarks[model] = json.load(f)

    return summary, benchmarks


def plot_style(fig, height=420):
    fig.update_layout(
        height=height,
        margin=dict(l=20, r=20, t=60, b=35),
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(color=PALETTE["ink"], size=13),
        title_font=dict(color=PALETTE["ink"], size=18),
        hoverlabel=dict(bgcolor="white", font_color=PALETTE["ink"], bordercolor=PALETTE["line"]),
        legend=dict(font=dict(color=PALETTE["ink"])),
        xaxis=dict(
            title_font=dict(color=PALETTE["ink"]),
            tickfont=dict(color=PALETTE["ink"]),
            gridcolor="#e5e7eb",
            zerolinecolor="#cbd5e1",
        ),
        yaxis=dict(
            title_font=dict(color=PALETTE["ink"]),
            tickfont=dict(color=PALETTE["ink"]),
            gridcolor="#e5e7eb",
            zerolinecolor="#cbd5e1",
        ),
        coloraxis_colorbar=dict(
            title_font=dict(color=PALETTE["ink"]),
            tickfont=dict(color=PALETTE["ink"]),
        ),
    )
    return fig


def safe_indicator(indicators, key, fallback):
    value = indicators.get(key)
    return fallback if value is None else value


def coerce_number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def plausible_indicator(indicators, key, minimum, maximum):
    value = coerce_number(indicators.get(key))
    if value is None or value < minimum or value > maximum:
        return None
    return value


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


def best_trend_frame(benchmarks, models):
    best_model = None
    best_df = pd.DataFrame()
    best_count = -1
    for model in models:
        rows = benchmarks.get(model, {}).get("demographic_trends", {}).get("trends", [])
        if not rows:
            continue
        df = pd.DataFrame(rows)
        if df.empty or "year" not in df or "value" not in df:
            continue
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
        hdi_mask = df.get("indicator_name", pd.Series(dtype=str)).astype(str).str.contains("hdi", case=False, na=False)
        if hdi_mask.any():
            df = df[hdi_mask]
        df = df[df["value"].between(0, 1.2, inclusive="both")]
        if len(df) > best_count:
            best_model = model
            best_df = df.sort_values("year")
            best_count = len(df)
    return best_model, best_df


def extraction_health_rows(models, benchmarks):
    rows = []
    for model in models:
        result = benchmarks.get(model, {})
        indicators = result.get("numerical_indicators", {})
        plausible_count = sum(
            plausible_indicator(indicators, key, low, high) is not None
            for key, low, high in [
                ("hdi_value", 0, 1),
                ("expected_schooling", 0, 20),
                ("mean_schooling", 0, 15),
                ("population", 0, 400),
            ]
        )
        trends = result.get("demographic_trends", {}).get("trends", [])
        valid_trends = sum(
            coerce_number(item.get("value")) is not None and 0 <= float(item.get("value")) <= 1.2
            for item in trends
        )
        rows.append(
            {
                "Model": model,
                "Indicator fields with plausible values": plausible_count,
                "Valid HDI-like trend points": valid_trends,
                "Strengths extracted": len(result.get("strengths_challenges", {}).get("strengths", [])),
                "Challenges extracted": len(result.get("strengths_challenges", {}).get("challenges", [])),
            }
        )
    return pd.DataFrame(rows)


def model_indicator_frame(models, bench_summary):
    rows = []
    for model in models:
        indicators = bench_summary.get(model, {}).get("indicators", {})
        rows.append(
            {
                "Model": model,
                "HDI": indicators.get("hdi_value"),
                "Rank": indicators.get("hdi_rank"),
                "Life expectancy": indicators.get("life_expectancy"),
                "Expected schooling": indicators.get("expected_schooling"),
                "Mean schooling": indicators.get("mean_schooling"),
                "GNI per capita": indicators.get("gni_per_capita"),
                "Population (M)": indicators.get("population"),
            }
        )
    return pd.DataFrame(rows)


data = load_cached_results()

st.markdown('<div class="workbench-title">Young Pakistan LLM Workbench</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="workbench-subtitle">A PDF-to-insight pipeline for Pakistan NHDR 2017, designed around the youth dividend question.</div>',
    unsafe_allow_html=True,
)

if data is None:
    st.info("No result files were found. Run `python pipeline.py` with Ollama available first.")
    st.stop()

summary, benchmarks = data
bench_summary = summary.get("benchmark_summary", {})

st.sidebar.markdown("## Navigation")
page = st.sidebar.radio(
    "Choose a workspace page",
    [
        "1. Report Snapshot",
        "2. Theme Evidence",
        "3. Indicator Lab",
        "4. Youth Dividend",
        "5. Model Audit",
    ],
    label_visibility="collapsed",
)

st.sidebar.markdown("---")
st.sidebar.markdown("## Model View")
selected_models = st.sidebar.multiselect("Compare models", MODELS, default=MODELS)
available_models = [m for m in selected_models if m in benchmarks] or list(benchmarks.keys())
primary_model = st.sidebar.selectbox("Read outputs from", available_models)

st.sidebar.markdown("---")
st.sidebar.markdown("## Pipeline")
st.sidebar.caption(f"Embeddings: `{EMBEDDING_MODEL}`")
st.sidebar.caption("Outputs: `results/*.json`")
st.sidebar.caption("Plots: `results/plots/`")

st.markdown(
    f"""
    <div class="report-banner">
        <b>{summary.get("report_title")}</b><br>
        {summary.get("country")} | {summary.get("year")} | {summary.get("report_focus", REPORT_FOCUS)}
    </div>
    """,
    unsafe_allow_html=True,
)

kpi_cols = st.columns(4)
kpis = [
    ("Under age 30", f"{REPORT_FACTS['under_30_share']:.0f}%"),
    ("Youth aged 15-29", f"{REPORT_FACTS['youth_15_29_millions']:.0f}M"),
    ("Report HDI 2015", f"{REPORT_FACTS['national_hdi_2015']:.3f}"),
    ("Theme records", f"{len(summary.get('theme_by_page', [])):,}"),
]
for col, (label, value) in zip(kpi_cols, kpis):
    with col:
        st.markdown(
            f'<div class="kpi"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div></div>',
            unsafe_allow_html=True,
        )

st.write("")

if page == "1. Report Snapshot":
    left, right = st.columns([1.35, 1])

    with left:
        st.subheader("What the selected model extracted")
        st.caption(f"Current model: {primary_model}")
        key_lines = cleaned_key_result_lines(benchmarks[primary_model])
        if key_lines:
            for line in key_lines:
                st.markdown(f"- {line}")
        else:
            st.write("No cleaned key result text found.")

        st.markdown("#### Chapter notes")
        chapter_summaries = benchmarks[primary_model].get("chapter_summaries", {})
        if chapter_summaries:
            for chapter, text in sorted(chapter_summaries.items(), key=lambda item: int(item[0])):
                with st.expander(f"Chapter {chapter}", expanded=chapter in {"1", "2"}):
                    st.write(text)
        else:
            st.warning("No chapter summaries are available for this model.")

    with right:
        st.subheader("How this pipeline is organised")
        st.markdown(
            """
            1. Extract text from the Pakistan NHDR PDF.
            2. Clean text and split it into retrieval chunks.
            3. Ask local LLMs for summaries, JSON indicators and qualitative findings.
            4. Use a different model as the quality judge.
            5. Save JSON outputs and dashboard plots.
            """
        )
        st.markdown(
            """
            <div class="note-box">
            Outputs shown here are loaded from the current JSON files in `results/`. Report-fact cards use stable Pakistan NHDR values, while model panels show the actual clean rerun outputs, including weak or inconsistent extractions.
            </div>
            """,
            unsafe_allow_html=True,
        )

elif page == "2. Theme Evidence":
    st.subheader("Theme evidence extracted from the PDF text")
    counts = summary.get("theme_counts", {})
    df_counts = pd.DataFrame(list(counts.items()), columns=["Theme", "Occurrences"])
    df_counts["Theme"] = df_counts["Theme"].str.capitalize()
    df_counts = df_counts.sort_values("Occurrences", ascending=False)

    top_theme = df_counts.iloc[0]["Theme"] if not df_counts.empty else "N/A"
    st.markdown(f"Most frequent theme in this run: **{top_theme}**")

    chart_col, table_col = st.columns([1.5, 0.8])
    with chart_col:
        fig = px.bar(
            df_counts,
            x="Theme",
            y="Occurrences",
            color="Theme",
            color_discrete_sequence=CHART_COLORS,
            title="Theme count fingerprint",
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(plot_style(fig), use_container_width=True)

    with table_col:
        st.dataframe(df_counts, hide_index=True, use_container_width=True)

    st.markdown("#### Where themes appear in the report")
    theme_by_page = summary.get("theme_by_page", [])
    if theme_by_page:
        df_pages = pd.DataFrame(theme_by_page)
        df_pages["Theme"] = df_pages["theme"].str.capitalize()
        fig = px.density_heatmap(
            df_pages,
            x="page",
            y="Theme",
            nbinsx=45,
            color_continuous_scale="Blues",
            title="Theme density by PDF page",
        )
        st.plotly_chart(plot_style(fig, height=470), use_container_width=True)
    else:
        st.info("Page-level theme records are not available. Run the pipeline to generate them.")

    st.markdown("#### Qualitative balance")
    qualitative = benchmarks[primary_model].get("strengths_challenges", {"strengths": [], "challenges": []})
    good_col, risk_col = st.columns(2)
    with good_col:
        st.markdown("##### Strengths")
        for item in qualitative.get("strengths", []):
            st.markdown(f'<div class="good-item">{item}</div>', unsafe_allow_html=True)
    with risk_col:
        st.markdown("##### Challenges")
        for item in qualitative.get("challenges", []):
            st.markdown(f'<div class="risk-item">{item}</div>', unsafe_allow_html=True)
    st.caption("These lists are shown exactly as the selected model produced them in the latest rerun.")

elif page == "3. Indicator Lab":
    st.subheader("Structured indicator extraction")
    df_ind = model_indicator_frame(available_models, bench_summary)
    st.dataframe(df_ind, hide_index=True, use_container_width=True)

    primary_ind = bench_summary.get(primary_model, {}).get("indicators", {})
    radar_hdi = plausible_indicator(primary_ind, "hdi_value", 0, 1)
    radar_expected = plausible_indicator(primary_ind, "expected_schooling", 0, 20)
    radar_mean = plausible_indicator(primary_ind, "mean_schooling", 0, 15)
    radar_population = plausible_indicator(primary_ind, "population", 0, 400)
    radar_labels = ["HDI", "Expected schooling", "Mean schooling", "Population scale", "Regional equity"]
    radar_values = [
        radar_hdi or 0,
        (radar_expected / 20) if radar_expected is not None else 0,
        (radar_mean / 15) if radar_mean is not None else 0,
        min((radar_population / 250), 1) if radar_population is not None else 0,
        REPORT_FACTS["regional_hdi_2015"][-1]["HDI"] / REPORT_FACTS["regional_hdi_2015"][0]["HDI"],
    ]
    missing_fields = [
        label
        for label, value in [
            ("HDI", radar_hdi),
            ("Expected schooling", radar_expected),
            ("Mean schooling", radar_mean),
            ("Population", radar_population),
        ]
        if value is None
    ]

    col1, col2 = st.columns([1, 1])
    with col1:
        fig = go.Figure()
        fig.add_trace(go.Scatterpolar(r=radar_values, theta=radar_labels, fill="toself", line_color=PALETTE["blue"]))
        fig.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
            title=f"Development profile assembled from {primary_model}",
            showlegend=False,
        )
        st.plotly_chart(plot_style(fig), use_container_width=True)
        if missing_fields:
            st.caption(f"Radar zeros mark missing or implausible extracted values for: {', '.join(missing_fields)}.")

    with col2:
        indicator = st.selectbox(
            "Choose one indicator to compare",
            ["HDI", "Expected schooling", "Mean schooling", "Population (M)"],
        )
        compare = df_ind[["Model", indicator]].copy()
        compare[indicator] = pd.to_numeric(compare[indicator], errors="coerce")
        fig = px.line(compare, x="Model", y=indicator, markers=True, title=f"Model agreement check: {indicator}")
        fig.update_traces(line_color=PALETTE["sky"], marker_size=12, marker_color=PALETTE["blue"])
        st.plotly_chart(plot_style(fig), use_container_width=True)

    best_trend_model, df_trends = best_trend_frame(benchmarks, available_models)
    if not df_trends.empty:
        fig = px.area(
            df_trends,
            x="year",
            y="value",
            color="indicator_name",
            line_group="indicator_name",
            title=f"Most usable HDI-like trend series found: {best_trend_model}",
        )
        st.plotly_chart(plot_style(fig), use_container_width=True)
    else:
        st.info("No plausible HDI-like trend series was extracted in the current results.")

    st.markdown("#### Extraction health")
    st.dataframe(extraction_health_rows(available_models, benchmarks), hide_index=True, use_container_width=True)

elif page == "4. Youth Dividend":
    st.subheader("Pakistan youth dividend board")

    youth_share = pd.DataFrame(
        {
            "Group": ["Under age 15", "Youth aged 15-29", "Age 30 and above"],
            "Share": [35.0, 29.0, 36.0],
        }
    )
    hdi_regions = pd.DataFrame(REPORT_FACTS["regional_hdi_2015"]).sort_values("HDI")
    signals = pd.DataFrame(
        {
            "Signal": [
                "Education mentions",
                "Employment mentions",
                "Gender mentions",
                "Strengths extracted",
                "Challenges extracted",
            ],
            "Value": [
                summary.get("theme_counts", {}).get("education", 0),
                summary.get("theme_counts", {}).get("employment", 0),
                summary.get("theme_counts", {}).get("gender", 0),
                len(benchmarks[primary_model].get("strengths_challenges", {}).get("strengths", [])),
                len(benchmarks[primary_model].get("strengths_challenges", {}).get("challenges", [])),
            ],
            "Source": ["PDF themes", "PDF themes", "PDF themes", primary_model, primary_model],
        }
    )

    left, middle, right = st.columns([0.85, 1.1, 1])
    with left:
        fig = px.pie(
            youth_share,
            values="Share",
            names="Group",
            hole=0.55,
            color_discrete_sequence=["#2563eb", "#60a5fa", "#dbeafe"],
            title="Age structure snapshot",
        )
        fig.update_traces(textfont_color="#111827", textinfo="label+percent")
        st.plotly_chart(plot_style(fig), use_container_width=True)

    with middle:
        fig = px.bar(
            hdi_regions,
            x="HDI",
            y="Region",
            orientation="h",
            color="HDI",
            color_continuous_scale="Blues",
            range_color=[0.35, 0.75],
            title="Regional HDI ladder",
        )
        fig.update_layout(xaxis_range=[0, 0.85])
        st.plotly_chart(plot_style(fig), use_container_width=True)

    with right:
        fig = px.bar(
            signals,
            x="Signal",
            y="Value",
            color="Source",
            color_discrete_sequence=["#2563eb", "#38bdf8", "#93c5fd"],
            title="Current report and extraction signals",
        )
        fig.update_layout(xaxis_tickangle=-20)
        st.plotly_chart(plot_style(fig), use_container_width=True)

    st.markdown(
        """
        <div class="note-box">
        Reading for the report: Pakistan's youth dividend is still framed through education, employment and engagement, but the current model run is much stronger on narrative extraction than on stable numeric extraction.
        </div>
        """,
        unsafe_allow_html=True,
    )

elif page == "5. Model Audit":
    st.subheader("Cross-model behaviour and judge scores")

    eval_rows = []
    task_rows = []
    for model in available_models:
        metrics = bench_summary.get(model, {})
        result = benchmarks.get(model, {})
        model_metrics = result.get("metrics", {})
        eval_rows.append(
            {
                "Model": model,
                "Faithfulness": metrics.get("faithfulness"),
                "Relevance": metrics.get("relevance"),
                "Latency": metrics.get("total_latency"),
                "Verbosity": metrics.get("verbosity"),
                "Strengths": len(result.get("strengths_challenges", {}).get("strengths", [])),
                "Challenges": len(result.get("strengths_challenges", {}).get("challenges", [])),
            }
        )
        for label, key in [
            ("Key results", "key_results_latency"),
            ("Chapters", "chapter_summaries_latency"),
            ("Qualitative JSON", "strengths_challenges_latency"),
            ("Indicators JSON", "numerical_indicators_latency"),
            ("Trends JSON", "demographic_trends_latency"),
        ]:
            task_rows.append({"Model": model, "Task": label, "Seconds": model_metrics.get(key, 0)})

    df_eval = pd.DataFrame(eval_rows)
    df_tasks = pd.DataFrame(task_rows)

    col1, col2 = st.columns(2)
    with col1:
        fig = px.bar(
            df_eval.melt(id_vars="Model", value_vars=["Faithfulness", "Relevance"], var_name="Score type", value_name="Score"),
            x="Model",
            y="Score",
            color="Score type",
            barmode="group",
            color_discrete_sequence=["#2563eb", "#38bdf8"],
            title="Judge scores",
        )
        fig.update_layout(yaxis_range=[0, 5])
        st.plotly_chart(plot_style(fig), use_container_width=True)

    with col2:
        fig = px.scatter(
            df_eval,
            x="Latency",
            y="Verbosity",
            color="Model",
            size="Strengths",
            hover_data=["Challenges"],
            color_discrete_sequence=CHART_COLORS,
            title="Speed, length and extraction depth",
        )
        st.plotly_chart(plot_style(fig), use_container_width=True)

    fig = px.bar(
        df_tasks,
        x="Task",
        y="Seconds",
        color="Model",
        barmode="group",
        title="Latency by extraction step",
        color_discrete_sequence=CHART_COLORS,
    )
    fig.update_layout(xaxis_tickangle=-20)
    st.plotly_chart(plot_style(fig, height=450), use_container_width=True)

    st.markdown("#### Judge notes")
    for model in available_models:
        metrics = bench_summary.get(model, {})
        with st.expander(f"{model}"):
            st.write(metrics.get("justification", "No judge note available."))
    st.caption("Judge feedback is useful here because it explicitly caught unsupported claims in the raw model summaries.")
