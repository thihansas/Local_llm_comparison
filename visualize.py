#!/usr/bin/env python3
"""Static plot generator for the Pakistan NHDR 2017 assignment template."""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image, ImageDraw, ImageFont

REPORT_FACTS = {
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


def ensure_results():
    if os.path.exists("results/summary.json"):
        return
    raise FileNotFoundError("results/summary.json not found. Run `python pipeline.py` with Ollama available first.")


def load_data():
    with open("results/summary.json", "r", encoding="utf-8") as f:
        summary = json.load(f)

    benchmarks = {}
    for model in summary.get("models_tested", []):
        safe_name = model.replace(":", "_").replace(".", "_")
        path = os.path.join("results", f"{safe_name}_results.json")
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                benchmarks[model] = json.load(f)

    return summary, benchmarks


def savefig(path):
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")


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


def plot_theme_counts(summary, output_dir):
    counts = summary.get("theme_counts", {})
    df = pd.DataFrame(list(counts.items()), columns=["Theme", "Occurrences"]).sort_values("Occurrences")
    df["Theme"] = df["Theme"].str.capitalize()

    plt.figure(figsize=(10, 6))
    sns.barplot(data=df, x="Occurrences", y="Theme", palette="crest")
    plt.title("Thematic Frequency Count: Pakistan NHDR 2017")
    plt.xlabel("Word-stem occurrences")
    plt.ylabel("Theme")
    savefig(os.path.join(output_dir, "theme_frequencies.png"))


def plot_theme_timeline(summary, output_dir):
    rows = summary.get("theme_by_page", [])
    if not rows:
        return
    df = pd.DataFrame(rows)
    df["Theme"] = df["theme"].str.capitalize()

    plt.figure(figsize=(12, 6))
    sns.stripplot(data=df, x="page", y="Theme", hue="Theme", jitter=0.18, size=6, legend=False)
    plt.title("Theme Location Across PDF Pages")
    plt.xlabel("PDF page")
    plt.ylabel("Theme")
    savefig(os.path.join(output_dir, "theme_timeline.png"))


def plot_model_quality(summary, output_dir):
    records = []
    for model, metrics in summary.get("benchmark_summary", {}).items():
        records.extend(
            [
                {"Model": model, "Metric": "Faithfulness", "Score": metrics.get("faithfulness") or 0},
                {"Model": model, "Metric": "Relevance", "Score": metrics.get("relevance") or 0},
            ]
        )
    df = pd.DataFrame(records)

    plt.figure(figsize=(9, 6))
    sns.barplot(data=df, x="Model", y="Score", hue="Metric", palette=["#16824d", "#165f8f"])
    plt.ylim(0, 5)
    plt.title("Cross-LLM Quality Assessment")
    savefig(os.path.join(output_dir, "model_benchmark_quality.png"))


def plot_model_efficiency(summary, output_dir):
    records = [
        {
            "Model": model,
            "Latency": metrics.get("total_latency") or 0,
            "Verbosity": metrics.get("verbosity") or 0,
        }
        for model, metrics in summary.get("benchmark_summary", {}).items()
    ]
    df = pd.DataFrame(records)

    plt.figure(figsize=(9, 6))
    sns.scatterplot(data=df, x="Latency", y="Verbosity", hue="Model", s=240)
    for _, row in df.iterrows():
        plt.text(row["Latency"], row["Verbosity"], f"  {row['Model']}", va="center")
    plt.title("Latency vs Verbosity Trade-Off")
    plt.xlabel("Total inference latency (seconds)")
    plt.ylabel("Combined output word count")
    savefig(os.path.join(output_dir, "model_benchmark_efficiency.png"))


def plot_indicator_comparison(summary, output_dir):
    records = []
    for model, metrics in summary.get("benchmark_summary", {}).items():
        indicators = metrics.get("indicators", {})
        records.append(
            {
                "Model": model,
                "HDI": indicators.get("hdi_value"),
                "Expected schooling": indicators.get("expected_schooling"),
                "Mean schooling": indicators.get("mean_schooling"),
                "Population": indicators.get("population"),
            }
        )
    df = pd.DataFrame(records).melt(id_vars="Model", var_name="Indicator", value_name="Value")

    plt.figure(figsize=(11, 6))
    sns.barplot(data=df, x="Indicator", y="Value", hue="Model", palette="Set2")
    plt.title("Cross-LLM Numerical Indicator Extraction")
    plt.xticks(rotation=15, ha="right")
    savefig(os.path.join(output_dir, "indicator_comparison.png"))


def plot_radar(summary, output_dir):
    bench = summary.get("benchmark_summary", {})
    model = None
    best_score = -1
    for candidate, metrics in bench.items():
        indicators = metrics.get("indicators", {})
        score = sum(
            plausible_indicator(indicators, key, low, high) is not None
            for key, low, high in [
                ("hdi_value", 0, 1),
                ("expected_schooling", 0, 20),
                ("mean_schooling", 0, 15),
                ("population", 0, 400),
            ]
        )
        if score > best_score:
            model = candidate
            best_score = score
    if model is None:
        return
    ind = bench[model].get("indicators", {})
    hdi_value = plausible_indicator(ind, "hdi_value", 0, 1) or 0
    expected_schooling = plausible_indicator(ind, "expected_schooling", 0, 20)
    mean_schooling = plausible_indicator(ind, "mean_schooling", 0, 15)
    population = plausible_indicator(ind, "population", 0, 400)
    labels = ["HDI", "Expected schooling", "Mean schooling", "Population", "Regional equity"]
    values = [
        hdi_value,
        (expected_schooling / 20) if expected_schooling is not None else 0,
        (mean_schooling / 15) if mean_schooling is not None else 0,
        min((population / 250), 1) if population is not None else 0,
        REPORT_FACTS["regional_hdi_2015"][-1]["HDI"] / REPORT_FACTS["regional_hdi_2015"][0]["HDI"],
    ]
    labels = labels + labels[:1]
    values = values + values[:1]
    angles = np.linspace(0, 2 * np.pi, len(labels))

    plt.figure(figsize=(8, 8))
    ax = plt.subplot(111, polar=True)
    ax.plot(angles, values, linewidth=2.5, color="#165f8f")
    ax.fill(angles, values, color="#165f8f", alpha=0.25)
    ax.set_thetagrids(np.degrees(angles[:-1]), labels[:-1])
    ax.set_ylim(0, 1)
    plt.title(f"Normalized Development Profile: {summary.get('country')} ({model})")
    savefig(os.path.join(output_dir, "development_radar_profile.png"))


def plot_hdi_trend(benchmarks, output_dir):
    trends = pd.DataFrame()
    source_model = None
    best_count = -1
    for model, result in benchmarks.items():
        rows = result.get("demographic_trends", {}).get("trends", [])
        if not rows:
            continue
        df = pd.DataFrame(rows)
        if df.empty or "year" not in df or "value" not in df:
            continue
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
        if "indicator_name" in df:
            hdi_rows = df["indicator_name"].astype(str).str.contains("hdi", case=False, na=False)
            if hdi_rows.any():
                df = df[hdi_rows]
        df = df[df["value"].between(0, 1.2, inclusive="both")]
        if len(df) > best_count:
            trends = df
            source_model = model
            best_count = len(df)
    if trends.empty:
        print("No demographic trend values found in real model outputs; skipping hdi_historical_trend.png.")
        return

    df = trends.rename(columns={"year": "Year", "value": "HDI"}).sort_values("Year")
    plt.figure(figsize=(10, 6))
    sns.lineplot(data=df, x="Year", y="HDI", marker="o", linewidth=2.5, color="#165f8f")
    plt.title(f"Pakistan HDI Progression Extracted by {source_model}")
    plt.ylim(0.45, 0.75)
    savefig(os.path.join(output_dir, "hdi_historical_trend.png"))


def plot_youth_share(output_dir):
    df = pd.DataFrame(
        {
            "Group": ["Under age 15", "Youth aged 15-29", "Age 30 and above"],
            "Share": [35, 29, 36],
        }
    ).sort_values("Share")
    plt.figure(figsize=(9, 5))
    sns.barplot(data=df, x="Share", y="Group", palette="crest")
    plt.title("Pakistan Age Structure Snapshot")
    plt.xlabel("Share of population (%)")
    plt.ylabel("")
    savefig(os.path.join(output_dir, "youth_population_share.png"))


def plot_regional_hdi(output_dir):
    df = pd.DataFrame(REPORT_FACTS["regional_hdi_2015"]).sort_values("HDI")
    plt.figure(figsize=(9, 5))
    sns.barplot(data=df, x="HDI", y="Region", palette="Blues")
    plt.title("Regional HDI Values Reported for 2015")
    plt.xlim(0, 0.85)
    savefig(os.path.join(output_dir, "regional_hdi_2015.png"))


def plot_youth_levers(summary, benchmarks, output_dir):
    primary_model = next(iter(benchmarks), None)
    strengths = len(benchmarks.get(primary_model, {}).get("strengths_challenges", {}).get("strengths", []))
    challenges = len(benchmarks.get(primary_model, {}).get("strengths_challenges", {}).get("challenges", []))
    df = pd.DataFrame(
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
                strengths,
                challenges,
            ],
        }
    )
    plt.figure(figsize=(10, 5))
    sns.barplot(data=df, x="Signal", y="Value", palette="Set2")
    plt.title("Current Report and Extraction Signals")
    plt.xticks(rotation=15, ha="right")
    savefig(os.path.join(output_dir, "youth_empowerment_levers.png"))


def plot_dashboard_snapshot(output_dir):
    figure_names = [
        "theme_frequencies.png",
        "indicator_comparison.png",
        "model_benchmark_quality.png",
        "regional_hdi_2015.png",
    ]
    image_paths = [os.path.join(output_dir, name) for name in figure_names if os.path.exists(os.path.join(output_dir, name))]
    if len(image_paths) < 4:
        print("Not enough plots available to build dashboard_snapshot.png.")
        return

    tile_width = 720
    tile_height = 360
    header_height = 120
    canvas = Image.new("RGB", (tile_width * 2 + 60, header_height + tile_height * 2 + 60), "white")
    draw = ImageDraw.Draw(canvas)
    title_font = ImageFont.load_default()
    draw.rectangle((0, 0, canvas.width, header_height), fill="#eff6ff")
    draw.text((24, 24), "Young Pakistan LLM Workbench", fill="#102033", font=title_font)
    draw.text((24, 54), "Dashboard overview collage from current Streamlit panels", fill="#475569", font=title_font)

    for idx, path in enumerate(image_paths[:4]):
        image = Image.open(path).convert("RGB").resize((tile_width, tile_height))
        row = idx // 2
        col = idx % 2
        x = 20 + col * (tile_width + 20)
        y = header_height + 20 + row * (tile_height + 20)
        canvas.paste(image, (x, y))
        draw.rectangle((x, y, x + tile_width, y + tile_height), outline="#bfdbfe", width=2)

    canvas.save(os.path.join(output_dir, "dashboard_snapshot.png"))
    print(f"Saved {os.path.join(output_dir, 'dashboard_snapshot.png')}")


def main():
    sns.set_theme(style="whitegrid")
    ensure_results()
    summary, benchmarks = load_data()
    if not benchmarks:
        print("No benchmark JSON files found.", file=sys.stderr)

    output_dir = os.path.join("results", "plots")
    os.makedirs(output_dir, exist_ok=True)

    plot_theme_counts(summary, output_dir)
    plot_theme_timeline(summary, output_dir)
    plot_model_quality(summary, output_dir)
    plot_model_efficiency(summary, output_dir)
    plot_indicator_comparison(summary, output_dir)
    plot_radar(summary, output_dir)
    plot_hdi_trend(benchmarks, output_dir)
    plot_youth_share(output_dir)
    plot_regional_hdi(output_dir)
    plot_youth_levers(summary, benchmarks, output_dir)
    plot_dashboard_snapshot(output_dir)
    print("Static Pakistan report plots generated.")


if __name__ == "__main__":
    main()
