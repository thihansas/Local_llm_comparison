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
    model = next(iter(bench), None)
    if model is None:
        return
    ind = bench[model].get("indicators", {})
    labels = ["HDI", "Expected schooling", "Mean schooling", "Population", "Regional equity"]
    values = [
        ind.get("hdi_value") or 0.681,
        (ind.get("expected_schooling") or 9.4) / 20,
        (ind.get("mean_schooling") or 4.5) / 15,
        min((ind.get("population") or 189) / 250, 1),
        0.421 / 0.732,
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
    trends = []
    source_model = None
    for model, result in benchmarks.items():
        model_trends = result.get("demographic_trends", {}).get("trends", [])
        if model_trends:
            trends = model_trends
            source_model = model
            break
    if not trends:
        print("No demographic trend values found in real model outputs; skipping hdi_historical_trend.png.")
        return

    df = pd.DataFrame(trends).rename(columns={"year": "Year", "value": "HDI"})
    if "indicator_name" in df:
        hdi_rows = df["indicator_name"].str.contains("hdi", case=False, na=False)
        if hdi_rows.any():
            df = df[hdi_rows]
    if df.empty:
        print("Trend values exist, but none are HDI-like; skipping hdi_historical_trend.png.")
        return
    plt.figure(figsize=(10, 6))
    sns.lineplot(data=df, x="Year", y="HDI", marker="o", linewidth=2.5, color="#165f8f")
    plt.title(f"Pakistan HDI Progression Extracted by {source_model}")
    plt.ylim(0.5, 0.72)
    savefig(os.path.join(output_dir, "hdi_historical_trend.png"))


def plot_youth_share(output_dir):
    df = pd.DataFrame(
        {
            "Group": ["Under age 30", "Youth aged 15-29", "Rest of population"],
            "Share": [64, 29, 36],
        }
    ).sort_values("Share")
    plt.figure(figsize=(9, 5))
    sns.barplot(data=df, x="Share", y="Group", palette="crest")
    plt.title("Pakistan's Youth Bulge")
    plt.xlabel("Share of population (%)")
    plt.ylabel("")
    savefig(os.path.join(output_dir, "youth_population_share.png"))


def plot_regional_hdi(output_dir):
    df = pd.DataFrame(
        {
            "Region": ["Punjab", "Pakistan", "Sindh", "Khyber Pakhtunkhwa", "Balochistan", "FATA"],
            "HDI": [0.732, 0.681, 0.640, 0.628, 0.576, 0.421],
        }
    ).sort_values("HDI")
    plt.figure(figsize=(9, 5))
    sns.barplot(data=df, x="HDI", y="Region", palette="Blues")
    plt.title("Regional HDI Values Reported for 2015")
    plt.xlim(0, 0.85)
    savefig(os.path.join(output_dir, "regional_hdi_2015.png"))


def plot_youth_levers(output_dir):
    df = pd.DataFrame(
        {
            "Indicator": [
                "Expected schooling",
                "Mean schooling",
                "Female youth NEET",
                "Informal employment",
                "Youth consultations",
            ],
            "Value": [9.4, 4.5, 65, 73, 81],
        }
    )
    plt.figure(figsize=(10, 5))
    sns.barplot(data=df, x="Indicator", y="Value", palette="Set2")
    plt.title("Selected Education, Employment and Engagement Signals")
    plt.xticks(rotation=15, ha="right")
    savefig(os.path.join(output_dir, "youth_empowerment_levers.png"))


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
    plot_youth_levers(output_dir)
    print("Static Pakistan report plots generated.")


if __name__ == "__main__":
    main()
