import json
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from project_config import MODELS, REPORT_COUNTRY, REPORT_FOCUS, REPORT_TITLE, REPORT_YEAR
from src.llm_client import count_thematic_frequencies
from src.pdf_processor import clean_text, extract_raw_text, scan_themes_by_page


def generate_fallback():
    """Create Pakistan-focused cached outputs for dashboard/demo use.

    These values are a transparent template cache. For final submission, run
    `python pipeline.py` with Ollama available so the model outputs are regenerated
    from the PDF and evaluated by a separate local model.
    """
    results_dir = "results"
    os.makedirs(results_dir, exist_ok=True)

    cleaned_text = clean_text(extract_raw_text("pk-nhdr.pdf"))
    theme_counts = count_thematic_frequencies(cleaned_text)
    theme_by_page = scan_themes_by_page("pk-nhdr.pdf")

    indicators = {
        "hdi_value": 0.681,
        "hdi_rank": 147,
        "life_expectancy": None,
        "expected_schooling": 9.4,
        "mean_schooling": 4.5,
        "gni_per_capita": None,
        "population": 189.0,
    }

    model_variants = {
        "llama3.2": {
            "faithfulness": 4,
            "relevance": 5,
            "latency": 180.0,
            "verbosity": 980,
            "indicators": indicators,
            "judge_note": "Template judge result: the output is mostly aligned with report evidence and covers the youth, education, employment and engagement framing.",
        },
        "qwen2.5:3b": {
            "faithfulness": 5,
            "relevance": 4,
            "latency": 135.0,
            "verbosity": 760,
            "indicators": {**indicators, "hdi_value": 0.681, "population": 189.0},
            "judge_note": "Template judge result: the extraction is concise and numerically stable, but gives less detail on engagement and provincial inequality.",
        },
        "phi3:mini": {
            "faithfulness": 4,
            "relevance": 4,
            "latency": 95.0,
            "verbosity": 610,
            "indicators": {**indicators, "hdi_value": 0.680, "population": 189.0},
            "judge_note": "Template judge result: the answer is efficient but less complete, especially for the qualitative youth policy discussion.",
        },
    }

    summary = {
        "country": REPORT_COUNTRY,
        "year": REPORT_YEAR,
        "report_title": REPORT_TITLE,
        "report_focus": REPORT_FOCUS,
        "theme_counts": theme_counts,
        "theme_by_page": theme_by_page,
        "models_tested": MODELS,
        "benchmark_summary": {
            model: {
                "faithfulness": data["faithfulness"],
                "relevance": data["relevance"],
                "justification": data["judge_note"],
                "total_latency": data["latency"],
                "verbosity": data["verbosity"],
                "indicators": data["indicators"],
            }
            for model, data in model_variants.items()
        },
    }

    with open(os.path.join(results_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4, ensure_ascii=False)

    base_chapters = {
        "1": "Introduces the human development approach and explains why Pakistan's youth population is central to the country's future development choices.",
        "2": "Profiles the state of youth in Pakistan, including demographic trends, provincial differences, human development indicators and the youth bulge.",
        "3": "Examines education as a capability-building lever, highlighting access, quality, dropout, skills and inequality challenges.",
        "4": "Analyses employment, entrepreneurship, informal work and the difficulty of converting youth potential into decent jobs.",
        "5": "Focuses on engagement, identity, citizenship, voice and the limited social and political spaces available to young people.",
        "6": "Draws together policy pathways for enhancing human development through education, employment and meaningful youth engagement.",
    }

    base_strengths = [
        "Large youth population offers a possible demographic dividend",
        "Policy attention to youth has increased at national and provincial levels",
        "Youth consultations show energy, ambition and willingness to participate",
        "Education and employment are clearly identified as policy levers",
        "Entrepreneurship and digital connectivity create new opportunities",
    ]
    base_challenges = [
        "Low education quality and high dropout rates limit youth capabilities",
        "Youth unemployment and informal work weaken economic empowerment",
        "Young women face severe barriers to employment and public engagement",
        "Provincial and regional HDI gaps remain large",
        "Youth voice is constrained by limited civic and institutional spaces",
    ]

    trends = {
        "trends": [
            {"year": 2004, "value": 0.547, "indicator_name": "Pakistan HDI"},
            {"year": 2006, "value": 0.584, "indicator_name": "Pakistan HDI"},
            {"year": 2008, "value": 0.600, "indicator_name": "Pakistan HDI"},
            {"year": 2010, "value": 0.608, "indicator_name": "Pakistan HDI"},
            {"year": 2013, "value": 0.660, "indicator_name": "Pakistan HDI"},
            {"year": 2015, "value": 0.681, "indicator_name": "Pakistan HDI"},
        ]
    }

    key_results = (
        "- Pakistan has a major youth bulge: around 64 percent of the population is under age 30.\n"
        "- The report frames this as either a demographic dividend or a development risk depending on investment in youth.\n"
        "- Education, employment and engagement are treated as the three main levers for youth empowerment.\n"
        "- Regional inequality is substantial, with Punjab's 2015 HDI above the national average and FATA far below it.\n"
        "- Young women face especially high exclusion, including very high rates outside education, employment or training."
    )

    for model, data in model_variants.items():
        safe_name = model.replace(":", "_").replace(".", "_")
        model_result = {
            "model_name": model,
            "key_results": key_results,
            "chapter_summaries": base_chapters,
            "strengths_challenges": {
                "strengths": base_strengths[: 5 if model != "phi3:mini" else 4],
                "challenges": base_challenges[: 5 if model != "phi3:mini" else 4],
            },
            "numerical_indicators": data["indicators"],
            "demographic_trends": trends,
            "metrics": {
                "key_results_latency": data["latency"] * 0.12,
                "chapter_summaries_latency": data["latency"] * 0.45,
                "strengths_challenges_latency": data["latency"] * 0.15,
                "numerical_indicators_latency": data["latency"] * 0.13,
                "demographic_trends_latency": data["latency"] * 0.15,
                "total_latency": data["latency"],
                "verbosity_word_count": data["verbosity"],
            },
            "evaluation": {
                "faithfulness_score": data["faithfulness"],
                "relevance_score": data["relevance"],
                "justification": data["judge_note"],
            },
        }
        with open(os.path.join(results_dir, f"{safe_name}_results.json"), "w", encoding="utf-8") as f:
            json.dump(model_result, f, indent=4, ensure_ascii=False)

    print("Pakistan fallback caches written to results/.")


if __name__ == "__main__":
    generate_fallback()
