import argparse
import hashlib
import json
import os
import time
from project_config import PDF_PATH, RESULTS_DIR, REPORT_COUNTRY, REPORT_YEAR, REPORT_TITLE, REPORT_FOCUS, MODELS, EMBEDDING_MODEL
from src.pdf_processor import extract_raw_text, clean_text, create_chunks, extract_chapter_texts, scan_themes_by_page
from src.vector_store import LocalVectorStore
from src.llm_client import count_thematic_frequencies
from src.evaluator import run_model_benchmark


def safe_model_name(model):
    return model.replace(":", "_").replace(".", "_")


def is_template_result(result):
    justification = result.get("evaluation", {}).get("justification", "")
    return justification.startswith("Template judge result:")


def text_fingerprint(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def vector_cache_matches(path, source_hash, embedding_model):
    if not os.path.exists(path):
        return False
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        metadata = data.get("metadata", {})
        return (
            data.get("model_name") == embedding_model
            and metadata.get("source_hash") == source_hash
            and metadata.get("source_pdf") == os.path.basename(PDF_PATH)
            and metadata.get("chunk_count") == len(data.get("db", []))
        )
    except Exception:
        return False


def main():
    parser = argparse.ArgumentParser(description="Run the real local-LLM extraction pipeline.")
    parser.add_argument(
        "--use-cache",
        action="store_true",
        help="Reuse existing model result JSON files. By default, model outputs are regenerated.",
    )
    args = parser.parse_args()

    pdf_path = PDF_PATH
    results_dir = RESULTS_DIR
    os.makedirs(results_dir, exist_ok=True)
    
    print("=== STARTING PRE-PROCESSING FOR COUNTRY REPORT ===")
    start_time = time.time()
    
    # 1. Extract and Clean Text
    print("Step 1: Extracting raw text from PDF...")
    raw_text = extract_raw_text(pdf_path)
    print(f"Extracted raw text. Length: {len(raw_text)} characters.")
    
    print("Step 2: Cleaning text...")
    cleaned_text = clean_text(raw_text)
    print(f"Cleaned text. Length: {len(cleaned_text)} characters.")
    source_hash = text_fingerprint(cleaned_text)
    
    # 2. Extract Chapters
    print("Step 3: Extracting chapter texts...")
    chapter_texts = extract_chapter_texts(pdf_path)
    print(f"Chapters extracted: {list(chapter_texts.keys())}")
    
    # 3. Create Chunks and Index Vector Database
    print("Step 4: Creating sliding chunks...")
    chunks = create_chunks(cleaned_text, chunk_size=800, overlap=150)
    print(f"Created {len(chunks)} chunks.")
    
    vector_db_path = os.path.join(results_dir, "vector_db.json")
    vstore = LocalVectorStore(model_name=EMBEDDING_MODEL)
    
    if vector_cache_matches(vector_db_path, source_hash, EMBEDDING_MODEL):
        print("Matching vector database cache found. Loading...")
        vstore.load(vector_db_path)
    else:
        print("Vector database cache missing or from a different source. Building and saving...")
        vstore.add_chunks(chunks)
        vstore.metadata = {
            "source_pdf": os.path.basename(PDF_PATH),
            "source_hash": source_hash,
            "chunk_count": len(chunks),
        }
        vstore.save(vector_db_path)
        
    # 4. Count Theme Frequencies
    print("Step 5: Counting thematic frequencies...")
    theme_counts = count_thematic_frequencies(cleaned_text)
    print(f"Thematic Counts: {theme_counts}")
    
    # 4.5 Scan Themes by Page
    print("Step 5.5: Scanning themes page by page...")
    theme_by_page = scan_themes_by_page(pdf_path)
    print(f"Scanned {len(theme_by_page)} theme-page presence records.")
    
    # 5. Run benchmarks for the three models
    models = MODELS
    benchmarks = {}
    
    for model in models:
        model_safe_name = safe_model_name(model)
        model_result_path = os.path.join(results_dir, f"{model_safe_name}_results.json")
        
        if args.use_cache and os.path.exists(model_result_path):
            print(f"Benchmark cache for {model} found. Loading because --use-cache was set...")
            with open(model_result_path, 'r', encoding='utf-8') as f:
                benchmarks[model] = json.load(f)
            if is_template_result(benchmarks[model]):
                raise RuntimeError(
                    f"{model_result_path} contains template fallback data. "
                    "Delete it or run without --use-cache to generate real Ollama results."
                )
        else:
            # Choose a DIFFERENT model as the judge to satisfy the assignment requirement
            judge_model = "qwen2.5:3b" if model == "llama3.2" else "llama3.2"
            if os.path.exists(model_result_path):
                print(f"Ignoring existing cache for {model}; regenerating real Ollama output...")
            print(f"Running benchmark for {model} (evaluated by judge: {judge_model})...")
            try:
                results = run_model_benchmark(model, vstore, chapter_texts, judge_model=judge_model)
                benchmarks[model] = results
                with open(model_result_path, 'w', encoding='utf-8') as f:
                    json.dump(results, f, indent=4, ensure_ascii=False)
            except Exception as e:
                print(f"Error benching {model}: {e}")
                failed_result = {
                    "model_name": model,
                    "error": str(e),
                    "key_results": "",
                    "chapter_summaries": {},
                    "strengths_challenges": {"strengths": [], "challenges": []},
                    "numerical_indicators": {},
                    "demographic_trends": {"trends": []},
                    "metrics": {
                        "key_results_latency": None,
                        "chapter_summaries_latency": None,
                        "strengths_challenges_latency": None,
                        "numerical_indicators_latency": None,
                        "demographic_trends_latency": None,
                        "total_latency": None,
                        "verbosity_word_count": 0,
                    },
                    "evaluation": {
                        "faithfulness_score": None,
                        "relevance_score": None,
                        "justification": f"Real Ollama run failed for {model}: {e}",
                    },
                }
                benchmarks[model] = failed_result
                with open(model_result_path, 'w', encoding='utf-8') as f:
                    json.dump(failed_result, f, indent=4, ensure_ascii=False)
                
    # 6. Save Global Summary
    summary = {
        "country": REPORT_COUNTRY,
        "year": REPORT_YEAR,
        "report_title": REPORT_TITLE,
        "report_focus": REPORT_FOCUS,
        "theme_counts": theme_counts,
        "theme_by_page": theme_by_page,
        "models_tested": models,
        "benchmark_summary": {
            model: {
                "faithfulness": benchmarks.get(model, {}).get("evaluation", {}).get("faithfulness_score"),
                "relevance": benchmarks.get(model, {}).get("evaluation", {}).get("relevance_score"),
                "justification": benchmarks.get(model, {}).get("evaluation", {}).get("justification", ""),
                "total_latency": benchmarks.get(model, {}).get("metrics", {}).get("total_latency"),
                "verbosity": benchmarks.get(model, {}).get("metrics", {}).get("verbosity_word_count"),
                "indicators": benchmarks.get(model, {}).get("numerical_indicators", {}),
            } for model in models
        }
    }
    
    with open(os.path.join(results_dir, "summary.json"), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=4, ensure_ascii=False)
        
    print(f"=== PRE-PROCESSING COMPLETED IN {time.time() - start_time:.2f} SECONDS ===")

if __name__ == "__main__":
    main()
