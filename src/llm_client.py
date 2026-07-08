import json
import re
import time
import ollama

def query_llm(model_name, system_prompt, user_prompt, json_mode=False):
    """
    Queries a local Ollama model with a system prompt and user prompt.
    Returns the text content and the time taken (latency).
    """
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]
    
    start_time = time.time()
    try:
        if json_mode:
            response = ollama.chat(
                model=model_name,
                messages=messages,
                format="json",
                options={"temperature": 0.0} # Low temperature for factual extraction
            )
        else:
            response = ollama.chat(
                model=model_name,
                messages=messages,
                options={"temperature": 0.1}
            )
        latency = time.time() - start_time
        content = response.message.content
        return content, latency
    except Exception as e:
        latency = time.time() - start_time
        print(f"Error querying model {model_name}: {e}")
        return None, latency

# 1. Key Results Summarization (Full Report)
def extract_key_results(model_name, vector_store):
    """
    Queries the vector store to extract the top-5 key results and findings from the report.
    """
    query = "Pakistan NHDR 2017 youth development key results findings education employment engagement HDI"
    matched_chunks = vector_store.retrieve(query, top_k=5)
    context_text = "\n\n".join([chunk[1] for chunk in matched_chunks])
    
    system_prompt = (
        "You are a professional UN development analyst. Your task is to provide a brief executive summary "
        "of the Pakistan National Human Development Report 2017 based ONLY on the provided verified text. "
        "State 4 to 5 Pakistan-specific key results/findings in bullet points. If the context mentions a "
        "different country, ignore that sentence and do not use it."
    )
    user_prompt = f"Verified Context:\n{context_text}\n\nDraft the executive summary bullet points:"
    
    content, latency = query_llm(model_name, system_prompt, user_prompt, json_mode=False)
    return content, latency

# 2. Chapter-by-Chapter Summaries
def summarize_chapters(model_name, chapter_texts):
    """
    Summarizes each chapter in less than 100 words.
    """
    summaries = {}
    total_latency = 0.0
    
    system_prompt = (
        "You are a strict technical writer. Summarize the provided text of the chapter in fewer than 100 words. "
        "Focus on the primary theme, data, and conclusions. Do not exceed the word limit. Do not add intro/outro."
    )
    
    for ch_num, text in sorted(chapter_texts.items()):
        # Limit text length to prevent context overflow for local LLMs (~10000 chars)
        truncated_text = text[:12000] if len(text) > 12000 else text
        
        user_prompt = f"Chapter {ch_num} Text:\n{truncated_text}\n\nWrite the summary (<100 words):"
        summary, latency = query_llm(model_name, system_prompt, user_prompt, json_mode=False)
        total_latency += latency
        summaries[ch_num] = summary.strip() if summary else "Summary unavailable."
        
    return summaries, total_latency

# 3. Deterministic Theme Frequency Counter (for Data Science robustness)
def count_thematic_frequencies(text):
    """
    Scans the text and counts occurrences of stems belonging to the 7 core themes.
    This guarantees reproducible distribution plots in the dashboard.
    """
    theme_stems = {
        "education": r'\b(school\w*|educat\w*|teach\w*|learn\w*|literac\w*|train\w*|student\w*|class\w*|enroll\w*)\b',
        "health": r'\b(health\w*|medic\w*|doctor\w*|hospital\w*|diseas\w*|illness\w*|clinic\w*|vaccin\w*|mortality|expectancy)\b',
        "inequality": r'\b(inequal\w*|povert\w*|poor\w*|disadvantag\w*|gap\w*|incom\w*|distribut\w*|wealth\w*|exclu\w*)\b',
        "economy": r'\b(econom\w*|gdp|gni|financ\w*|market\w*|trade\w*|industr\w*|growth|fiscal|tax\w*|recession\w*)\b',
        "gender": r'\b(gender\w*|women|men|female\w*|male|equal\w*|girl\w*|boy\w*|bias\w*|discrim\w*)\b',
        "climate": r'\b(climate\w*|environ\w*|carbon|emiss\w*|warm\w*|green\w*|pollut\w*|energy|sustain\w*|natur\w*|ecology)\b',
        "employment": r'\b(employ\w*|job\w*|work\w*|labor\w*|labour\w*|unemploy\w*|career\w*|wage\w*|salar\w*|occupation\w*)\b'
    }
    
    counts = {}
    text_lower = text.lower()
    for theme, pattern in theme_stems.items():
        matches = re.findall(pattern, text_lower)
        counts[theme] = len(matches)
        
    return counts

# 4. Qualitative Strengths and Challenges Extraction
def extract_strengths_challenges(model_name, vector_store):
    """
    Extracts 5-8 key strengths and 5-8 challenges as structured JSON.
    """
    query = "Pakistan youth development strengths challenges education employment engagement regional inequality HDI"
    matched_chunks = vector_store.retrieve(query, top_k=5)
    context_text = "\n\n".join([chunk[1] for chunk in matched_chunks])
    
    system_prompt = (
        "You are an expert country assessment analyst. Extract 5 to 8 Pakistan development strengths and "
        "5 to 8 Pakistan development challenges from the provided context. Use only Pakistan NHDR 2017 "
        "evidence. If text about another country appears, ignore it. You must return a strict JSON response. "
        "Do not include conversational text.\n\n"
        "Expected JSON format:\n"
        "{\n"
        "  \"strengths\": [\"string\", ...],\n"
        "  \"challenges\": [\"string\", ...]\n"
        "}"
    )
    user_prompt = f"Context:\n{context_text}\n\nProvide the JSON output:"
    
    content, latency = query_llm(model_name, system_prompt, user_prompt, json_mode=True)
    
    try:
        parsed = json.loads(content)
        return parsed, latency
    except Exception as e:
        print(f"Failed to parse strengths/challenges JSON: {e}. Raw content: {content}")
        # Clean potential markdown wrappers
        clean_content = re.sub(r'```json\s*|\s*```', '', content).strip()
        try:
            return json.loads(clean_content), latency
        except Exception:
            return {"strengths": ["Failed to extract"], "challenges": ["Failed to extract"]}, latency

# 5. Core Development Indicators Extraction
def extract_numerical_indicators(model_name, vector_store):
    """
    Extracts core HDI and development statistics as structured JSON.
    """
    query = (
        "Pakistan NHDR 2017 national HDI 2015 HDI rank expected years schooling mean years schooling "
        "population immunisation satisfaction health facility living standard"
    )
    matched_chunks = vector_store.retrieve(query, top_k=6)
    context_text = "\n\n".join([chunk[1] for chunk in matched_chunks])
    
    system_prompt = (
        "You are a precise data extraction agent. Identify Pakistan indicators from the context. "
        "The Pakistan NHDR 2017 national HDI uses report-specific indicators; if life expectancy or GNI "
        "per capita are not used in this report's Pakistan HDI table, use null for those fields. Ignore any "
        "numbers about a country other than Pakistan. You must return a strict JSON response. Do not write text.\n\n"
        "Expected JSON Schema:\n"
        "{\n"
        "  \"hdi_value\": float or null,\n"
        "  \"hdi_rank\": int or null,\n"
        "  \"life_expectancy\": float or null,\n"
        "  \"expected_schooling\": float or null,\n"
        "  \"mean_schooling\": float or null,\n"
        "  \"gni_per_capita\": float or null,\n"
        "  \"population\": float or null\n"
        "}"
    )
    user_prompt = f"Context:\n{context_text}\n\nProvide the JSON output:"
    
    content, latency = query_llm(model_name, system_prompt, user_prompt, json_mode=True)
    
    try:
        parsed = json.loads(content)
        return parsed, latency
    except Exception as e:
        print(f"Failed to parse indicators JSON: {e}. Raw content: {content}")
        clean_content = re.sub(r'```json\s*|\s*```', '', content).strip()
        try:
            return json.loads(clean_content), latency
        except Exception:
            return {
                "hdi_value": None,
                "hdi_rank": None,
                "life_expectancy": None,
                "expected_schooling": None,
                "mean_schooling": None,
                "gni_per_capita": None,
                "population": None
            }, latency

# 6. Time-Series Demographic Trend Extraction
def extract_demographic_trends(model_name, vector_store):
    """
    Extracts historical values over time for population, GDP/GNI, or HDI.
    """
    query = "Pakistan Human Development Index trends 2005 2007 2009 2011 2013 2015"
    matched_chunks = vector_store.retrieve(query, top_k=5)
    context_text = "\n\n".join([chunk[1] for chunk in matched_chunks])
    
    system_prompt = (
        "You are an economic historian. Extract Pakistan historical trend values showing how development "
        "metrics changed over time. Prefer the Pakistan HDI trend row if present. Ignore any values about "
        "a country other than Pakistan. Return a list of records as strict JSON. Do not include markdown code block syntax.\n\n"
        "Expected JSON schema:\n"
        "{\n"
        "  \"trends\": [\n"
        "    {\"year\": int, \"value\": float, \"indicator_name\": \"string\"},\n"
        "    ...\n"
        "  ]\n"
        "}"
    )
    user_prompt = f"Context:\n{context_text}\n\nProvide the JSON output:"
    
    content, latency = query_llm(model_name, system_prompt, user_prompt, json_mode=True)
    
    try:
        parsed = json.loads(content)
        return parsed, latency
    except Exception as e:
        print(f"Failed to parse trends JSON: {e}. Raw content: {content}")
        clean_content = re.sub(r'```json\s*|\s*```', '', content).strip()
        try:
            return json.loads(clean_content), latency
        except Exception:
            return {"trends": []}, latency
