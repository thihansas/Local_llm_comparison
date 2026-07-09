import json
import os
import zipfile
from html import escape
from pathlib import Path
from time import strftime


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "reports"
OUT_PATH = OUT_DIR / "Pakistan_NHDR_2017_LLM_Report.docx"
PLOTS = ROOT / "results" / "plots"


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def text_el(text, bold=False, italic=False, size=22):
    props = []
    if bold:
        props.append("<w:b/>")
    if italic:
        props.append("<w:i/>")
    props.append(f'<w:sz w:val="{size}"/>')
    prop_xml = f"<w:rPr>{''.join(props)}</w:rPr>"
    safe = escape(str(text)).replace("\n", "</w:t></w:r><w:r><w:br/><w:t>")
    return f"<w:r>{prop_xml}<w:t xml:space=\"preserve\">{safe}</w:t></w:r>"


def para(text="", style=None, align=None, bold=False, italic=False, size=22):
    ppr = []
    if style:
        ppr.append(f'<w:pStyle w:val="{style}"/>')
    if align:
        ppr.append(f'<w:jc w:val="{align}"/>')
    ppr_xml = f"<w:pPr>{''.join(ppr)}</w:pPr>" if ppr else ""
    return f"<w:p>{ppr_xml}{text_el(text, bold=bold, italic=italic, size=size)}</w:p>"


def bullet(text):
    return (
        '<w:p><w:pPr><w:pStyle w:val="ListBullet"/></w:pPr>'
        f"{text_el(text, size=21)}</w:p>"
    )


def page_break():
    return '<w:p><w:r><w:br w:type="page"/></w:r></w:p>'


def table(rows, widths=(3600, 5400)):
    xml = [
        "<w:tbl>",
        '<w:tblPr><w:tblStyle w:val="TableGrid"/><w:tblW w:w="0" w:type="auto"/>'
        '<w:tblLook w:firstRow="1" w:lastRow="0" w:firstColumn="0" w:lastColumn="0" '
        'w:noHBand="0" w:noVBand="1"/></w:tblPr>',
        "<w:tblGrid>",
    ]
    for width in widths:
        xml.append(f'<w:gridCol w:w="{width}"/>')
    xml.append("</w:tblGrid>")
    for i, row in enumerate(rows):
        xml.append("<w:tr>")
        for cell in row:
            shaded = '<w:shd w:fill="D9EAF7"/>' if i == 0 else ""
            xml.append(
                '<w:tc><w:tcPr>'
                f'<w:tcW w:w="{widths[min(len(widths) - 1, row.index(cell))]}" w:type="dxa"/>'
                f"{shaded}</w:tcPr>"
                f"{para(cell, bold=(i == 0), size=19)}"
                "</w:tc>"
            )
        xml.append("</w:tr>")
    xml.append("</w:tbl>")
    return "".join(xml)


def image_para(rel_id, name, cx=5486400, cy=3429000):
    doc_pr_id = "".join(ch for ch in rel_id if ch.isdigit()) or "1"
    return f"""
<w:p>
  <w:r>
    <w:drawing>
      <wp:inline distT="0" distB="0" distL="0" distR="0" xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing">
        <wp:extent cx="{cx}" cy="{cy}"/>
        <wp:docPr id="{doc_pr_id}" name="{escape(name)}"/>
        <a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">
          <a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">
            <pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">
              <pic:nvPicPr><pic:cNvPr id="0" name="{escape(name)}"/><pic:cNvPicPr/></pic:nvPicPr>
              <pic:blipFill><a:blip r:embed="{rel_id}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>
              <pic:spPr>
                <a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>
                <a:prstGeom prst="rect"><a:avLst/></a:prstGeom>
              </pic:spPr>
            </pic:pic>
          </a:graphicData>
        </a:graphic>
      </wp:inline>
    </w:drawing>
  </w:r>
</w:p>
"""


def add_figure(parts, image_rels, filename, caption):
    image_path = PLOTS / filename
    if image_path.exists():
        rel_id = f"rId{len(image_rels) + 10}"
        image_rels.append((rel_id, image_path, f"media/{filename}"))
        parts.append(para(caption, bold=True, size=20))
        parts.append(image_para(rel_id, filename))
    else:
        parts.append(para(f"{caption} (figure missing: {filename})", italic=True, size=19))


def fmt_value(value, suffix=""):
    if value is None:
        return "null"
    return f"{value}{suffix}"


def rounded_seconds(value):
    if value is None:
        return "null"
    return f"{float(value):.1f}"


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


def indicators_table_rows(results):
    rows = [("Indicator", "llama3.2", "qwen2.5:3b", "phi3:mini", "Note")]
    field_specs = [
        ("HDI value", "hdi_value", None),
        ("HDI rank", "hdi_rank", None),
        ("Expected years of schooling", "expected_schooling", None),
        ("Mean years of schooling", "mean_schooling", "llama3.2 value 62.2 is implausible"),
        ("Population (million)", "population", None),
        ("Life expectancy", "life_expectancy", None),
        ("GNI per capita", "gni_per_capita", None),
    ]
    for label, field, note in field_specs:
        rows.append(
            (
                label,
                fmt_value(results["llama3.2"]["numerical_indicators"].get(field)),
                fmt_value(results["qwen2.5:3b"]["numerical_indicators"].get(field)),
                fmt_value(results["phi3:mini"]["numerical_indicators"].get(field)),
                note or "",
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
        f"The clean rerun shows stronger qualitative coverage than numeric stability. "
        f"{strongest} achieved the strongest judge score in this run, {fastest} was the fastest model, "
        f"and {slowest} was the slowest. Across the three models, structured indicator extraction remained inconsistent, "
        f"so the figures should be read as a comparison of model behaviour rather than a settled statistical table."
    )


def build_document_xml(summary, primary, all_results):
    bench = summary["benchmark_summary"]
    counts = summary["theme_counts"]
    ordered_counts = sorted(counts.items(), key=lambda item: item[1], reverse=True)
    total_mentions = sum(counts.values())
    image_rels = []
    parts = []

    parts.append(para("Local LLM Country Development Intelligence: Pakistan NHDR 2017", style="Title", align="center", bold=True, size=36))
    parts.append(para("PDF processing, prompt-based extraction, cross-model evaluation and dashboard visualisation", align="center", italic=True, size=22))
    parts.append(para("Report analysed: Pakistan National Human Development Report 2017, Unleashing the Potential of a Young Pakistan.", size=22))
    parts.append(para("This project builds a local LLM pipeline that converts the report PDF into summaries, structured indicators, thematic counts and dashboard figures.", size=22))

    parts.append(para("Key Extracted Results", style="Heading1", bold=True, size=28))
    for line in cleaned_key_result_lines(primary):
        parts.append(bullet(line))
    parts.append(para("Note: raw LLM scaffolding text and one unsupported Commonwealth-ranking claim were removed from this section because the judge model explicitly flagged them as unfaithful to the retrieved context.", size=20))

    parts.append(para("Project Components", style="Heading1", bold=True, size=28))
    parts.append(table([
        ("Component", "Implementation"),
        ("PDF parsing", "pypdf extraction, text cleaning and line-break normalisation"),
        ("Chunking", "800 character sliding windows with 150 character overlap"),
        ("Retrieval", "Local vector store using nomic-embed-text embeddings"),
        ("LLMs compared", "llama3.2, qwen2.5:3b and phi3:mini"),
        ("Evaluation", "LLM-as-a-judge scoring for faithfulness and relevance"),
        ("Dashboard", "Streamlit workbench with report snapshot, theme evidence, indicator lab, youth dividend and model audit pages"),
    ]))
    parts.append(para("Repository: https://github.com/thihansas/Local_llm_comparison", size=20))

    parts.append(page_break())
    parts.append(para("1. Method and Prompt Design", style="Heading1", bold=True, size=30))
    parts.append(para(
        "The pipeline separates the task into reproducible stages: load the PDF, clean the text, segment the document, build a vector index, retrieve relevant chunks and call local LLMs with task-specific prompts. This approach was chosen because the report is long and combines narrative discussion with tables, so full-document prompting would be less reliable on local models.",
        size=22,
    ))
    parts.append(para("RAG design rationale: chunks are 800 characters with 150-character overlap so a single chunk stays small enough for local models while preserving continuity across sentence breaks. Retrieval uses small top-k sets per task so prompts stay focused on likely evidence instead of flooding the model with loosely related pages.", size=22))
    parts.append(table([
        ("Task", "Optimised prompt pattern used"),
        ("Executive summary", "Act as a UN development analyst. Use only verified retrieved context. Return 4-5 concise bullet findings."),
        ("Chapter summaries", "Act as a strict technical writer. Summarise each chapter in fewer than 100 words with no intro or outro."),
        ("Strengths and challenges", "Return strict JSON with 5-8 strengths and 5-8 challenges, grounded in retrieved text."),
        ("Numerical indicators", "Return strict JSON for HDI, rank, life expectancy, schooling, GNI and population; use null if absent."),
        ("Time trends", "Return strict JSON records: year, value and indicator_name for values that can be plotted over time."),
        ("Judge prompt", "Score faithfulness and relevance from 1-5 against ground-truth context; return JSON with justification."),
    ]))
    parts.append(para("The prompts use role setting, context restriction and explicit output schemas. The context restriction reduces hallucination, while JSON schemas make the outputs machine-readable for plotting. Temperature is kept low for extraction tasks because numeric indicators and evaluation scores need consistency more than creativity.", size=22))
    parts.append(para("Chapter summaries", style="Heading2", bold=True, size=24))
    for chapter, summary_text in primary["chapter_summaries"].items():
        parts.append(bullet(f"Chapter {chapter}: {summary_text}"))

    parts.append(page_break())
    parts.append(para("2. Thematic Extraction and Qualitative Findings", style="Heading1", bold=True, size=30))
    theme_sentence = ", ".join(f"{k}: {v}" for k, v in ordered_counts)
    parts.append(para(
        f"The seven required themes were counted using deterministic regular-expression stems so that the visualisation is reproducible. The strongest themes were {ordered_counts[0][0]} and {ordered_counts[1][0]}. Counts were: {theme_sentence}. Total theme mentions counted: {total_mentions}.",
        size=22,
    ))
    add_figure(parts, image_rels, "theme_frequencies.png", "Figure 1. Theme frequency distribution")
    add_figure(parts, image_rels, "theme_timeline.png", "Figure 2. Theme positions by PDF page")
    strengths = synthesized_list(all_results, "strengths", target_count=5)
    challenges = synthesized_list(all_results, "challenges", target_count=5)
    parts.append(para("Strengths extracted", style="Heading2", bold=True, size=24))
    for item in strengths:
        parts.append(bullet(item))
    parts.append(para("Challenges extracted", style="Heading2", bold=True, size=24))
    for item in challenges:
        parts.append(bullet(item))
    parts.append(para("No single model produced the requested 5-8 strengths cleanly, so this list synthesises repeated strengths and challenges across the three model outputs. That is preferable to presenting a 3-item list as if it satisfied the extraction target.", size=20))
    parts.append(para("Interpretation: the clean rerun keeps the report's core story intact. Education and employment still dominate the thematic signal, while gender remains prominent because the report repeatedly links youth disadvantage to unequal opportunities for young women.", size=22))

    parts.append(page_break())
    parts.append(para("3. Structured Indicators and Trends", style="Heading1", bold=True, size=30))
    parts.append(table(indicators_table_rows(all_results), widths=(2200, 1800, 1800, 1800, 3200)))
    parts.append(para("The table now shows all three models side by side. This makes the extraction failures visible instead of hiding them behind one chosen model output.", size=20))
    add_figure(parts, image_rels, "development_radar_profile.png", "Figure 3. Normalised development radar")
    add_figure(parts, image_rels, "hdi_historical_trend.png", "Figure 4. HDI trend over time")
    add_figure(parts, image_rels, "regional_hdi_2015.png", "Figure 5. Regional HDI comparison")
    parts.append(para("Interpretation: the figures still support a regional inequality story, but the clean rerun also makes the pipeline limitation obvious. Trend extraction is usable only for the model that produced a plausible HDI-like series, so the trend figure is best read as an extraction example rather than a consensus estimate.", size=22))

    parts.append(page_break())
    parts.append(para("4. Dashboard and Cross-LLM Evaluation", style="Heading1", bold=True, size=30))
    parts.append(para("The Streamlit dashboard is organised as a workbench rather than a static report. It includes pages for report snapshot, theme evidence, indicator lab, youth dividend and model audit. This design lets the user switch between one model's outputs and cross-model comparison views.", size=22))
    add_figure(parts, image_rels, "dashboard_snapshot.png", "Figure 6. Dashboard overview collage")
    add_figure(parts, image_rels, "model_benchmark_quality.png", "Figure 7. Judge quality scores")
    add_figure(parts, image_rels, "model_benchmark_efficiency.png", "Figure 8. Latency and verbosity")
    add_figure(parts, image_rels, "indicator_comparison.png", "Figure 9. Indicator extraction comparison")
    add_figure(parts, image_rels, "youth_empowerment_levers.png", "Figure 10. Youth empowerment signals")
    rows = [("Model", "Faithfulness / Relevance / Latency / Verbosity")]
    for model, data in bench.items():
        rows.append((model, f"{data['faithfulness']} / {data['relevance']} / {rounded_seconds(data['total_latency'])} sec / {data['verbosity']} words"))
    parts.append(table(rows))
    parts.append(para(model_audit_sentence(bench), size=22))

    parts.append(page_break())
    parts.append(para("5. Discussion, Limitations and References", style="Heading1", bold=True, size=30))
    parts.append(para("Main interpretation", style="Heading2", bold=True, size=24))
    parts.append(para("The pipeline still shows that Pakistan's 2017 NHDR is focused on converting a large youth population into a human development advantage. Education and employment dominate the report language, and the qualitative outputs broadly reflect that emphasis. After the clean rerun, the strongest evidence comes from thematic counts, chapter summaries and regional comparison rather than from a consensus numeric extraction.", size=22))
    parts.append(para("Quality of extraction", style="Heading2", bold=True, size=24))
    parts.append(para("The strongest outputs in the clean rerun are the qualitative summaries and theme counts. Structured indicator extraction remains fragile: llama3.2 returns an implausible mean years of schooling value of 62.2, qwen2.5:3b returns partial but questionable indicator values such as HDI rank 2, and phi3:mini leaves most indicator fields null. That weakness is still informative, because it shows exactly where small local models struggle on table-heavy development reports.", size=22))
    parts.append(para("The judge model mattered in practice here: it explicitly flagged one unsupported Commonwealth-ranking claim in llama3.2's key results, and that claim has been removed rather than repeated as a report fact.", size=22))
    parts.append(para("Limitations and improvements", style="Heading2", bold=True, size=24))
    parts.append(para("The current evaluation uses LLM-as-a-judge scoring on representative key-result outputs, so a stronger version would evaluate every JSON field against exact source snippets. Further improvements would include table-specific extraction, page-number citations for each indicator, and repeated runs to measure model stability.", size=22))
    parts.append(para("References", style="Heading2", bold=True, size=24))
    for ref in [
        "United Nations Development Programme Pakistan. (2017). Pakistan National Human Development Report: Unleashing the Potential of a Young Pakistan. UNDP.",
        "Ollama. Local model runtime used for llama3.2, qwen2.5:3b, phi3:mini and nomic-embed-text.",
        "McKinney, W. (2010). Data structures for statistical computing in Python. Proceedings of SciPy.",
        "Plotly Technologies Inc. Plotly Python graphing library.",
        "Streamlit. Open-source Python framework for interactive data apps.",
    ]:
        parts.append(bullet(ref))

    sect = (
        "<w:sectPr>"
        '<w:pgSz w:w="11906" w:h="16838"/>'
        '<w:pgMar w:top="1134" w:right="1134" w:bottom="1134" w:left="1134" w:header="708" w:footer="708" w:gutter="0"/>'
        "</w:sectPr>"
    )
    body = "".join(parts) + sect
    document_xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"
 xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
 xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
 xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"
 xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing">
<w:body>{body}</w:body>
</w:document>"""
    return document_xml, image_rels


def styles_xml():
    return """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:style w:type="paragraph" w:default="1" w:styleId="Normal">
    <w:name w:val="Normal"/><w:qFormat/>
    <w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri"/><w:sz w:val="22"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Title">
    <w:name w:val="Title"/><w:qFormat/>
    <w:rPr><w:b/><w:sz w:val="36"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Heading1">
    <w:name w:val="heading 1"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/>
    <w:pPr><w:spacing w:before="240" w:after="120"/></w:pPr>
    <w:rPr><w:b/><w:color w:val="1F4E79"/><w:sz w:val="30"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Heading2">
    <w:name w:val="heading 2"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/>
    <w:pPr><w:spacing w:before="160" w:after="80"/></w:pPr>
    <w:rPr><w:b/><w:color w:val="2F75B5"/><w:sz w:val="24"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="ListBullet">
    <w:name w:val="List Bullet"/><w:basedOn w:val="Normal"/><w:qFormat/>
    <w:pPr><w:ind w:left="720" w:hanging="360"/><w:numPr><w:ilvl w:val="0"/><w:numId w:val="1"/></w:numPr></w:pPr>
  </w:style>
  <w:style w:type="table" w:styleId="TableGrid">
    <w:name w:val="Table Grid"/><w:qFormat/>
    <w:tblPr><w:tblBorders>
      <w:top w:val="single" w:sz="4" w:space="0" w:color="BFBFBF"/>
      <w:left w:val="single" w:sz="4" w:space="0" w:color="BFBFBF"/>
      <w:bottom w:val="single" w:sz="4" w:space="0" w:color="BFBFBF"/>
      <w:right w:val="single" w:sz="4" w:space="0" w:color="BFBFBF"/>
      <w:insideH w:val="single" w:sz="4" w:space="0" w:color="BFBFBF"/>
      <w:insideV w:val="single" w:sz="4" w:space="0" w:color="BFBFBF"/>
    </w:tblBorders></w:tblPr>
  </w:style>
</w:styles>"""


def numbering_xml():
    return """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:numbering xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:abstractNum w:abstractNumId="0">
    <w:multiLevelType w:val="hybridMultilevel"/>
    <w:lvl w:ilvl="0">
      <w:start w:val="1"/><w:numFmt w:val="bullet"/><w:lvlText w:val="•"/>
      <w:lvlJc w:val="left"/><w:pPr><w:ind w:left="720" w:hanging="360"/></w:pPr>
      <w:rPr><w:rFonts w:ascii="Symbol" w:hAnsi="Symbol" w:hint="default"/></w:rPr>
    </w:lvl>
  </w:abstractNum>
  <w:num w:numId="1"><w:abstractNumId w:val="0"/></w:num>
</w:numbering>"""


def write_docx(document_xml, image_rels):
    OUT_DIR.mkdir(exist_ok=True)
    rels = [
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>',
        '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/numbering" Target="numbering.xml"/>',
    ]
    for rel_id, _path, target in image_rels:
        rels.append(f'<Relationship Id="{rel_id}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="{target}"/>')

    target_path = OUT_PATH
    try:
        handle = zipfile.ZipFile(target_path, "w", zipfile.ZIP_DEFLATED)
    except PermissionError:
        target_path = OUT_DIR / f"Pakistan_NHDR_2017_LLM_Report_updated_{strftime('%Y%m%d_%H%M%S')}.docx"
        handle = zipfile.ZipFile(target_path, "w", zipfile.ZIP_DEFLATED)

    with handle as docx:
        docx.writestr("[Content_Types].xml", """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Default Extension="png" ContentType="image/png"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
  <Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>
  <Override PartName="/word/numbering.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.numbering+xml"/>
</Types>""")
        docx.writestr("_rels/.rels", """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>""")
        docx.writestr("word/document.xml", document_xml)
        docx.writestr("word/styles.xml", styles_xml())
        docx.writestr("word/numbering.xml", numbering_xml())
        docx.writestr("word/_rels/document.xml.rels", f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{''.join(rels)}</Relationships>""")
        for _rel_id, source_path, target in image_rels:
            docx.write(source_path, f"word/{target}")
    return target_path


def main():
    summary = load_json(ROOT / "results" / "summary.json")
    primary = load_json(ROOT / "results" / "llama3_2_results.json")
    all_results = {
        "llama3.2": load_json(ROOT / "results" / "llama3_2_results.json"),
        "qwen2.5:3b": load_json(ROOT / "results" / "qwen2_5_3b_results.json"),
        "phi3:mini": load_json(ROOT / "results" / "phi3_mini_results.json"),
    }
    document_xml, image_rels = build_document_xml(summary, primary, all_results)
    written_path = write_docx(document_xml, image_rels)
    print(written_path)


if __name__ == "__main__":
    main()
