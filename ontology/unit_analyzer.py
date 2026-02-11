def classify_columns_by_ontology(column_names, ontology, api_keys_path):
    """
    Split DataFrame column names into known and unknown features
    using LLM-based semantic matching against an ontology.

    Parameters
    ----------
    column_names : list[str]
        Column names from a DataFrame
    ontology : dict
        Feature ontology with structure:
        ontology["features"][feature]["aliases"]

    Returns
    -------
    known_features : list[str]
        Column names that match an ontology feature
    unknown_features : list[str]
        Column names that do NOT match the ontology
    """

    ontology_view = [
        {
            "feature": fname,
            "aliases": fdata.get("aliases", [])
        }
        for fname, fdata in ontology["features"].items()
    ]

    known_features = []
    unknown_features = []

    for col in column_names:
        prompt = f"""
You are classifying a table column header.

Ontology features:
{ontology_view}

Column header:
"{col}"

Rules:
- Ignore units in the header
- Match ONLY to existing features or aliases
- If it matches any feature, answer YES
- If it matches none, answer NO
- Do NOT invent new features

Return ONLY one word:
YES or NO
"""

        # ---- Replace with your actual LLM call ----
        from agents.gemini_agent import GeminiAgent
        gemini_agent = GeminiAgent(api_keys_path)
        llm_answer = gemini_agent.ask(prompt).upper()

        if llm_answer == "YES":
            known_features.append(col)
        else:
            unknown_features.append(col)

    return known_features, unknown_features


import json

def gemini_detect_feature_and_unit(column_name, ontology, api_keys_path, confidence_threshold=0.8):
    """
    Use Gemini to semantically detect feature and unit from a column header,
    constrained strictly to an existing ontology.

    Parameters
    ----------
    column_name : str
        Column header from DataFrame
    ontology : dict
        Feature ontology with structure:
        ontology["features"][feature_key]["aliases", "unit_aliases"]
    gemini_client : object
        Must expose .ask(prompt: str) -> str
    confidence_threshold : float
        Minimum confidence to accept Gemini result

    Returns
    -------
    feature_key : str | None
    unit_key : str | None
    confidence : float
    """

    # --- build compact ontology summary ---
    ontology_view = []
    for feature_key, feature in ontology["features"].items():
        ontology_view.append({
            "feature_key": feature_key,
            "aliases": feature.get("aliases", []),
            "units": list(feature.get("unit_aliases", {}).keys())
        })

    prompt = f"""
You are interpreting a table column header from a scientific catalyst paper.

ONTOLOGY (read-only):
{json.dumps(ontology_view, indent=2)}

COLUMN HEADER:
"{column_name}"

TASK:
- Identify the feature_key and unit_key implied by the column header.
- Use ONLY the ontology provided.
- Ignore numeric values and experimental conditions.
- If the column does not match any ontology feature, return nulls.

RULES:
- Do NOT invent features.
- Do NOT invent units.
- Choose the closest matching feature and unit.
- If ambiguous or uncertain, return null.

Return JSON ONLY in this exact format:
{{
  "feature": "<feature_key or null>",
  "unit": "<unit_key or null>",
  "confidence": <number between 0 and 1>
}}
"""
    from agents.gemini_agent import GeminiAgent
    gemini_client = GeminiAgent(api_keys_path=api_keys_path)
    raw = gemini_client.ask(prompt)

    if not isinstance(raw, str) or not raw.strip():
        return None, None, 0.0

    raw = raw.strip()

    # Strip markdown if Gemini ignores instructions
    if "```" in raw:
        start = raw.find("```")
        end = raw.rfind("```")
        if end > start:
            raw = raw[start:end]
            raw = raw.replace("```json", "").replace("```", "").strip()

    try:
        result = json.loads(raw)
    except json.JSONDecodeError:
        return None, None, 0.0

    feature = result.get("feature")
    unit = result.get("unit")
    confidence = float(result.get("confidence", 0.0))

    if confidence < confidence_threshold:
        return None, None, confidence

    # Final safety check: must exist in ontology
    if feature not in ontology["features"]:
        return None, None, confidence

    if unit not in ontology["features"][feature]["unit_aliases"]:
        return None, None, confidence

    return feature, unit, confidence


import pandas as pd

def normalize_and_merge_features(df, column_info, ontology):
    """
    Convert all feature values to canonical units and merge columns
    representing the same feature. Columns without a unit or with an
    unknown feature are kept in the final result with their original
    values (no conversion).

    Parameters
    ----------
    df : pandas.DataFrame
    column_info : dict
        column_name -> {"feature": feature_key, "unit": unit_key}
    ontology : dict

    Returns
    -------
    normalized_df : pandas.DataFrame
        Contains converted/merged feature columns plus any columns without
        unit (or unknown feature) preserved as-is.
    logs : list[dict]
    """

    normalized = {}
    logs = []

    def _feature_column_name(feature):
        """Column name for a feature: 'feature (unit)' e.g. 'temperature (C)'."""
        if not feature or feature not in ontology.get("features", {}):
            return feature
        canonical_unit = ontology["features"][feature].get("canonical_unit", "")
        if canonical_unit:
            return f"{feature} ({canonical_unit})"
        return feature

    # First pass: initialize all features with NaN values (column name includes unit)
    for col, info in column_info.items():
        feature = info.get("feature")
        if feature and feature in ontology.get("features", {}):
            key = _feature_column_name(feature)
            if key not in normalized:
                normalized[key] = pd.Series([pd.NA] * len(df), index=df.index)

    # Second pass: process columns that exist in df
    for col, info in column_info.items():
        if col not in df.columns:
            # Log that this column wasn't in the dataframe
            logs.append({
                "column": col,
                "feature": info.get("feature"),
                "from_unit": info.get("unit"),
                "to_unit": info.get("unit"),
                "status": "skipped_column_not_in_dataframe"
            })
            continue

        feature = info.get("feature")
        unit = info.get("unit")

        # Skip columns with no feature (e.g. Gemini returned None) or feature not in ontology
        # Keep them in the final result with original values (no unit conversion)
        if feature is None or feature not in ontology.get("features", {}):
            logs.append({
                "column": col,
                "feature": feature,
                "from_unit": unit,
                "to_unit": unit,
                "status": "skipped_unknown_or_missing_feature"
            })
            normalized[col] = df[col]
            continue

        feat_ont = ontology["features"][feature]
        canonical_unit = feat_ont["canonical_unit"]
        conversions = feat_ont.get("conversions", {})
        # No unit conversion: keep column in final result with original values
        if unit is None or unit not in conversions:
            logs.append({
                "column": col,
                "feature": feature,
                "from_unit": unit,
                "to_unit": canonical_unit,
                "status": "skipped_missing_unit_conversion"
            })
            normalized[col] = df[col]
            continue

        conversion = conversions[unit]

        # --- convert values ---
        def convert(v):
            if pd.isna(v):
                return None
            try:
                v = float(v)
                if conversion["type"] == "linear":
                    return v * conversion["factor"]
                if conversion["type"] == "affine":
                    return v * conversion["scale"] + conversion["offset"]
                return v
            except Exception:
                return None

        converted = df[col].apply(convert)

        # --- merge into feature bucket (column name = feature + unit, e.g. "temperature (C)") ---
        key = _feature_column_name(feature)
        if key not in normalized:
            normalized[key] = converted
        else:
            # first non-null wins
            normalized[key] = normalized[key].combine_first(converted)

        logs.append({
            "column": col,
            "feature": feature,
            "from_unit": unit,
            "to_unit": canonical_unit,
            "status": "converted_and_merged"
        })

    normalized_df = pd.DataFrame(normalized)

    # Preserve original non-data / metadata columns from the input DataFrame.
    # Keep any column from the original df that is not one of the raw columns
    # listed in column_info (these are the detected data columns).
    for col in df.columns:
        if col not in column_info.keys() and col not in normalized_df.columns:
            try:
                normalized_df[col] = df[col].values
            except Exception:
                # Fallback: assign with reindexing if shapes differ
                normalized_df[col] = pd.Series(df[col].values, index=normalized_df.index)

    # Reorder: Catalyst first, then ontology features (with unit in name), then other columns
    catalyst_col = None
    for c in normalized_df.columns:
        if c and str(c).strip().lower() == "catalyst":
            catalyst_col = c
            break
    feature_names = list(ontology.get("features", {}).keys())
    feature_cols = [_feature_column_name(f) for f in feature_names if _feature_column_name(f) in normalized_df.columns]
    other_cols = [c for c in normalized_df.columns if c != catalyst_col and c not in feature_cols]
    desired_order = []
    if catalyst_col:
        desired_order.append(catalyst_col)
    desired_order.extend(feature_cols)
    desired_order.extend(other_cols)
    normalized_df = normalized_df[[c for c in desired_order if c in normalized_df.columns]]

    # Remove md_path and pdf_path from final result
    for drop_col in ["md_path", "pdf_path"]:
        if drop_col in normalized_df.columns:
            normalized_df = normalized_df.drop(columns=[drop_col], errors="ignore")

    return normalized_df, logs


import json

def check_table_relevance_with_gemini(df, caption: str, api_keys_path: str) -> dict:
    """
    Uses Gemini to:
    1) Decide if a table is about catalysts
    2) Decide if it contains quantitative properties
    3) Extract mentioned property names (free text)

    Ontology-free by design.
    """

    payload = {
        "caption": caption or "",
        "columns": list(df.columns),
        "sample_rows": df.head(3).astype(str).to_dict()
    }

    prompt = f"""
You are evaluating a table extracted from a scientific paper.

Tasks:
1. Decide whether the table is about catalysts or catalytic materials.
2. Decide whether the table reports quantitative material or catalyst properties.
3. List the names of the properties mentioned in the table (free text).

Rules:
- Use ONLY the provided caption, column headers, and sample rows.
- Do NOT infer properties that are not explicitly present.
- If unsure, respond "uncertain".

Table information:
Caption: {payload["caption"]}
Columns: {payload["columns"]}
Sample rows: {payload["sample_rows"]}

Respond strictly in JSON with this schema:

{{
  "is_catalyst_table": true | false | "uncertain",
  "has_quantitative_properties": true | false | "uncertain",
  "mentioned_properties": [],
  "confidence": "high" | "medium" | "low"
}}
"""

    try:
        from agents.gemini_agent import GeminiAgent
        gemini_client = GeminiAgent(api_keys_path)
        response_text = gemini_client.ask(prompt)
        response = extract_json_from_string(response_text)
    except Exception as e:
        print(f"[ERROR] Gemini relevance check failed: {e}")
        return {
            "accepted": False,
            "reason": "gemini_error",
            "error": str(e)
        }

    return response


import re
import json

def extract_json_from_string(text: str) -> dict:
    """
    Extracts the first JSON object from a string and parses it.
    """
    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        raise ValueError("No JSON object found in string")

    json_str = match.group(0)
    return json.loads(json_str)


def _parse_markdown_table_from_response(response_text):
    """
    Extract a markdown table from Gemini response and return list of dicts (one per row).
    Expected columns: Catalyst | HER/OER | Electrolyte | η (overpotential, mV) | I (current density, mA cm⁻²) | Tafel Slope (mV dec⁻¹) | Stability (duration & conditions)
    """
    def _cells(line):
        parts = [c.strip() for c in line.split("|")]
        if parts and parts[0] == "":
            parts = parts[1:]
        if parts and parts[-1] == "":
            parts = parts[:-1]
        return parts

    rows = []
    lines = [ln.strip() for ln in response_text.split("\n") if ln.strip()]
    table_lines = []
    for ln in lines:
        if "|" in ln:
            table_lines.append(ln)
        elif table_lines:
            break
    if not table_lines:
        return rows
    headers = _cells(table_lines[0])
    if not headers:
        return rows
    for ln in table_lines[1:]:
        if re.match(r"^[\s|\-:]+$", ln):
            continue
        cells = _cells(ln)
        while len(cells) < len(headers):
            cells.append("N/A")
        row = dict(zip(headers, cells[: len(headers)]))
        rows.append(row)
    return rows


def _contains_latex(s):
    """Return True if string looks like it contains LaTeX (e.g. $, \\, _, ^)."""
    if not s or not isinstance(s, str):
        return False
    return "$" in s or "\\" in s or "_{" in s or "^{" in s or ("_" in s and "}" in s)


def _convert_latex_to_plain_with_gemini(latex_strings, api_keys_path, batch_size=15):
    """
    Convert LaTeX strings to plain text (Unicode) using Gemini.
    Returns a list of converted strings in the same order; on API failure returns originals.
    """
    if not latex_strings:
        return []
    try:
        from agents.gemini_agent import GeminiAgent
        agent = GeminiAgent(api_keys_path)
    except Exception:
        return list(latex_strings)
    prompt_template = """Convert the following LaTeX to plain text using Unicode characters.
Preserve scientific meaning.
Do not explain.
"""
    result = []
    for i in range(0, len(latex_strings), batch_size):
        batch = latex_strings[i : i + batch_size]
        numbered = "\n".join(f"{j+1}) {t}" for j, t in enumerate(batch))
        prompt = prompt_template + "\n" + numbered + "\n\nOutput one converted line per number, same order."
        try:
            raw = agent.ask(prompt)
            lines = [ln.strip() for ln in raw.strip().split("\n") if ln.strip()]
            for j, orig in enumerate(batch):
                if j < len(lines):
                    line = lines[j]
                    if line.startswith(f"{j+1})") or line.startswith(f"{j+1}."):
                        line = line.split(")", 1)[-1].split(".", 1)[-1].strip()
                    result.append(line if (line and line != orig) else orig)
                else:
                    result.append(orig)
        except Exception:
            result.extend(batch)
    return result if len(result) == len(latex_strings) else list(latex_strings)


def _apply_latex_conversion_to_table_rows(table_rows, api_keys_path):
    """Replace LaTeX in cell values with plain text (Unicode) via Gemini. Modifies rows in place."""
    if not table_rows or not api_keys_path:
        return
    unique_latex = []
    seen = set()
    for row in table_rows:
        for k, v in row.items():
            if v and _contains_latex(v) and v not in seen:
                seen.add(v)
                unique_latex.append(v)
    if not unique_latex:
        return
    converted = _convert_latex_to_plain_with_gemini(unique_latex, api_keys_path)
    mapping = dict(zip(unique_latex, converted))
    for row in table_rows:
        for k in row:
            if row[k] in mapping:
                row[k] = mapping[row[k]]


def _drop_all_na_columns(rows, headers):
    """Return only headers that have at least one non-NA value across all rows."""
    if not rows or not headers:
        return list(headers)
    na_vals = {"", "n/a", "na", "N/A", "NA", None}
    def is_na(v):
        if v is None:
            return True
        s = (v if isinstance(v, str) else str(v)).strip()
        return not s or s in na_vals
    kept = []
    for h in headers:
        if any(not is_na(row.get(h, "N/A")) for row in rows):
            kept.append(h)
    return kept


def save_catalyst_result_to_csv(result_or_list, output_csv_path):
    """
    Parse a result dict (or list of result dicts) from check_md_catalyst_relevance_and_extract
    and save table_rows to a CSV file.

    Parameters
    ----------
    result_or_list : dict or list[dict]
        Single result dict with keys md_path, is_catalyst_relevant, table_rows;
        or a list of such dicts (e.g. from processing multiple MD files).
    output_csv_path : str
        Path to the output CSV. New file is created with header; existing file is appended to.

    Example
    -------
    >>> result = check_md_catalyst_relevance_and_extract("table_3.md", "data/gemini_keys.txt")
    >>> save_catalyst_result_to_csv(result, "results/catalyst_extracted.csv")
    >>> # Or multiple results:
    >>> save_catalyst_result_to_csv([result1, result2], "results/catalyst_extracted.csv")
    """
    import os
    import csv

    if isinstance(result_or_list, dict):
        results = [result_or_list]
    else:
        results = list(result_or_list)

    for result in results:
        if not result.get("is_catalyst_relevant") or not result.get("table_rows"):
            continue
        md_path = result["md_path"]
        rows = result["table_rows"]
        # Collect all column names from every row so no feature is dropped
        all_keys = []
        seen = set()
        for row in rows:
            for k in row.keys():
                if k not in seen:
                    seen.add(k)
                    all_keys.append(k)
        headers = all_keys if all_keys else list(rows[0].keys())
        headers = _drop_all_na_columns(rows, headers)
        pdf_path_val = result.get("pdf_path") or ""
        caption_val = result.get("caption") or ""
        write_header = not os.path.isfile(output_csv_path) or os.path.getsize(output_csv_path) == 0
        with open(output_csv_path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if write_header:
                w.writerow(["md_path", "pdf_path", "caption"] + headers)
            for row in rows:
                w.writerow([md_path, pdf_path_val, caption_val] + [row.get(h, "N/A") for h in headers])


def check_md_catalyst_relevance_and_extract(
    md_path: str,
    api_keys_path: str,
    output_csv_path="results/csv_tables/md_catalyst_table.csv",
    max_chars: int = 12000,
    caption: str = None,
    pdf_path: str = None,
) -> dict:
    """
    Read a markdown file, use Gemini to check catalyst relevancy and extract catalyst-specific data.
    If the content is not catalyst-relevant (no relation to catalysts/electrocatalysis/HER/OER etc.),
    the file is ignored: no table is extracted and nothing is written to CSV.

    When relevant: extracts a structured table and optionally writes to CSV (one row per table row).
    CSV includes columns: md_path, pdf_path, caption, then all extracted table columns.

    Parameters
    ----------
    md_path : str
        Path to the .md file.
    api_keys_path : str
        Path to Gemini API keys file (one key per line).
    output_csv_path : str, optional
        If set, append extracted table rows to this CSV.
    max_chars : int
        Max characters of MD content to send to Gemini (default 12000).
    caption : str, optional
        Table caption (e.g. "Table 1. Catalyst performance"). Added as a column in the output CSV.
    pdf_path : str, optional
        Path to the source PDF file. Added as a column in the output CSV.

    Returns
    -------
    dict
        Keys: is_catalyst_relevant (bool), table_rows (list of dicts), caption, pdf_path, raw_response, error (if any).
        When is_catalyst_relevant is False, table_rows is empty and no CSV is written.
    """
    import os
    import csv

    result = {
        "md_path": md_path,
        "pdf_path": pdf_path or "",
        "caption": caption or "",
        "is_catalyst_relevant": None,
        "table_rows": [],
        "raw_response": None,
        "error": None,
    }

    if not os.path.isfile(md_path):
        result["error"] = f"File not found: {md_path}"
        print(f"[check_md_catalyst] ERROR: {result['error']}")
        return result

    try:
        with open(md_path, "r", encoding="utf-8") as f:
            content = f.read()
    except Exception as e:
        result["error"] = str(e)
        print(f"[check_md_catalyst] ERROR reading file: {e}")
        return result

    if not content.strip():
        result["error"] = "Empty file"
        print(f"[check_md_catalyst] ERROR: Empty file {md_path}")
        return result

    markdown_text = content.strip()
    orig_len = len(markdown_text)
    if len(markdown_text) > max_chars:
        markdown_text = markdown_text[:max_chars] + "\n\n[... truncated ...]"
    print(f"[check_md_catalyst] Processing: {md_path} (content length: {orig_len} chars{' (truncated)' if orig_len > max_chars else ''})")

    prompt = f"""You are analyzing markdown from a scientific paper.

Step 1 – Relevancy: Decide if this content is about CATALYSTS or catalytic materials (e.g. electrocatalysis, HER, OER, ORR, photocatalysis, catalyst performance, overpotential, Tafel slope, current density for catalysis). If the content is a general table with no relation to catalysts or these topics (e.g. unrelated chemistry, non-catalytic data), it is NOT catalyst-relevant.

Step 2 – Output format:
- On the first line write exactly: CATALYST_RELEVANT: yes   OR   CATALYST_RELEVANT: no
- If and only if you wrote CATALYST_RELEVANT: yes, then on the following lines provide a structured markdown table.

Step 3 – Table columns (IMPORTANT: include every feature that appears in the source):
- Put these columns first, in this order: Catalyst | HER/OER (or type of reaction) | Electrolyte | η (overpotential, mV) | I (current density, mA cm⁻²) | Tafel Slope (mV dec⁻¹) | Stability (duration & conditions)
- Then add EVERY other measurable property or column that appears in the source table as additional columns. Do not drop any column. Examples of extra columns to include when present: onset potential, ECSA, TOF, loading (mg/cm²), pH, temperature, potential at 10 mA/cm², half-wave potential (E₁/₂), number of cycles, resistance, Faradaic efficiency, etc. If the source has a column header or a column of values, it must appear as a column in your output.
- If a value is not available for a cell, enter 'N/A'. Use | as column separators between cells.

If you wrote CATALYST_RELEVANT: no, do not include any table.

Markdown to analyze:
---
{markdown_text}
---
"""

    try:
        from agents.gemini_agent import GeminiAgent
        agent = GeminiAgent(api_keys_path)
        print(f"[check_md_catalyst] Calling Gemini...")
        raw = agent.ask(prompt)
        result["raw_response"] = raw

        # Parse first line: CATALYST_RELEVANT: yes | no
        is_relevant = False
        for line in raw.strip().split("\n"):
            line_stripped = line.strip()
            if "catalyst_relevant" in line_stripped.lower():
                after_colon = line_stripped.split(":", 1)[-1].strip().lower() if ":" in line_stripped else ""
                is_relevant = after_colon.startswith("yes")
                break
        result["is_catalyst_relevant"] = is_relevant

        if not is_relevant:
            print(f"[check_md_catalyst] Ignored: not catalyst-relevant (no table extracted, no CSV).")
            return result

        # Parse table from the rest of the response (skip first line if it's the relevancy line)
        table_text = raw
        for line in raw.strip().split("\n"):
            if "catalyst_relevant" in line.lower():
                table_text = raw.replace(line, "", 1).strip()
                break
        result["table_rows"] = _parse_markdown_table_from_response(table_text)
        n_rows = len(result["table_rows"])
        print(f"[check_md_catalyst] Gemini done. Parsed table: {n_rows} row(s).")
        if n_rows:
            cols = list(result["table_rows"][0].keys())
            print(f"[check_md_catalyst] Columns: {cols}")
    except Exception as e:
        result["error"] = str(e)
        print(f"[check_md_catalyst] ERROR from Gemini: {e}")
        return result

    # Optional: write extracted table rows to CSV (only when catalyst-relevant and we have rows)
    pdf_path_val = result.get("pdf_path") or ""
    caption_val = result.get("caption") or ""
    if output_csv_path and result["table_rows"]:
        # Convert LaTeX in cell values (and caption) to plain text (Unicode) before saving
        _apply_latex_conversion_to_table_rows(result["table_rows"], api_keys_path)
        if caption_val and _contains_latex(caption_val):
            try:
                from agents.gemini_agent import GeminiAgent
                agent = GeminiAgent(api_keys_path)
                prompt = "Convert the following LaTeX to plain text using Unicode characters.\nPreserve scientific meaning.\nDo not explain.\n\n" + caption_val
                caption_val = (agent.ask(prompt) or caption_val).strip()
            except Exception:
                pass
        # Collect all column names from every row so no feature is dropped (some rows may have extra columns)
        all_keys = []
        seen = set()
        for row in result["table_rows"]:
            for k in row.keys():
                if k not in seen:
                    seen.add(k)
                    all_keys.append(k)
        headers = all_keys if all_keys else list(result["table_rows"][0].keys())
        # Remove columns where every value is N/A before saving
        headers = _drop_all_na_columns(result["table_rows"], headers)
        write_header = not os.path.isfile(output_csv_path) or os.path.getsize(output_csv_path) == 0
        with open(output_csv_path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if write_header:
                w.writerow(["md_path", "pdf_path", "caption"] + headers)
            for row in result["table_rows"]:
                row_cells = [result["md_path"], pdf_path_val, caption_val] + [row.get(h, "N/A") for h in headers]
                w.writerow(row_cells)
        print(f"[check_md_catalyst] Wrote {len(result['table_rows'])} row(s) to CSV ({len(headers)} columns): {output_csv_path}")
    elif output_csv_path and not result["table_rows"] and result.get("is_catalyst_relevant"):
        # Catalyst-relevant but no table parsed: optional placeholder (same as before)
        default_headers = ["Catalyst", "HER/OER", "Electrolyte", "η (overpotential, mV)", "I (current density, mA cm⁻²)", "Tafel Slope (mV dec⁻¹)", "Stability (duration & conditions)"]
        write_header = not os.path.isfile(output_csv_path) or os.path.getsize(output_csv_path) == 0
        with open(output_csv_path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if write_header:
                w.writerow(["md_path", "pdf_path", "caption"] + default_headers)
            w.writerow([result["md_path"], pdf_path_val, caption_val] + ["N/A"] * len(default_headers))
        print(f"[check_md_catalyst] No table parsed; wrote 1 placeholder row to CSV: {output_csv_path}")
    # When is_catalyst_relevant is False we do not write anything to CSV.

    return result