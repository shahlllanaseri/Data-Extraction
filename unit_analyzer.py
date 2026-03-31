from typing import List

from agents.gemini_agent import GeminiAgent
from agents.openai_agent import OpenAIAgent


def _get_llm_agent(api_keys_path: str, llm_provider: str = "gemini"):
    """
    Factory for LLM agents used in this module.

    Parameters
    ----------
    api_keys_path : str
        Path to a plaintext file containing API keys (one per line).
    llm_provider : str
        Which backend to use: \"gemini\" or \"openai\".
    """
    provider = (llm_provider or "gemini").lower()
    if provider == "openai":
        return OpenAIAgent(api_keys_path)
    # Default: Gemini
    return GeminiAgent(api_keys_path)


def classify_columns_by_ontology(column_names, ontology, api_keys_path, llm_provider: str = "gemini"):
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

    # Instantiate the LLM agent once per call for efficiency
    agent = _get_llm_agent(api_keys_path, llm_provider)

    for col in column_names:
        prompt = f"""
You are classifying a table column header.

Ontology features (and their aliases):
{ontology_view}

Column header:
"{col}"

Rules:
- Ignore only unit symbols (mV, V, etc.). Do NOT ignore conditions.
- Conditions matter: if the header specifies a condition (e.g. current density "5 mA/cm2", "10 mA/cm2", "20 mA/cm2"), it must match an alias that refers to the SAME condition. "Overpotential at 5 mA/cm2" does NOT match a feature whose aliases only mention "10 mA/cm2".
- Match ONLY when the header matches both the feature meaning AND any stated condition in the ontology.
- If it matches any feature/alias (including condition), answer YES. If it matches none, or the condition differs, answer NO.
- Do NOT invent new features.

Return ONLY one word:
YES or NO
"""

        llm_answer = (agent.ask(prompt) or "").upper()

        if llm_answer == "YES":
            known_features.append(col)
        else:
            unknown_features.append(col)

    return known_features, unknown_features



def gemini_create_new_feature(column_name, ontology, api_keys_path, llm_provider: str = "gemini"):

    prompt = f"""
You are expanding a scientific feature ontology.

Existing ontology features:
{list(ontology["features"].keys())}

COLUMN HEADER:
"{column_name}"

TASK:
Create a new ontology entry for the feature represented in the column.

RULES:
- Extract the core feature name
- Identify its canonical unit
- Provide aliases if obvious
- Do NOT duplicate an existing feature

Return JSON:

{{
  "canonical_name": "",
  "aliases": [],
  "canonical_unit": "",
  "unit_aliases": {{
      "<unit>": ["<alias1>", "<alias2>"]
  }},
  "conversions": {{
      "<unit>": {{ "type": "linear", "factor": 1.0 }}
  }}
}}
"""

    agent = _get_llm_agent(api_keys_path, llm_provider)
    raw = agent.ask(prompt)

    try:
        feature = json.loads(raw)
    except:
        return None

    return feature


import json

def gemini_detect_feature_and_unit(
    column_name,
    ontology,
    api_keys_path,
    confidence_threshold: float = 0.8,
    llm_provider: str = "gemini",
):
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
    agent = _get_llm_agent(api_keys_path, llm_provider)
    raw = agent.ask(prompt)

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

    feat_ont = ontology["features"][feature]
    unit_aliases = feat_ont.get("unit_aliases", {})
    canonical_unit = feat_ont.get("canonical_unit")
    # Unitless features (canonical_unit "NA" or empty unit_aliases): accept unit None
    if canonical_unit == "NA" or not unit_aliases:
        return feature, None, confidence
    if unit not in unit_aliases:
        return None, None, confidence

    return feature, unit, confidence


import pandas as pd

import re

def extract_qualifiers_from_column(col_name: str) -> dict:
    """
    Extract experimental qualifiers from a column header.
    Currently supports current density and potential.
    """
    qualifiers = {}

    # current density: e.g. "10 mA cm-2"
    m = re.search(r"(\d+(?:\.\d+)?)\s*mA\s*cm", col_name, re.IGNORECASE)
    if m:
        qualifiers["current_density"] = f"{m.group(1)} mA cm-2"

    # potential: e.g. "@ 1.6 V"
    m = re.search(r"@\s*(\d+(?:\.\d+)?)\s*V", col_name)
    if m:
        qualifiers["potential"] = f"{m.group(1)} V"

    return qualifiers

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

    def _feature_column_name(feature, qualifiers, ontology):
        """
        Build a unique column name from feature + qualifiers.
        Example:
        overpotential (mV) @ 10 mA cm-2
        Unitless features (canonical_unit "NA") get no unit in the name.
        """
        canonical_unit = ontology["features"][feature].get("canonical_unit", "")
        if not canonical_unit or str(canonical_unit).upper() == "NA":
            base = feature
        else:
            base = f"{feature} ({canonical_unit})"

        if not qualifiers:
            return base

        suffix = []
        for k, v in qualifiers.items():
            suffix.append(f"{v}")

        return base + " @ " + ", ".join(suffix)

    # First pass: initialize all features with NaN values (column name includes unit)
    for col, info in column_info.items():
        feature = info.get("feature")
        if feature and feature in ontology.get("features", {}):
            qualifiers = extract_qualifiers_from_column(col)
            key = _feature_column_name(feature, qualifiers, ontology)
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
        qualifiers = extract_qualifiers_from_column(col)
        key = _feature_column_name(feature, qualifiers, ontology)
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
    feature_cols = []
    for f in feature_names:
        base = _feature_column_name(f, {}, ontology)
        for c in normalized_df.columns:
            if c == base or (str(c).startswith(base + " @ ")):
                feature_cols.append(c)
                break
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

def check_table_relevance_with_gemini(df, caption: str, api_keys_path: str, llm_provider: str = "gemini") -> dict:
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
        agent = _get_llm_agent(api_keys_path, llm_provider)
        response_text = agent.ask(prompt)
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
    """Return True if string looks like it contains LaTeX markup."""
    if not s or not isinstance(s, str):
        return False
    # Common LaTeX signals: math delimiters, commands, and scripted expressions.
    if "$" in s:
        return True
    if "\\(" in s or "\\)" in s or "\\[" in s or "\\]" in s:
        return True
    if "\\" in s and re.search(r"\\[a-zA-Z]+", s):
        return True
    if "_{" in s or "^{" in s:
        return True
    # Sometimes LLMs/papers use lightweight LaTeX-like scripts without braces (e.g. cm^-2, 10^3)
    if re.search(r"\^\-?\d", s) or re.search(r"_[0-9]", s):
        return True
    return False


def _convert_latex_to_plain_with_gemini(
    latex_strings,
    api_keys_path,
    llm_provider: str = "gemini",
    batch_size: int = 15,
):
    """
    Convert LaTeX strings to plain text (Unicode) using Gemini.
    Returns a list of converted strings in the same order; on API failure returns originals.
    """
    if not latex_strings:
        return []
    try:
        agent = _get_llm_agent(api_keys_path, llm_provider)
    except Exception:
        return list(latex_strings)
    prompt_template = """Convert the following LaTeX snippets into plain human-readable text.

Requirements:
- **Do NOT return LaTeX markup.** The output must not contain `$`, `\\`, `_{`, `^{`, or LaTeX commands like `\\alpha`, `\\mathrm{}`, `\\text{}`.
- Replace LaTeX symbols with Unicode or plain text equivalents (e.g., `\\alpha` → `α`, `\\times` → `×`, `\\text{mA cm^{-2}}` → `mA cm⁻²`).
- Flatten subscripts/superscripts into readable Unicode or plain expressions (e.g., `j_{10}` → `j₁₀` or `j10`; `E_{1/2}` → `E₁/₂`).
- Remove surrounding math delimiters like `$...$`, `\\(...\\)`, `\\[...\\]`.
- Preserve scientific meaning and units.
- Do NOT add explanations or extra text.

For each numbered input line, output exactly **one** converted line in the same order, with no numbering and no LaTeX.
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


def _apply_latex_conversion_to_table_rows(table_rows, api_keys_path, llm_provider: str = "gemini"):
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
    converted = _convert_latex_to_plain_with_gemini(unique_latex, api_keys_path, llm_provider=llm_provider)
    mapping = dict(zip(unique_latex, converted))
    for row in table_rows:
        for k in row:
            if row[k] in mapping:
                row[k] = mapping[row[k]]


def _apply_latex_conversion_to_table_headers(table_rows, api_keys_path, llm_provider: str = "gemini"):
    """
    Convert LaTeX that appears in markdown table headers (dict keys) into plain text.
    Modifies rows in place by renaming keys.
    """
    if not table_rows or not api_keys_path:
        return
    headers = list(table_rows[0].keys())
    latex_headers = [h for h in headers if _contains_latex(h)]
    if not latex_headers:
        return
    converted = _convert_latex_to_plain_with_gemini(latex_headers, api_keys_path, llm_provider=llm_provider)
    header_map = dict(zip(latex_headers, converted))

    # Avoid collisions if two headers convert to the same string
    used = set()
    final_map = {}
    for old in headers:
        new = header_map.get(old, old)
        base = new
        suffix = 2
        while new in used:
            new = f"{base}_{suffix}"
            suffix += 1
        used.add(new)
        final_map[old] = new

    for i, row in enumerate(table_rows):
        new_row = {}
        for k, v in row.items():
            new_row[final_map.get(k, k)] = v
        table_rows[i] = new_row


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
                # Use "doi" column if DOI available, otherwise "pdf_path"
                if doi_val:
                    w.writerow(["md_path", "doi", "caption"] + headers)
                else:
                    w.writerow(["md_path", "pdf_path", "caption"] + headers)
            for row in rows:
                if doi_val:
                    w.writerow([md_path, identifier_val, caption_val] + [row.get(h, "N/A") for h in headers])
                else:
                    w.writerow([md_path, identifier_val, caption_val] + [row.get(h, "N/A") for h in headers])


def check_md_catalyst_relevance_and_extract(
    md_path: str,
    api_keys_path: str,
    output_csv_path="results/csv_tables/md_catalyst_table.csv",
    max_chars: int = 12000,
    caption: str = None,
    pdf_path: str = None,
    llm_provider: str = "gemini",
    doi: str = None,
) -> dict:
    """
    Read a markdown file, use Gemini to check catalyst relevancy and extract catalyst-specific data.
    If the content is not catalyst-relevant (no relation to catalysts/electrocatalysis/HER/OER etc.),
    the file is ignored: no table is extracted and nothing is written to CSV.

    When relevant: extracts a structured table and optionally writes to CSV (one row per table row).
    CSV includes columns: md_path, doi (or pdf_path if DOI not found), caption, then all extracted table columns.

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
        Path to the source PDF file. If DOI is provided, it will be used instead of pdf_path.

    Returns
    -------
    dict
        Keys: is_catalyst_relevant (bool), table_rows (list of dicts), caption, pdf_path, raw_response, error (if any).
        When is_catalyst_relevant is False, table_rows is empty and no CSV is written.
    """
    import os
    import csv

    # Use DOI if provided, otherwise fall back to pdf_path
    identifier = doi if doi else (pdf_path or "")
    
    result = {
        "md_path": md_path,
        "pdf_path": pdf_path or "",
        "doi": doi or "",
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
    '''prompt = f"""You are analyzing markdown from a scientific paper.

Step 1 – Relevancy:
Decide if this content is about CATALYSTS or catalytic materials
(e.g. electrocatalysis, HER, OER, ORR, photocatalysis, catalyst performance,
overpotential, Tafel slope, current density for catalysis).

If the content is a general table with no relation to catalysts or these topics
(e.g. unrelated chemistry, non-catalytic data), it is NOT catalyst-relevant.

Step 2 – Output format:
- On the first line write exactly:
  CATALYST_RELEVANT: yes
  OR
  CATALYST_RELEVANT: no
- If and only if you wrote CATALYST_RELEVANT: yes, then on the following lines
  provide a structured markdown table.

Step 3 – Table columns (STRICT):
- Your output table MUST include ONLY columns that are directly related to:
  catalyst identity, catalytic performance, or catalytic testing conditions.

- Put these columns first, in this order (ONLY if they exist in the source):
  Catalyst | Reaction (HER/OER/ORR/etc.) | Electrolyte | η (overpotential, mV) |
  I (current density, mA cm⁻²) | Tafel Slope (mV dec⁻¹) |
  Stability (duration & conditions)

- Then add other measurable catalytic properties ONLY if they are explicitly
  present in the source table AND relevant to catalytic testing.
  Examples (only when present and relevant):
  onset potential, ECSA, TOF, loading (mg/cm²), pH, temperature,
  potential at 10 mA cm⁻², half-wave potential (E₁⁄₂),
  number of cycles, resistance, Faradaic efficiency.

- HARD EXCLUSION RULE:
  The following columns MUST NEVER be included, even if they appear in the source:
  Ref, Refs, Reference, References, Citation, Notes, Footnotes.

NOT allowed:
- Guessing based on catalyst composition
- Guessing based on electrolyte alone
- Guessing based on common literature practice

Formatting rules:
- Output a PLAIN TEXT markdown table only.
- Use | as column separators.
- Do NOT output LaTeX.
- Convert LaTeX-style symbols to readable Unicode without changing meaning:
  - cm^-2 → cm⁻²
  - mA cm^-2 → mA cm⁻²
  - E_1/2 → E₁⁄₂
  - η → η
- Do NOT output dollar signs ($), backslashes, or LaTeX commands.

If you wrote CATALYST_RELEVANT: no, do not include any table.

Markdown to analyze:
---
{markdown_text}
---
""" '''

    '''prompt = f"""You are analyzing markdown from a scientific paper.

Step 1 – Relevancy:
Decide if this content is about CATALYSTS or catalytic materials
(e.g. electrocatalysis, HER, OER, ORR, photocatalysis, catalyst performance,
overpotential, Tafel slope, current density for catalysis).

If the content is a general table with no relation to catalysts or these topics
(e.g. unrelated chemistry, non-catalytic data), it is NOT catalyst-relevant.

Step 2 – Output format:
- On the first line write exactly:
  CATALYST_RELEVANT: yes
  OR
  CATALYST_RELEVANT: no
- If and only if you wrote CATALYST_RELEVANT: yes, then on the following lines
  provide a structured markdown table.

Step 3 – Table columns (STRICT):
- Your output table MUST include ONLY columns that are directly related to:
  catalyst identity, catalytic performance, or catalytic testing conditions.

- Put these columns first, in this order (ONLY if they exist in the source):
  Catalyst | Reaction (HER/OER/ORR/etc.)

- Then add other measurable catalytic properties ONLY if they are explicitly
  present in the source table AND relevant to catalytic testing.
  Examples (only when present and relevant):
  onset potential, ECSA, TOF, loading (mg/cm²), pH, temperature,
  potential at 10 mA cm⁻², half-wave potential (E₁⁄₂),
  number of cycles, resistance, Faradaic efficiency.

- HARD EXCLUSION RULE:
  The following columns MUST NEVER be included, even if they appear in the source:
  Ref, Refs, Reference, References, Citation, Notes, Footnotes.

NOT allowed:
- Guessing based on catalyst composition
- Guessing based on electrolyte alone
- Guessing based on common literature practice

Formatting rules:
- Output a PLAIN TEXT markdown table only.
- Use | as column separators.
- Do NOT output LaTeX.
- Convert LaTeX-style symbols to readable Unicode without changing meaning:
  - cm^-2 → cm⁻²
  - mA cm^-2 → mA cm⁻²
  - E_1/2 → E₁⁄₂
  - η → η
- Do NOT output dollar signs ($), backslashes, or LaTeX commands.

If you wrote CATALYST_RELEVANT: no, do not include any table.

Markdown to analyze:
---
{markdown_text}
---
"""'''
    prompt = f"""You are analyzing markdown from a scientific paper.

Step 1 – Relevancy:
Decide if this content is about CATALYSTS or catalytic materials
(e.g. electrocatalysis, HER, OER, ORR, photocatalysis, catalyst performance,
overpotential, Tafel slope, current density for catalysis).

If the content is a general table with no relation to catalysts or these topics
(e.g. unrelated chemistry, structural characterization only, synthesis-only data,
non-catalytic materials data), it is NOT catalyst-relevant.

Step 2 – Output format:
- On the first line write exactly:
  CATALYST_RELEVANT: yes
  OR
  CATALYST_RELEVANT: no

- If and only if you wrote CATALYST_RELEVANT: yes,
  then on the following lines provide a structured markdown table.

Step 3 – Table columns (STRICT):

- Put these columns first, in this order (ONLY if they exist in the source):
  Catalyst | Reaction (HER/OER/ORR/etc.)

Your output table MUST include ONLY columns that satisfy at least one of the following:

1) Catalyst identity  
   (e.g., catalyst name, composition, material label)

2) Reaction type  
   (e.g., HER, OER, ORR, CO2RR, etc.)

3) Experimental testing conditions directly used to evaluate catalytic activity  
   Examples include:
   - electrolyte
   - pH
   - temperature
   - applied potential
   - current density
   - mass loading / catalyst loading
   - scan rate
   - number of cycles
   - testing duration
   - stability test conditions

4) Quantitative electrochemical or catalytic performance metrics  
   This includes ANY measurable numeric quantity that directly evaluates
   catalytic activity or electrochemical behavior.

GENERAL INCLUSION PRINCIPLE:
If a column contains a numeric value that directly measures, evaluates,
or characterizes catalytic performance or electrochemical behavior,
it MUST be included.

Examples of such metrics include (but are NOT limited to):
- overpotential (η)
- current density
- exchange current density
- Tafel slope
- mass activity
- specific activity
- turnover frequency (TOF)
- electrochemical surface area (ECSA)
- double-layer capacitance (Cdl)
- charge-transfer resistance (Rct)
- onset potential
- half-wave potential (E₁⁄₂)
- Faradaic efficiency
- stability metrics

Do NOT exclude a column simply because it is not explicitly listed above.
Use the general inclusion principle.

Column ordering rules:
- Put these columns first, in this order, ONLY if they exist:
  Catalyst | Reaction

- Then include other valid columns that satisfy the rules above.

HARD EXCLUSION RULE:
The following columns MUST NEVER be included, even if they appear in the source:
Ref, Refs, Reference, References, Citation, Notes, Footnotes.

NOT allowed:
- Guessing reaction type based on catalyst composition
- Guessing values not explicitly present
- Inferring missing metrics from literature norms
- Adding columns not present in the source table

Formatting rules:
- Output a PLAIN TEXT markdown table only.
- Use | as column separators.
- Do NOT output LaTeX.
- Convert LaTeX-style symbols to readable Unicode without changing meaning:
  - cm^-2 → cm⁻²
  - mA cm^-2 → mA cm⁻²
  - E_1/2 → E₁⁄₂
  - η → η
- Do NOT output dollar signs ($), backslashes, or LaTeX commands.

If you wrote CATALYST_RELEVANT: no,
do NOT include any table.

Markdown to analyze:
---
{markdown_text}
---
"""

    try:
        agent = _get_llm_agent(api_keys_path, llm_provider)
        print(f"[check_md_catalyst] Calling LLM provider='{llm_provider}'...")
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
    doi_val = result.get("doi") or ""
    pdf_path_val = result.get("pdf_path") or ""
    # Use DOI if available, otherwise pdf_path
    identifier_val = doi_val if doi_val else pdf_path_val
    caption_val = result.get("caption") or ""
    if output_csv_path and result["table_rows"]:
        # Convert LaTeX in cell values (and caption) to plain text (Unicode) before saving
        _apply_latex_conversion_to_table_headers(result["table_rows"], api_keys_path, llm_provider=llm_provider)
        _apply_latex_conversion_to_table_rows(result["table_rows"], api_keys_path, llm_provider=llm_provider)
        if caption_val and _contains_latex(caption_val):
            try:
                agent = _get_llm_agent(api_keys_path, llm_provider)
                prompt_latex = (
                    "Convert the following LaTeX caption into plain human-readable text.\n"
                    "\n"
                    "Requirements:\n"
                    "- Do NOT return LaTeX markup. The output must not contain `$`, `\\\\`, `_{`, `^{`, or LaTeX commands like `\\\\alpha`, `\\\\mathrm{}`, `\\\\text{}`.\n"
                    "- Replace LaTeX symbols with Unicode or plain text equivalents (e.g., `\\\\alpha` → `α`, `\\\\times` → `×`, `\\\\text{mA cm^{-2}}` → `mA cm⁻²`).\n"
                    "- Flatten subscripts/superscripts into readable Unicode or plain expressions.\n"
                    "- Remove math delimiters like `$...$`, `\\\\(...\\\\)`, `\\\\[...\\\\]`.\n"
                    "- Preserve scientific meaning and units.\n"
                    "- Do NOT add explanations or extra text.\n"
                    "\n"
                    "Caption:\n"
                    f"{caption_val}\n"
                )
                caption_val = (agent.ask(prompt_latex) or caption_val).strip()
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
                if doi_val:
                    w.writerow(["md_path", "doi", "caption"] + default_headers)
                else:
                    w.writerow(["md_path", "pdf_path", "caption"] + default_headers)
            if doi_val:
                w.writerow([result["md_path"], identifier_val, caption_val] + ["N/A"] * len(default_headers))
            else:
                w.writerow([result["md_path"], identifier_val, caption_val] + ["N/A"] * len(default_headers))
        print(f"[check_md_catalyst] No table parsed; wrote 1 placeholder row to CSV: {output_csv_path}")
    # When is_catalyst_relevant is False we do not write anything to CSV.

    return result