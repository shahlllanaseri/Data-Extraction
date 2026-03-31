import argparse
import re
import pandas as pd
import json
from pathlib import Path

from agents.gemini_agent import GeminiAgent
from agents.openai_agent import OpenAIAgent

# Set in run(); used by compare_columns and convert_units_llm
agent = None


def _get_llm_agent(api_keys_path: str, llm_provider: str = "gemini"):
    """Return Gemini or OpenAI agent from agents folder. api_keys_path: path to keys file."""
    provider = (llm_provider or "gemini").strip().lower()
    if provider == "openai":
        return OpenAIAgent(api_keys_path)
    return GeminiAgent(api_keys_path)


############################################
# CONDITION EXTRACTION
############################################

def _extract_condition_number(col_name):

    if not col_name:
        return None

    m = re.search(r"(\d+(?:\.\d+)?)\s*mA\s*[/\s]*cm", str(col_name), re.IGNORECASE)

    if m:
        return m.group(1)

    return None


############################################
# JSON PARSER
############################################

def _parse_json_from_response(content):

    if content is None:
        return None

    raw = content.strip()

    if not raw:
        return None

    if "```" in raw:
        start = raw.find("```")
        end = raw.rfind("```")

        if end > start:
            raw = raw[start:end]
            raw = raw.replace("```json", "").replace("```", "").strip()

    i0 = raw.find("{")
    i1 = raw.rfind("}")

    if i0 == -1 or i1 <= i0:
        return None

    try:
        return json.loads(raw[i0:i1 + 1])
    except:
        return None


############################################
# LLM COLUMN COMPARISON
############################################

def compare_columns(col1, col2):

    prompt = f"""
You are analyzing column names from scientific tables in catalysis and electrochemistry papers.

Column 1: {col1}
Column 2: {col2}

Extract:

feature, unit, condition

Two columns are the SAME feature only if the property and condition are identical.

Return JSON only:

{{
 "column1": {{"feature": "", "unit": "", "condition": ""}},
 "column2": {{"feature": "", "unit": "", "condition": ""}},
 "same_feature": true
}}
"""

    if agent is None:
        result = None
    else:
        raw = agent.ask(prompt)
        content = raw if (raw and raw.strip()) else None
        result = _parse_json_from_response(content)

    if result is None:
        return {
            "column1": {"feature": None, "unit": None, "condition": None},
            "column2": {"feature": None, "unit": None, "condition": None},
            "same_feature": False
        }

    return result


############################################
# LLM UNIT CONVERSION
############################################

def convert_units_llm(value, from_unit, to_unit):

    prompt = f"""
Convert this value.

Value: {value}
From unit: {from_unit}
To unit: {to_unit}

Return JSON:

{{"converted_value": number}}
"""

    if agent is None:
        content = None
    else:
        raw = agent.ask(prompt)
        content = raw if (raw and raw.strip()) else None
    result = _parse_json_from_response(content)

    if result is None:
        return None

    try:
        return float(result["converted_value"])
    except:
        return None


############################################
# SERIES CONVERSION
############################################

def _has_unit(u):
    """True if unit is present and not empty/NA."""
    if u is None:
        return False
    s = str(u).strip().upper()
    return bool(s) and s != "NA" and s != "N/A"


def convert_series(series, from_unit, to_unit):
    """Convert series from from_unit to to_unit. If units missing or same, return series as-is (no LLM)."""
    if not _has_unit(from_unit) or not _has_unit(to_unit):
        return series.copy()
    if str(from_unit).strip().upper() == str(to_unit).strip().upper():
        return series.copy()

    converted = []
    for v in series:
        if pd.isna(v):
            converted.append(None)
            continue
        try:
            v = float(v)
        except Exception:
            converted.append(None)
            continue
        new_val = convert_units_llm(v, from_unit, to_unit)
        converted.append(new_val)

    return pd.Series(converted)


############################################
# COLUMN NORMALIZER
############################################

class ColumnNormalizer:

    def __init__(self):
        self.normalized_columns = {}

    def should_merge_columns(self, col_new, col_existing):

        result = compare_columns(col_new, col_existing)

        same_feature = result.get("same_feature", False)

        if not same_feature:
            return False, None, None

        col1 = result.get("column1", {})
        col2 = result.get("column2", {})

        feature1 = col1.get("feature")
        feature2 = col2.get("feature")

        unit1 = col1.get("unit")
        unit2 = col2.get("unit")

        if feature1 and feature2 and feature1.lower() != feature2.lower():
            return False, None, None

        cond_new = _extract_condition_number(col_new)
        cond_existing = _extract_condition_number(col_existing)

        if cond_new and cond_existing:

            try:
                if float(cond_new) != float(cond_existing):
                    return False, None, None
            except:
                if cond_new != cond_existing:
                    return False, None, None

        return True, unit1, unit2

    def process(self, df):

        for col in df.columns:

            print("Processing:", col)

            column_data = df[col]

            matched = False

            for existing_col in list(self.normalized_columns.keys()):

                print("Comparing with:", existing_col)

                should_merge, unit_new, unit_existing  = self.should_merge_columns(col, existing_col)

                if should_merge:
                    # When column has no unit (or same unit), merge raw values; else convert then merge
                    converted_series = convert_series(
                        column_data,
                        unit_new,
                        unit_existing
                    )
                    merged = self.normalized_columns[existing_col].combine_first(
                        converted_series
                    )

                    self.normalized_columns[existing_col] = merged

                    matched = True

                    print("Merged with:", existing_col)

                    break

            if not matched:

                self.normalized_columns[col] = column_data

                print("Created new column")

        return pd.DataFrame(self.normalized_columns)


############################################
# NON-FEATURE COLUMNS (not checked by LLM; order in output)
############################################

def _non_feature_column_names():
    """Column names that are not features: Catalyst, md_path, doi, caption. Case-insensitive match."""
    return {"catalyst", "md_path", "doi", "caption"}


def _is_non_feature(col_name):
    """True if column is Catalyst, md_path, doi, or caption (not a feature, do not send to normalizer)."""
    if not col_name:
        return False
    return str(col_name).strip().lower() in _non_feature_column_names()


def _get_non_feature_cols(df):
    """Return (catalyst_col, md_path_col, doi_col, caption_col) by name match. md_path is not included in output."""
    catalyst = md_path = doi = caption = None
    for c in df.columns:
        if c is None:
            continue
        lower = str(c).strip().lower()
        if lower == "catalyst":
            catalyst = c
        elif lower == "md_path":
            md_path = c
        elif lower == "doi":
            doi = c
        elif lower == "caption":
            caption = c
    return catalyst, md_path, doi, caption


def _build_result(df, normalized_df, catalyst_col, doi_col, caption_col):
    """Order: Catalyst (first) | feature columns | doi | caption. md_path is omitted from output."""
    ordered = []
    if catalyst_col and catalyst_col in df.columns:
        ordered.append(catalyst_col)
    for c in normalized_df.columns:
        ordered.append(c)
    if doi_col and doi_col in df.columns:
        ordered.append(doi_col)
    if caption_col and caption_col in df.columns:
        ordered.append(caption_col)
    out = pd.DataFrame(index=df.index)
    for c in ordered:
        if c in normalized_df.columns:
            out[c] = normalized_df[c].values
        else:
            out[c] = df[c].values
    return out[ordered]


############################################
# MAIN PIPELINE
############################################

def run(api_keys_path, input_path, output_path, llm_provider: str = "gemini"):
    """
    Run normalization on a merged CSV. Can be called from process_pdf_zip or other scripts.
    api_keys_path, input_path, output_path: Path or str.
    llm_provider: "gemini" or "openai" (uses agents from agents folder).
    """
    global agent
    api_keys_path = Path(api_keys_path)
    input_path = Path(input_path)
    output_path = Path(output_path)
    if not api_keys_path.exists():
        raise FileNotFoundError(f"API key file not found: {api_keys_path}")
    agent = _get_llm_agent(str(api_keys_path), llm_provider)
    print(f"Using LLM: {llm_provider}")
    print("Loading CSV...")
    df = pd.read_csv(input_path)
    catalyst_col, md_path_col, doi_col, caption_col = _get_non_feature_cols(df)
    feature_cols = [c for c in df.columns if not _is_non_feature(c)]
    df_features = df[feature_cols]
    normalizer = ColumnNormalizer()
    normalized_df = normalizer.process(df_features)
    result = _build_result(df, normalized_df, catalyst_col, doi_col, caption_col)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    print("Finished normalization. Column order: Catalyst | features | doi | caption (md_path removed from output)")
    return output_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("api_keys_path", type=Path)
    parser.add_argument("-i", "--input", type=Path, default="tables.csv")
    parser.add_argument("-o", "--output", type=Path, default="normalized_tables.csv")
    parser.add_argument("-p", "--provider", type=str, default="gemini", choices=["gemini", "openai"],
                        help="LLM provider: gemini or openai (default: gemini)")
    args = parser.parse_args()
    run(args.api_keys_path, args.input, args.output, llm_provider=args.provider)


if __name__ == "__main__":
    main()