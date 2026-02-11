import json
import re
import unicodedata
import pandas as pd

# --------------------------------------------------
# NON-feature keywords
# --------------------------------------------------
NON_FEATURE_KEYWORDS = [
    "catalyst", "sample", "material", "name", "id",
    "label", "ref", "reference", "note", "comment",
    "method", "support", "composition",
    "source", "path", "file", "pdf", "caption"
]

# --------------------------------------------------
# Utilities
# --------------------------------------------------
def clean_header(text):
    text = unicodedata.normalize("NFKD", str(text))
    text = text.lower()
    text = re.sub(r"[()]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def numeric_ratio(series):
    numeric = 0
    total = 0
    for v in series:
        if pd.isna(v):
            continue
        total += 1
        try:
            float(v)
            numeric += 1
        except (ValueError, TypeError):
            pass
    return numeric / total if total else 0.0


def is_feature_column(col_name, series, min_numeric_ratio=0.6):
    clean = clean_header(col_name)
    if any(k in clean for k in NON_FEATURE_KEYWORDS):
        return False
    return numeric_ratio(series) >= min_numeric_ratio


# --------------------------------------------------
# Ontology helpers
# --------------------------------------------------
def load_ontology(path="ontology/feature_ontology.json"):
    with open(path, "r") as f:
        return json.load(f)


def resolve_feature(clean_header_text, ontology):
    """
    Return feature_key if clean_header_text exactly matches
    a feature name or one of its aliases (after cleaning).
    Otherwise return None.
    """

    for feature_key, feature in ontology["features"].items():

        # check canonical feature name
        if clean_header_text == clean_header(feature_key):
            return feature_key

        # check aliases
        for alias in feature.get("aliases", []):
            if clean_header_text == clean_header(alias):
                return feature_key

    return None


def resolve_unit(clean_header_text, feature_def):
    for unit_key, aliases in feature_def["unit_aliases"].items():
        for alias in aliases:
            if alias.lower() in clean_header_text:
                return unit_key
    return None


def convert_value(value, unit_key, feature_def):
    if pd.isna(value):
        return None
    try:
        value = float(value)
    except (ValueError, TypeError):
        return None

    conv = feature_def["conversions"][unit_key]

    if conv["type"] == "linear":
        return value * conv["factor"]

    if conv["type"] == "affine":
        return value * conv["scale"] + conv["offset"]

    return None


# --------------------------------------------------
# Unknown feature collector
# --------------------------------------------------
class UnknownFeatureCollector:
    def __init__(self):
        self.proposals = []

    def add(self, raw_header, clean_header, unit, values, caption=None):
        self.proposals.append({
            "raw_header": raw_header,
            "clean_header": clean_header,
            "detected_unit": unit,
            "example_values": values[:5],
            "caption": caption
        })

    def save(self, path="ontology/ontology_proposals.json"):
        if not self.proposals:
            return
        with open(path, "w") as f:
            json.dump(self.proposals, f, indent=2)


# --------------------------------------------------
# NORMALIZATION (correct logic)
# --------------------------------------------------
def normalize_table(df, ontology, feature_columns, caption=None):
    normalized_df = df.copy()
    unknown_collector = UnknownFeatureCollector()

    for col in df.columns:

        # 1️⃣ Only process columns in feature_columns list
        if col not in feature_columns:
            continue

        clean = clean_header(col)
        print(f"Processing column: {col} → {clean}")

        # 2️⃣ Resolve feature
        feature_key = resolve_feature(clean, ontology)
        print(f"  Resolved feature key: {feature_key}")

        # 3️⃣ Unknown but valid feature → proposal
        if feature_key is None:
            values = df[col].dropna().tolist()
            unknown_collector.add(
                raw_header=col,
                clean_header=clean,
                unit=None,
                values=values,
                caption=caption
            )
            continue

        # 4️⃣ Known feature → normalize
        feature_def = ontology["features"][feature_key]
        unit_key = resolve_unit(clean, feature_def)

        if unit_key is None:
            continue

        canonical_col = f"{feature_key}_canonical"
        canonical_unit_col = f"{feature_key}_canonical_unit"

        normalized_df[canonical_col] = df[col].apply(
            lambda x: convert_value(x, unit_key, feature_def)
        )
        normalized_df[canonical_unit_col] = feature_def["canonical_unit"]

    return normalized_df, unknown_collector


# --------------------------------------------------
# RUN
# --------------------------------------------------
ontology = load_ontology()

df = pd.read_csv("results/merged_catalyst_tables.csv")

feature_columns = [
    col for col in df.columns
    if is_feature_column(col, df[col])
]

print("Feature columns:")
print(feature_columns)

normalized_df, unknown_collector = normalize_table(
    df,
    ontology,
    feature_columns,
    caption="Textural properties of catalysts"
)

normalized_df.to_csv("normalized_tables.csv", index=False)
unknown_collector.save("ontology/ontology_proposals.json")
