#!/usr/bin/env python3
"""
Update the feature ontology using Gemini.

Reads ontology_proposals.json (unknown headers from your data), asks Gemini to propose
new feature definitions, then merges accepted proposals into the ontology.

Setup:
  1. Get a Gemini API key: https://aistudio.google.com/apikey
  2. Provide the key in one of these ways:
       - Put it in data/gemini_keys.txt (one key per line; first line is used)
       - Or: export GEMINI_API_KEY="your-api-key-here"
       - Or: .env file in project root with GEMINI_API_KEY=...

Usage (from project root):
  python scripts/update_ontology.py

Use from your main code:
  from scripts.update_ontology import run_ontology_update

  updated, review_queue, paths = run_ontology_update(
      project_root="/path/to/Data-Extraction",
      apply_to_feature_ontology=False,
      model="gemini-2.0-flash",
  )
  # updated: dict (ontology with new features)
  # review_queue: list of proposals needing review
  # paths: dict with "ontology_updated", "review_queue", "feature_ontology"

Outputs:
  - ontology/ontology_updated.json   Ontology with new features merged in
  - ontology/ontology_review_queue.json   Proposals that need manual review

To apply the update:
  cp ontology/ontology_updated.json ontology/feature_ontology.json
  # or call run_ontology_update(..., apply_to_feature_ontology=True)
"""

import sys
import os
import json

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
import google.generativeai as genai

counter_index_API = 0
def get_next_api_key(api_keys):
    """
    Cycle through a list of API keys using a global counter.

    This helps avoid rate-limiting by rotating across multiple keys.

    Args:
        api_keys (list[str]): A list of API key strings.

    Returns:
        str: The next API key in a round-robin fashion.
    """
    global counter_index_API
    key = api_keys[(counter_index_API) % len(api_keys)]
    counter_index_API = counter_index_API + 1
    return key


def load_api_keys(api_file_path: str):
    
    if not os.path.exists(api_file_path):
        return []
    with open(api_file_path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def get_prompt(ontology, proposals):
    prompt = f'''
You are updating a scientific feature ontology for catalyst table normalization.
Your output must be valid JSON that matches the EXACT structure of the current ontology.

RULES:
- Do NOT invent unrelated features. Only propose features that match the observed evidence.
- Do NOT change existing ontology entries. Only ADD new features.
- Group aliases referring to the same physical quantity.
- For each new feature, output the EXACT same structure as in the current ontology.
- feature_key: snake_case identifier (e.g. current_density, surface_area).
- canonical_name: human-readable name (e.g. current density).
- aliases: list of strings that may appear in column headers.
- canonical_unit: the unit you store values in (e.g. mA/cm2, m2/g).
- unit_aliases: object mapping each unit KEY to a list of possible spellings.
- conversions: object mapping each unit KEY to {{ type: linear, factor: n }} or {{ type: affine, scale: n, offset: n }}.
- Output JSON ONLY. No markdown, no code fence.

CURRENT ONTOLOGY (match this structure for new features):
{json.dumps(ontology, indent=2)}

OBSERVED UNKNOWN FEATURE EVIDENCE (propose new features from these only):
{json.dumps(proposals, indent=2)}

OUTPUT FORMAT (same structure as each entry under features in the ontology):
{{
  "new_features": [
    {{
      "feature_key": "snake_case_key",
      "canonical_name": "human name",
      "aliases": ["alias1", "alias2"],
      "canonical_unit": "unit",
      "unit_aliases": {{ "unitKey": ["spelling1", "spelling2"] }},
      "conversions": {{ "unitKey": {{ "type": "linear", "factor": 1.0 }} }}
    }}
  ]
}}
'''
    return prompt


def ask_gemini_for_new_features(
    api_file_path: str,
    ontology: dict,
    proposals: list,
):
    api_keys = load_api_keys(api_file_path)
    genai.configure(api_key=get_next_api_key(api_keys))

    # Try models in order (some may return 404 depending on API version)
    model = genai.GenerativeModel("gemini-2.0-flash")

    try:
        # Generate a response to the input prompt
        response = model.generate_content(get_prompt(ontology, proposals))
    except Exception as e:
        # Graceful fallback on API failure
        print(f"❌ Gemini API call failed: {e}")
        response= ""

    raw_text = getattr(response, "text", None) or ""
    if not raw_text and getattr(response, "candidates", None):
        c = response.candidates[0]
        if c.content and c.content.parts:
            raw_text = c.content.parts[0].text

    

def classify_columns_by_ontology(api_file_path: str, ontology: dict, proposals: list):
    raw_text = ask_gemini_for_new_features(api_file_path, ontology, proposals)
    # Extract JSON (handle empty response and markdown code blocks)
    if not raw_text or not raw_text.strip():
        raise ValueError("Gemini returned empty response. Check API key and model.")
    text = raw_text.strip()
    if "```" in text:
        start = text.find("```")
        if start >= 0 and "```json" in text[start:start+8]:
            start = text.find("\n", start) + 1
        elif start >= 0:
            start = text.find("\n", start) + 1
        end = text.rfind("```")
        if end > start:
            text = text[start:end].strip()
    try:
        gemini_output = json.loads(text)
    except json.JSONDecodeError as e:
        print("JSON parse error:", e)
        print("First 500 chars:", text[:500])
        raise
    # Accept either new_features list or full features object
    new_features = gemini_output.get("new_features", [])
    if not isinstance(new_features, list) or not new_features:
        raw_features = gemini_output.get("features", {})
        if isinstance(raw_features, dict):
            existing = set(ontology.get("features") or {})
            new_features = [{**feat, "feature_key": k} for k, feat in raw_features.items()
                            if k not in existing and isinstance(feat, dict)]
        else:
            new_features = []
    # Known features = already in ontology; unknown features = new from Gemini
    known_features = list(ontology.get("features") or {})
    unknown_features = new_features
    print("Known features (in ontology):", len(known_features), known_features[:10], "..." if len(known_features) > 10 else "")
    print("Unknown features (new from Gemini):", len(unknown_features))
    for i, feat in enumerate(unknown_features):
        key = feat.get('feature_key', '?')
        print(f"  {i}: feature_key={key!r} canonical_name={feat.get('canonical_name', '?')!r} unit={feat.get('canonical_unit', '?')!r}")
    return known_features, unknown_features


def main():
    api_key = get_api_key()
    if not api_key:
        print("Error: Gemini API key not set.")
        print("  Put your key in data/gemini_keys.txt (one key per line), or set GEMINI_API_KEY, or use .env.")
        print("  Get a key at: https://aistudio.google.com/apikey")
        return 1

    try:
        updated, review_queue, paths = run_ontology_update(
            project_root=PROJECT_ROOT,
            apply_to_feature_ontology=False,
            model="gemini-2.0-flash",
        )
    except (ValueError, FileNotFoundError) as e:
        print(f"Error: {e}")
        return 1

    print(f"Saved: {paths['ontology_updated']}")
    print(f"Saved: {paths['review_queue']}")
    if review_queue:
        print(f"  {len(review_queue)} proposal(s) need review (see ontology_review_queue.json)")
    print("\nTo apply the update: cp ontology/ontology_updated.json ontology/feature_ontology.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
