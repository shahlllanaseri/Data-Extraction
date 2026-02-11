import json
from agents import gemini_agent  # type: ignore


class GeminiOntologyClient:
    def __init__(self, api_keys_path):
        self.api_keys_path = api_keys_path


    def update_ontology_with_new_features(self, ontology, unknown_features):
        prompt = self._build_prompt(ontology, unknown_features)
        agent = gemini_agent.GeminiAgent(self.api_keys_path)
        text = agent.ask(prompt)
        return text

    def _build_prompt(self, ontology, proposals):
        return f"""
You are updating a scientific feature ontology for catalyst table normalization.

You are given:
1) The CURRENT ontology (read-only)
2) A LIST of UNKNOWN column headers that were NOT matched to the ontology.
   These column headers often include units and variations in wording.

Your task is to propose NEW ontology features ONLY when justified by the given column headers.

CRITICAL RULES:
- Do NOT invent unrelated or speculative features.
- Do NOT modify or rename existing ontology entries.
- ONLY ADD new features that are clearly implied by the unknown column headers.
- If multiple column headers refer to the SAME physical quantity, group them into ONE feature.
- If a column header is ambiguous or not a measurable feature, IGNORE it (do NOT propose a feature).

ONTOLOGY STRUCTURE REQUIREMENTS (must match exactly):
Each proposed feature MUST include:
- feature_key: snake_case identifier (e.g. "reaction_time", "space_velocity")
- canonical_name: human-readable name (e.g. "reaction time")
- aliases: list of strings that may appear in column headers
  (include observed headers and reasonable variants, but do NOT over-generate)
- canonical_unit: the unit used for normalization (e.g. "h", "s", "m2/g")
- unit_aliases: mapping from each unit KEY to a list of spelling variants
- conversions: mapping for EVERY unit KEY in unit_aliases
  - linear: {{ "type": "linear", "factor": number }}
  - affine (e.g. temperature): {{ "type": "affine", "scale": number, "offset": number }}
  - canonical unit MUST have identity conversion (factor 1.0 or scale 1.0, offset 0.0)

STRICT CONSTRAINTS:
- Every unit in unit_aliases MUST appear in conversions.
- Do NOT include units that are not implied by the observed headers.
- Do NOT output features already present in the current ontology.
- Output JSON ONLY. No markdown. No explanation.

CURRENT ONTOLOGY (read-only, do NOT repeat existing features):
{json.dumps(ontology, indent=2)}

UNKNOWN COLUMN HEADERS (propose new features ONLY from these):
{json.dumps(proposals, indent=2)}

OUTPUT FORMAT:
{{
  "new_features": [
    {{
      "feature_key": "snake_case_key",
      "canonical_name": "human-readable name",
      "aliases": ["observed alias 1", "observed alias 2"],
      "canonical_unit": "unit",
      "unit_aliases": {{
        "unitKey": ["spelling1", "spelling2"]
      }},
      "conversions": {{
        "unitKey": {{ "type": "linear", "factor": 1.0 }}
      }}
    }}
  ]
}}
"""

    def merge_new_features_into_ontology(self, ontology, ai_result):
        """
        Merge AI-proposed new features into an existing ontology.

        Parameters
        ----------
        ontology : dict
            Existing ontology loaded from JSON
        ai_result : dict | str
            AI output with key "new_features" (dict) or raw JSON string

        Returns
        -------
        updated_ontology : dict
        accepted_features : list[str]
        rejected_features : list[dict]
        """

        updated_ontology = dict(ontology)
        updated_ontology["features"] = dict(ontology.get("features", {}))

        accepted = []
        rejected = []

        # -----------------------------
        # HARD SANITY CHECK ON AI OUTPUT
        # -----------------------------
        if isinstance(ai_result, str):
            ai_result = ai_result.strip()

            if not ai_result:
                raise ValueError("LLM returned empty response (no JSON).")

            # Strip markdown fences if present
            if "```" in ai_result:
                start = ai_result.find("```")
                end = ai_result.rfind("```")
                if end > start:
                    ai_result = ai_result[start:end]
                    ai_result = (
                        ai_result
                        .replace("```json", "")
                        .replace("```", "")
                        .strip()
                    )

            try:
                ai_result = json.loads(ai_result)
            except json.JSONDecodeError as e:
                raise ValueError(
                    f"LLM returned non-JSON output:\n{ai_result[:500]}"
                ) from e

        if not isinstance(ai_result, dict):
            raise TypeError(f"ai_result must be dict, got {type(ai_result)}")

        new_features = ai_result.get("new_features", [])
        if not isinstance(new_features, list):
            raise TypeError("ai_result['new_features'] must be a list")

        # -----------------------------
        # MERGE NEW FEATURES
        # -----------------------------
        for feat in new_features:
            try:
                if not isinstance(feat, dict):
                    rejected.append({"feature": feat, "reason": "feature is not a dict"})
                    continue

                key = feat.get("feature_key")
                if not key:
                    rejected.append({**feat, "reason": "missing feature_key"})
                    continue

                # 1. Do not overwrite existing features
                if key in updated_ontology["features"]:
                    rejected.append({**feat, "reason": "feature already exists"})
                    continue

                # 2. Required fields check
                required_fields = [
                    "canonical_name",
                    "aliases",
                    "canonical_unit",
                    "unit_aliases",
                    "conversions"
                ]
                if not all(field in feat for field in required_fields):
                    rejected.append({**feat, "reason": "missing required fields"})
                    continue

                if not isinstance(feat["aliases"], list):
                    rejected.append({**feat, "reason": "aliases must be a list"})
                    continue

                if not isinstance(feat["unit_aliases"], dict):
                    rejected.append({**feat, "reason": "unit_aliases must be a dict"})
                    continue

                if not isinstance(feat["conversions"], dict):
                    rejected.append({**feat, "reason": "conversions must be a dict"})
                    continue

                # 3. Canonical unit must have conversion
                cu = feat["canonical_unit"]
                if cu not in feat["conversions"]:
                    rejected.append({**feat, "reason": "canonical unit missing conversion"})
                    continue

                # 4. Every unit_aliases key must appear in conversions
                missing_units = [
                    u for u in feat["unit_aliases"]
                    if u not in feat["conversions"]
                ]
                if missing_units:
                    rejected.append({
                        **feat,
                        "reason": f"missing conversions for units: {missing_units}"
                    })
                    continue

                # 5. Passed all checks → merge
                updated_ontology["features"][key] = {
                    "canonical_name": feat["canonical_name"],
                    "aliases": feat["aliases"],
                    "canonical_unit": feat["canonical_unit"],
                    "unit_aliases": feat["unit_aliases"],
                    "conversions": feat["conversions"],
                }
                accepted.append(key)

            except Exception as e:
                rejected.append({**feat, "reason": str(e)})

        return updated_ontology, accepted, rejected

    



