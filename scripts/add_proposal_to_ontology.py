#!/usr/bin/env python3
"""
Add a single proposal from ontology_proposals.json to feature_ontology.json.

Usage:
  python scripts/add_proposal_to_ontology.py                    # interactive: pick from list
  python scripts/add_proposal_to_ontology.py --index 0          # add proposal at index 0
  python scripts/add_proposal_to_ontology.py --header "Current Density (mA/cm2)"  # by header

The script will prompt for feature key, canonical unit, and unit aliases,
then add the new feature to ontology/feature_ontology.json.
"""

import argparse
import json
import os
import re

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FEATURE_ONTOLOGY_PATH = os.path.join(PROJECT_ROOT, "ontology", "feature_ontology.json")
PROPOSALS_PATH = os.path.join(PROJECT_ROOT, "ontology", "ontology_proposals.json")


def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


def save_json(path, data):
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"Saved: {path}")


def _unit_from_header(raw_header):
    """Extract unit from header like 'Current Density (mA/cm2)' -> mA/cm2."""
    m = re.search(r"\(([^)]+)\)\s*$", str(raw_header))
    return m.group(1).strip() if m else None


def build_feature_from_proposal(proposal, feature_key, canonical_unit, unit_aliases_dict, conversions_dict):
    """
    Build a feature entry for feature_ontology.json from a proposal and user input.

    proposal: dict with raw_header, clean_header
    feature_key: e.g. "current_density"
    canonical_unit: e.g. "mA/cm2"
    unit_aliases_dict: e.g. {"mA/cm2": ["mA/cm2", "ma/cm2"], "A/cm2": ["A/cm2"]}
    conversions_dict: e.g. {"mA/cm2": {"type": "linear", "factor": 1.0}, "A/cm2": {"type": "linear", "factor": 1000.0}}
    """
    raw = proposal.get("raw_header", "")
    clean = proposal.get("clean_header", "")
    # Build aliases from proposal + common variants
    aliases = [
        clean,
        raw,
        clean.replace(" ", "_"),
        feature_key.replace("_", " "),
        feature_key,
    ]
    # Deduplicate and clean
    seen = set()
    unique_aliases = []
    for a in aliases:
        a = (a or "").strip()
        if a and a.lower() not in seen:
            seen.add(a.lower())
            unique_aliases.append(a)

    return {
        "canonical_name": feature_key.replace("_", " "),
        "aliases": unique_aliases,
        "canonical_unit": canonical_unit,
        "unit_aliases": unit_aliases_dict,
        "conversions": conversions_dict,
    }


def add_feature_interactive(proposal):
    """
    Prompt user for feature key, canonical unit, unit_aliases, conversions.
    Returns (feature_key, feature_dict) for ontology["features"][feature_key].
    """
    raw = proposal.get("raw_header", "?")
    clean = proposal.get("clean_header", "?")
    suggested_unit = _unit_from_header(raw)

    print(f"\nProposal: raw_header = {raw!r}, clean_header = {clean!r}")
    if suggested_unit:
        print(f"Suggested unit from header: {suggested_unit!r}")

    feature_key = input("Feature key (e.g. current_density): ").strip()
    if not feature_key:
        feature_key = re.sub(r"[^a-z0-9]+", "_", clean.lower()).strip("_") or "feature"
        print(f"Using feature_key = {feature_key!r}")

    canonical_unit = input(f"Canonical unit [{suggested_unit or 'mA/cm2'}]: ").strip() or (suggested_unit or "mA/cm2")
    print(f"Using canonical_unit = {canonical_unit!r}")

    # Default unit_aliases: canonical unit and common variant
    unit_aliases = {canonical_unit: [canonical_unit, canonical_unit.lower()]}
    if suggested_unit and suggested_unit != canonical_unit:
        unit_aliases[suggested_unit] = [suggested_unit, suggested_unit.lower()]

    more_units = input("Other units to add (comma-separated, e.g. A/cm2,V): ").strip()
    if more_units:
        for u in more_units.split(","):
            u = u.strip()
            if u and u not in unit_aliases:
                unit_aliases[u] = [u, u.lower()]

    # Conversions: canonical_unit -> factor 1.0; others ask or default
    conversions = {canonical_unit: {"type": "linear", "factor": 1.0}}
    for u in unit_aliases:
        if u == canonical_unit:
            continue
        factor_str = input(f"  Conversion factor to {canonical_unit} for unit {u} (e.g. 1000): ").strip()
        try:
            factor = float(factor_str) if factor_str else 1000.0
        except ValueError:
            factor = 1000.0
        conversions[u] = {"type": "linear", "factor": factor}

    feature_dict = build_feature_from_proposal(proposal, feature_key, canonical_unit, unit_aliases, conversions)
    return feature_key, feature_dict


def main():
    parser = argparse.ArgumentParser(description="Add a proposal to feature_ontology.json")
    parser.add_argument("--index", type=int, default=None, help="Index of proposal in ontology_proposals.json (0-based)")
    parser.add_argument("--header", type=str, default=None, help="raw_header to match (partial match)")
    parser.add_argument("--dry-run", action="store_true", help="Print feature JSON only, do not write ontology")
    args = parser.parse_args()

    if not os.path.exists(PROPOSALS_PATH):
        print(f"Proposals file not found: {PROPOSALS_PATH}")
        return 1
    if not os.path.exists(FEATURE_ONTOLOGY_PATH):
        print(f"Ontology file not found: {FEATURE_ONTOLOGY_PATH}")
        return 1

    proposals = load_json(PROPOSALS_PATH)
    if not isinstance(proposals, list):
        proposals = [proposals]

    # Resolve which proposal to add
    proposal = None
    if args.index is not None:
        if 0 <= args.index < len(proposals):
            proposal = proposals[args.index]
        else:
            print(f"Invalid --index {args.index}. Valid range: 0..{len(proposals)-1}")
            return 1
    elif args.header:
        header_lower = args.header.lower()
        for p in proposals:
            if header_lower in (p.get("raw_header") or "").lower():
                proposal = p
                break
        if not proposal:
            print(f"No proposal matched --header {args.header!r}")
            return 1
    else:
        # Interactive: list and choose
        print("Proposals in ontology_proposals.json:")
        for i, p in enumerate(proposals):
            print(f"  {i}: {p.get('raw_header', '?')!r}")
        try:
            idx = int(input("Enter index to add: "))
            if 0 <= idx < len(proposals):
                proposal = proposals[idx]
            else:
                print("Invalid index.")
                return 1
        except (ValueError, EOFError):
            print("Aborted.")
            return 1

    ontology = load_json(FEATURE_ONTOLOGY_PATH)
    if "features" not in ontology:
        ontology["features"] = {}

    # Build new feature interactively; get (feature_key, feature_dict)
    feature_key, new_feature = add_feature_interactive(proposal)

    if feature_key in ontology["features"]:
        overwrite = input(f"Feature {feature_key!r} already exists. Overwrite? [y/N]: ").strip().lower()
        if overwrite != "y":
            print("Skipped.")
            return 0

    if args.dry_run:
        print(json.dumps({feature_key: new_feature}, indent=2))
        return 0

    ontology["features"][feature_key] = new_feature
    save_json(FEATURE_ONTOLOGY_PATH, ontology)
    print(f"Added feature: {feature_key}")
    return 0


if __name__ == "__main__":
    exit(main())
