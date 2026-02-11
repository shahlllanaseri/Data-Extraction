# Scientific Table Extraction Pipeline

Extract **catalyst-related tables** from scientific PDFs, convert them to structured data, and merge into normalized CSVs. The pipeline uses **Layout Parser** for table detection, **Dolphin** for table recognition, and **Gemini** for catalyst relevance and structured extraction.

---

## Overview

1. **Input:** A ZIP file of PDF papers.
2. **Table detection:** Layout Parser finds table regions; OCR extracts captions (e.g. "Table 1").
3. **Table recognition:** Dolphin converts each table image to **markdown** (saved per paper) and to **CSV**.
4. **Catalyst extraction:** For each table’s markdown, Gemini checks if it is catalyst-relevant. If yes, it extracts a structured table (Catalyst, HER/OER, Electrolyte, overpotential, current density, Tafel slope, stability, etc.). LaTeX in cells is converted to plain text; all-NA columns are dropped. Results are written to **catalyst_extracted_table_1.csv**, **catalyst_extracted_table_2.csv**, … per paper (with **caption** and **pdf_path** columns).
5. **Merge & normalize:** All CSVs under the output directory are merged. Unit normalization uses a **feature ontology**; column names in the final result include the unit (e.g. **temperature (C)**). Column order: **Catalyst** first, then feature columns, then other columns. **md_path** and **pdf_path** are removed from the final normalized file.

---

## Features

- **Per-paper folders:** Each PDF gets its own subfolders for CSVs, table images, and markdown (`csv_tables/<paper>/`, `table_images/<paper>/`, `md_tables/<paper>/`).
- **Catalyst relevance filter:** Only tables that Gemini classifies as catalyst-related are extracted into the structured catalyst CSVs.
- **Structured catalyst table:** Fixed columns (Catalyst, HER/OER, Electrolyte, η, I, Tafel slope, stability) plus any extra features present in the source.
- **LaTeX → plain text:** Cell values containing LaTeX are converted to Unicode (e.g. for CSV export and readability).
- **Normalized merge:** Merged table uses the feature ontology; units appear in column headers (e.g. `current_density (mA/cm²)`); columns without units are kept with original values; Catalyst column first.

---

## Environment Setup

### 1. Conda environment

```bash
conda create -n table-extraction python=3.9 -y
conda activate table-extraction
pip install -r requirements.txt
```

### 2. System dependencies

- **Poppler** (for pdf2image):
  - macOS: `brew install poppler`
  - Ubuntu/Debian: `sudo apt-get install poppler-utils`
- **Tesseract** (optional, for OCR): install if you use `--ocr-method tesseract` (default).

### 3. Dolphin

Dolphin is included as a **Git submodule** at `external/Dolphin`.

**If you are cloning this project:** after the first clone, init the submodule:

```bash
git submodule update --init --recursive external/Dolphin
```

**If you are setting up this repo for the first time** and want to add Dolphin as a submodule (e.g. you currently have a copy of Dolphin in `external/Dolphin`):

```bash
# From the project root (Data-Extraction)
# 1. Remove existing external/Dolphin from the working tree (back it up first if needed)
rm -rf external/Dolphin

# 2. Add Dolphin as a submodule
git submodule add https://github.com/bytedance/Dolphin.git external/Dolphin

# 3. Commit the new .gitmodules and external/Dolphin reference
git add .gitmodules external/Dolphin
git commit -m "Add Dolphin as submodule"
```

Then download the model as per [Dolphin’s README](https://github.com/bytedance/Dolphin) (e.g. into `external/Dolphin/hf_model`). The pipeline uses Dolphin to convert table images to markdown/CSV.

### 4. Gemini API key (for catalyst extraction and ontology)

- Get an API key from [Google AI Studio](https://aistudio.google.com/apikey).
- Put it in **`data/gemini_keys.txt`** (one key per line). The script uses the first line by default, or set `GEMINI_API_KEY` in the environment.

---

## Running the Pipeline

From the project root:

```bash
python process_pdf_zip.py <path_to.zip> [options]
```

### Examples

```bash
# Default: output in results/, tesseract OCR, feature ontology for normalization
python process_pdf_zip.py papers.zip

# Custom output directory and ontology
python process_pdf_zip.py papers.zip --output-dir results --ontology ontology/feature_ontology.json

# Reduce false-positive tables (only keep tables with caption and min confidence)
python process_pdf_zip.py papers.zip --min-confidence 0.6 --require-caption

# PaddleOCR instead of Tesseract
python process_pdf_zip.py papers.zip --ocr-method paddleocr
```

### Main options

| Option | Default | Description |
|--------|--------|-------------|
| `--output-dir` | `results` | Output directory for all results. |
| `--ontology` | `ontology/feature_ontology.json` | Feature ontology JSON for unit normalization. |
| `--api-keys-path` | `data/gemini_keys.txt` | Path to Gemini API keys file. |
| `--ocr-method` | `tesseract` | OCR for captions: `tesseract` or `paddleocr`. |
| `--padding` | `10` | Padding (pixels) around table bounding boxes. |
| `--min-confidence` | `0` | Min Layout Parser score (0–1) to keep a table. |
| `--min-area-ratio` | `0` | Min table area as fraction of page (e.g. `0.01` = 1%). |
| `--require-caption` | off | If set, keep only tables with a “Table N” caption. |
| `--min-width-ratio` | `0` | Min table width as fraction of page width. |
| `--extracted-dir` | `extracted_pdfs` | Directory where PDFs from the ZIP are extracted. |

---

## Output Layout

After a successful run (e.g. `--output-dir results`):

```
results/
├── csv_tables/
│   └── <paper_stem>/                    # One folder per PDF
│       ├── table_1.csv                  # Dolphin CSV per table (if produced)
│       ├── catalyst_extracted_table_1.csv   # Catalyst-structured table (caption, pdf_path, then data)
│       ├── catalyst_extracted_table_2.csv
│       └── ...
├── table_images/
│   └── <paper_stem>/
│       ├── table_1_page_1.png
│       └── ...
├── md_tables/
│   └── <paper_stem>/
│       ├── table_1.md                   # Dolphin markdown per table
│       ├── table_2.md
│       └── ...
├── merged_catalyst_tables.csv           # Raw merged CSVs
└── merged_catalyst_tables_normalized.csv   # Unit-normalized; Catalyst first; feature (unit) columns; no md_path/pdf_path
```

- **Catalyst CSVs** include columns: **caption**, then Catalyst, HER/OER, Electrolyte, η, I, Tafel slope, stability, and any extra features. **md_path** and **pdf_path** are not written in the **final normalized** merged file; they can appear in per-table catalyst CSVs.
- **Normalized merged file:** Column order is **Catalyst** → feature columns (with unit in name, e.g. `temperature (C)`) → other columns. Columns without a unit in the ontology are kept as-is.

---

## Catalyst Extraction (MD → structured CSV)

For each table, the pipeline:

1. Reads the Dolphin **markdown** file.
2. Asks **Gemini** whether the content is catalyst-relevant (`CATALYST_RELEVANT: yes/no`).
3. If yes, Gemini returns a structured markdown table (Catalyst, HER/OER, Electrolyte, η, I, Tafel slope, stability + extra features).
4. LaTeX in cell values is converted to plain text (Unicode) via Gemini.
5. Columns where every value is N/A are dropped.
6. Rows are written to **catalyst_extracted_table_<i>.csv** with columns **caption** and (optionally) **pdf_path** plus the data columns.

You can also call the extractor directly (e.g. from a script or notebook):

```python
from ontology.unit_analyzer import check_md_catalyst_relevance_and_extract, save_catalyst_result_to_csv

result = check_md_catalyst_relevance_and_extract(
    md_path="results/md_tables/paper_01/table_1.md",
    api_keys_path="data/gemini_keys.txt",
    output_csv_path="results/catalyst.csv",
    caption="Table 1. Catalyst performance",
    pdf_path="/path/to/paper.pdf",
)
# Or save later:
save_catalyst_result_to_csv(result, "results/catalyst.csv")
```

---

## Merge and Normalization

- **Merge:** All CSVs under `output_dir/csv_tables/` are loaded and row-stacked. Source PDF path is stored (e.g. `source_pdf_path`).
- **Normalization:** Uses the **feature ontology** (`ontology/feature_ontology.json` by default, or `--ontology`). Columns that match an ontology feature and have a known unit are converted to the canonical unit and merged by feature name. In the **final normalized** DataFrame:
  - Column names include the unit, e.g. **temperature (C)**, **current_density (mA/cm²)**.
  - **Catalyst** is first; then ontology feature columns; then the rest.
  - Columns without a unit (or unknown feature) are kept with original values.
  - **md_path** and **pdf_path** are removed from the final result.

**How it works:** The ontology lists features (e.g. temperature, current_density) with a canonical unit and conversion rules (linear: `value * factor`; affine: `value * scale + offset`). For each column, the code matches the header to a feature and unit, converts values to the canonical unit, and merges columns that represent the same feature into one. The output column is named **feature (unit)** (e.g. `temperature (C)`). Columns that don’t match the ontology or have no unit are kept as-is.

See **`ontology/unit_analyzer.py`** (`normalize_and_merge_features`) and **`process_pdf_zip.py`** (`merge_catalyst_tables`) for details.

---

## Ontology

- **Feature ontology** path: set via `--ontology` (default: `ontology/feature_ontology.json`). Fallbacks: `ontology/ontology_updated.json`, then `data/unit_ontology.json`.
- **Structure:** `features` → feature key → `canonical_unit`, `conversions`, etc. Used for unit conversion and for naming columns in the normalized output as **feature (unit)**.
- **Updating the ontology:** Use **`scripts/update_ontology.py`** or the ontology update notebook (see **Scripts** above).

**Ontology flow (where things live):**

1. **DataFrame → proposals:** When you run **`process_pdf_zip.py`**, it merges all CSVs into **`merged_df`**, calls **`classify_columns_by_ontology(merged_df, ontology)`** from `ontology/unit_analyzer.py`, and writes unknown column names to **`ontology/ontology_proposals.json`**.
2. **Proposals → updated ontology:** **`scripts/update_ontology.py`** and the notebook **read** `ontology_proposals.json` (they do not use a DataFrame). They send proposals + ontology to Gemini, then write **`ontology/ontology_updated.json`** and **`ontology/ontology_review_queue.json`**. Copy to `feature_ontology.json` to apply, or use `apply_to_feature_ontology=True`.

**Adding proposals to the ontology (three options):**

| Method | When to use |
|--------|--------------|
| **`scripts/update_ontology.py`** (Gemini) | **Recommended.** Gemini proposes feature definitions from `ontology_proposals.json`; outputs `ontology_updated.json`. Then: `cp ontology/ontology_updated.json ontology/feature_ontology.json` (or use `apply_to_feature_ontology=True`). |
| **`scripts/add_proposal_to_ontology.py`** | Add one proposal at a time from the proposals file without an API (interactive prompts for feature key, canonical unit, aliases). |
| **Manual edit** | Edit **`ontology/feature_ontology.json`** and add a feature under `"features"` with: `canonical_name`, `aliases`, `canonical_unit`, `unit_aliases`, `conversions`. Use **linear** (`value * factor`) or **affine** (`value * scale + offset`) conversions. Example: `"current_density": { "canonical_name": "current density", "aliases": ["current density", "current density (mA/cm2)"], "canonical_unit": "mA/cm2", "unit_aliases": { "mA/cm2": ["mA/cm2", "ma/cm2"] }, "conversions": { "mA/cm2": { "type": "linear", "factor": 1.0 } } }`. |

---

## Project map & quick reference

**Where the code lives:**

| Step | File / function |
|------|------------------|
| Main entry | **`process_pdf_zip.py`** — `main()`, `process_single_pdf()`, `merge_catalyst_tables()` |
| Table detection & captions | **`pipeline/extractors/vision_tables.py`** — `detect_table_captions_from_layout()` |
| Table images → MD & catalyst CSV | **`pipeline/extractors/dolphin_extractor.py`** — `extract_tables_to_csv()`, `process_tables_with_dolphin()` |
| Catalyst MD check & extraction | **`ontology/unit_analyzer.py`** — `check_md_catalyst_relevance_and_extract()`, `save_catalyst_result_to_csv()` |
| Merge & unit normalization | **`process_pdf_zip.py`** — `merge_catalyst_tables()`; **`ontology/unit_analyzer.py`** — `normalize_and_merge_features()` |

**Quick reference — “I want to…”**

- **Run the full pipeline (ZIP → tables → catalyst CSVs → merged normalized file)**  
  → **`process_pdf_zip.py`** (e.g. `python process_pdf_zip.py papers.zip --output-dir results`).
- **Only merge existing CSV files**  
  → Use **`merge_csv_tables.py`** (set `DATA_DIR` to your CSV folder) or ensure CSVs are under `output_dir/csv_tables/` and run the merge step.
- **Table images (PNGs) → CSV and merge**  
  → **`run_dolphin_on_pngs.py`**.
- **Update the feature ontology (Gemini)**  
  → **`scripts/update_ontology.py`** or the ontology update notebook.
- **Check an MD file for catalyst relevance and extract to CSV (standalone)**  
  → **`ontology/unit_analyzer.py`**: `check_md_catalyst_relevance_and_extract(md_path, api_keys_path, output_csv_path=...)` or `save_catalyst_result_to_csv(result, "out.csv")`. The pipeline already does this per table when you run **`process_pdf_zip.py`** (writes `catalyst_extracted_table_1.csv`, etc. per paper).

---

## Scripts

Helper scripts in the **`scripts/`** folder:

| Script | Purpose | Usage |
|--------|---------|--------|
| **`scripts/update_ontology.py`** | Update the feature ontology using Gemini: reads `ontology/ontology_proposals.json` (unknown columns from your data), asks Gemini to propose new feature definitions, writes `ontology/ontology_updated.json` and `ontology/ontology_review_queue.json`. | `python scripts/update_ontology.py` from project root. Optional: `--ontology PATH`, `--update-ontology`. Can be called from code: `from scripts.update_ontology import run_ontology_update`. |
| **`scripts/add_proposal_to_ontology.py`** | Add a single proposal from `ontology_proposals.json` into `feature_ontology.json` (interactive or by index/header). Prompts for feature key, canonical unit, and unit aliases. | `python scripts/add_proposal_to_ontology.py` (interactive), or `--index 0`, or `--header "Current Density (mA/cm2)"`. |

**Ontology flow:** The pipeline writes unknown column names to `ontology/ontology_proposals.json`. Run **`update_ontology.py`** to get Gemini to propose new features and merge them into `ontology_updated.json`. Review and then copy to `feature_ontology.json` (or use `apply_to_feature_ontology=True`). Use **`add_proposal_to_ontology.py`** to add one proposal by hand.

---

## Other Scripts and UIs

| Script / file | Purpose |
|---------------|--------|
| **`app.py`** | Streamlit UI: upload PDF or ZIP, run extraction, view tables and download. |
| **`run_dolphin_on_pngs.py`** | Run Dolphin on existing table PNGs and merge to CSV. |

---

## Optional: GROBID

For **GROBID-based** (XML) table extraction:

1. Run GROBID (e.g. Docker: `docker run --rm -p 8070:8070 lfoppiano/grobid:0.8.0`).
2. Use the Streamlit app or pipeline code that calls the GROBID client. GROBID is optional for the main **process_pdf_zip.py** flow above, which uses Layout Parser + Dolphin.

---

## Known Limitations

- Layout Parser can misdetect non-tables as tables; use `--min-confidence`, `--require-caption`, or `--min-area-ratio` to reduce false positives.
- Dolphin and Gemini require the respective model/API setup.
- Table structure (merged cells, multi-line headers) can affect parsing quality.

---

## License

See **LICENSE** in the repository.

---

## Acknowledgements

- [Layout Parser](https://github.com/Layout-Parser/layout-parser) for table detection
- [Dolphin](https://github.com/bytedance/Dolphin) for table recognition
- Google Gemini for catalyst relevance and structured extraction
- GROBID, Streamlit, and the PDF processing ecosystem
