# Scientific Table Extraction Pipeline

Extract **catalyst-related tables** from scientific PDFs, convert them to structured data, and merge them into normalized CSVs. The pipeline uses **Layout Parser** for table detection, **Dolphin** for table recognition, and a selectable LLM backend (**Gemini** by default, **OpenAI** optional) for catalyst relevance and structured extraction.

---

## Overview

1. **Input:** A ZIP file of PDF papers.
2. **Table detection:** Layout Parser finds table regions; OCR extracts captions (e.g. "Table 1").
3. **Table recognition:** Dolphin converts each table image to **markdown** (saved per paper) and to **CSV**.
4. **Catalyst extraction:** For each table’s markdown, the selected LLM backend checks whether it is catalyst-relevant. If yes, it extracts a structured table (Catalyst, HER/OER, Electrolyte, overpotential, current density, Tafel slope, stability, etc.). LaTeX in cells is converted to plain text; all-NA columns are dropped. Results are written to **`catalyst_extracted_table_1.csv`**, **`catalyst_extracted_table_2.csv`**, … per paper (with **caption** and source metadata columns).
5. **Merge & normalize:** All CSVs under the output directory are merged. Then **`normalize_csv.py`** uses the selected LLM backend to merge semantically similar columns and normalize units where possible. Column order is **Catalyst** first, then normalized feature columns, then **doi** and **caption**.

---

## Features

- **Per-paper folders:** Each PDF gets its own subfolders for CSVs, table images, and markdown (`csv_tables/<paper>/`, `table_images/<paper>/`, `md_tables/<paper>/`).
- **Catalyst relevance filter:** Only tables that the selected LLM backend classifies as catalyst-related are extracted into the structured catalyst CSVs.
- **Structured catalyst table:** Fixed columns (Catalyst, HER/OER, Electrolyte, η, I, Tafel slope, stability) plus any extra features present in the source.
- **LaTeX → plain text:** Cell values containing LaTeX are converted to Unicode for CSV export and readability.
- **Normalized merge:** The merged table is post-processed by **`normalize_csv.py`**, which uses the selected LLM backend to merge equivalent columns and preserve a consistent output order.

---

## Environment Setup

### 1. Python environment

You can use either **Conda** or the local **`.venv`** in the project.

**Option A — Conda**

```bash
conda create -n table-extraction python=3.10 -y
conda activate table-extraction
pip install -r requirements.txt
```

**Option B — local virtual environment**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. System dependencies

- **Poppler** (for pdf2image):
  - macOS: `brew install poppler`
  - Ubuntu/Debian: `sudo apt-get install poppler-utils`
- **Tesseract** (optional, for OCR): install if you use `--ocr-method tesseract` (default).

### 3. Dolphin

This project already includes the **Dolphin** code under `external/Dolphin`. ([Dolphin’s README](https://github.com/bytedance/Dolphin))

The pipeline uses Dolphin to convert table images to markdown/CSV.

### 4. LLM API key

- **Gemini:** get a key from [Google AI Studio](https://aistudio.google.com/apikey) and place it in **`data/gemini_keys.txt`** (one key per line).
- **OpenAI:** place your key in **`data/openai_key.txt`** and run the pipeline with **`--llm-provider openai`**.

---

## Running the Pipeline

From the project root:

```bash
cd "/path/to/Data-Extraction"
source .venv/bin/activate   # if you are using the local virtual environment
python process_pdf_zip.py <path_to.zip> [options]
```

> Run the command from the repository root so local project imports resolve correctly.

### Examples

```bash
# Default: output in results/, Tesseract OCR, Gemini backend
python process_pdf_zip.py papers.zip

# Custom output directory
python process_pdf_zip.py papers.zip --output-dir results

# Use OpenAI instead of Gemini
python process_pdf_zip.py papers.zip --llm-provider openai --api-keys-path data/openai_key.txt

# Reduce false-positive tables (only keep tables with caption and min confidence)
python process_pdf_zip.py papers.zip --min-confidence 0.6 --require-caption

# PaddleOCR instead of Tesseract
python process_pdf_zip.py papers.zip --ocr-method paddleocr
```

### Main options

| Option | Default | Description |
|--------|--------|-------------|
| `--output-dir` | `results` | Output directory for all results. |
| `--api-keys-path` | `data/gemini_keys.txt` | Path to the LLM API keys file. |
| `--llm-provider` | `gemini` | LLM backend: `gemini` or `openai`. |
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
│       ├── catalyst_extracted_table_1.csv   # Catalyst-structured table (caption/source metadata + data)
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
└── normalized_merged_catalyst_tables.csv   # Unit-normalized; Catalyst first; feature columns; `doi` and `caption` at the end
```

- **Catalyst CSVs** include columns such as **caption**, Catalyst, HER/OER, Electrolyte, η, I, Tafel slope, stability, and any extra features found in the source table.
- **Normalized merged file:** Column order is **Catalyst** → normalized feature columns (with unit in the name, for example `temperature (C)`) → **doi** → **caption**. Columns without a recognized ontology unit are kept as-is.

---

## Catalyst Extraction (MD → structured CSV)

For each table, the pipeline:

1. Reads the Dolphin **markdown** file.
2. Asks the selected **LLM backend** whether the content is catalyst-relevant (`CATALYST_RELEVANT: yes/no`).
3. If yes, the model returns a structured markdown table (Catalyst, HER/OER, Electrolyte, η, I, Tafel slope, stability + extra features).
4. LaTeX in cell values is converted to plain text (Unicode) via Gemini.
5. Columns where every value is N/A are dropped.
6. Rows are written to **catalyst_extracted_table_<i>.csv** with columns **caption** and (optionally) **pdf_path** plus the data columns.

You can also call the extractor directly (e.g. from a script or notebook):

```python
from unit_analyzer import check_md_catalyst_relevance_and_extract, save_catalyst_result_to_csv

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

- **Merge:** `process_pdf_zip.py` loads all CSVs under `output_dir/csv_tables/`, stacks them into a single merged file, and adds source metadata such as **`doi`** and **`caption`**.
- **Normalization:** The merged file is then passed to **`normalize_csv.py`**, which uses the selected LLM backend to:
  - compare column names semantically,
  - merge equivalent feature columns,
  - convert units where possible, and
  - write the final output in the order **Catalyst → features → doi → caption**.

The default normalized output file is **`results/normalized_merged_catalyst_tables.csv`**.

---

## Ontology (optional / helper files)

The repository also includes ontology-related files under **`ontology/`** and **`data/`** for manual review and experimentation:

- **`ontology/feature_ontology.json`** — curated feature definitions.
- **`ontology/ontology_proposals.json`** — proposed new headers/features to review.
- **`ontology/ontology_updated.json`** and **`ontology/ontology_review_queue.json`** — draft outputs from the helper workflow.
- **`data/unit_ontology.json`** — additional legacy/unit reference data.

> Note: the default ZIP-processing CLI in **`process_pdf_zip.py`** does **not** expose a user-facing `--ontology` option.

---

## Project map & quick reference

**Where the code lives:**

| Step | File / function |
|------|------------------|
| Main entry | **`process_pdf_zip.py`** — `main()`, `process_single_pdf()`, `merge_catalyst_tables()` |
| Table detection & captions | **`pipeline/extractors/vision_tables.py`** — `detect_table_captions_from_layout()` |
| Table images → MD & catalyst CSV | **`pipeline/extractors/dolphin_extractor.py`** — `extract_tables_to_csv()`, `process_tables_with_dolphin()` |
| Catalyst MD check & extraction | **`unit_analyzer.py`** — `check_md_catalyst_relevance_and_extract()`, `save_catalyst_result_to_csv()` |
| Merge & unit normalization | **`process_pdf_zip.py`** — `merge_catalyst_tables()`; **`normalize_csv.py`** — `run()` |

**Quick reference — “I want to…”**

- **Run the full pipeline (ZIP → tables → catalyst CSVs → merged normalized file)**  
  → **`process_pdf_zip.py`** (e.g. `python process_pdf_zip.py papers.zip --output-dir results`).
- **Only normalize an already merged CSV**  
  → Use **`normalize_csv.py`** (for example: `python normalize_csv.py data/gemini_keys.txt -i results/merged_catalyst_tables.csv -o results/normalized_merged_catalyst_tables.csv -p gemini`).
- **Work with table-image / Dolphin extraction code directly**  
  → See **`pipeline/extractors/dolphin_extractor.py`**.
- **Update the feature ontology**  
  → Review the helpers in **`scripts/update_ontology.py`** and **`scripts/add_proposal_to_ontology.py`**.
- **Check an MD file for catalyst relevance and extract to CSV (standalone)**  
  → **`unit_analyzer.py`**: `check_md_catalyst_relevance_and_extract(md_path, api_keys_path, output_csv_path=...)` or `save_catalyst_result_to_csv(result, "out.csv")`. The pipeline already does this per table when you run **`process_pdf_zip.py`** (writes `catalyst_extracted_table_1.csv`, etc. per paper).

---

## Scripts

Helper scripts in the **`scripts/`** folder:

| Script | Purpose | Usage |
|--------|---------|--------|
| **`scripts/update_ontology.py`** | Helper for reviewing and extending the feature ontology from `ontology/ontology_proposals.json`; writes updated ontology JSON files for manual review. | `python scripts/update_ontology.py` from the project root. Review the output before applying changes to `ontology/feature_ontology.json`. |
| **`scripts/add_proposal_to_ontology.py`** | Add a single proposal from `ontology_proposals.json` into `feature_ontology.json` (interactive or by index/header). Prompts for feature key, canonical unit, and unit aliases. | `python scripts/add_proposal_to_ontology.py` (interactive), or `--index 0`, or `--header "Current Density (mA/cm2)"`. |

**Ontology flow:** Use the files in `ontology/` as a manual review workspace for proposed feature definitions and follow-up normalization experiments.

---

## Known Limitations

- Layout Parser can misdetect non-tables as tables; use `--min-confidence`, `--require-caption`, or `--min-area-ratio` to reduce false positives.
- Dolphin and the selected LLM provider require the appropriate model/API setup.
- Table structure (merged cells, multi-line headers) can affect parsing quality.

---

## License

See **LICENSE** in the repository.

---

## Acknowledgements

- [Layout Parser](https://github.com/Layout-Parser/layout-parser) for table detection
- [Dolphin](https://github.com/bytedance/Dolphin) for table recognition
- Google Gemini for catalyst relevance and structured extraction
