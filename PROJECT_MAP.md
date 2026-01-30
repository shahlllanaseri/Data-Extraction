# Project Map: Tables → CSV → Merging

This document clarifies **where the main code lives** for (1) getting tables from PDFs, (2) converting them to CSV, and (3) merging the CSVs.

---

## Main pipeline: one script does it all

**File: `process_pdf_zip.py`**

This is the **main entry point** for the full flow:

1. **Input:** A ZIP file of PDFs (e.g. `papers.zip`).
2. **Get tables:** Extracts PDFs from the ZIP, detects table regions in each PDF (Layout Parser), filters for catalyst-related tables.
3. **Convert to CSV:** Crops table images and sends them to **Dolphin** to get structured tables; writes one CSV per table under `results/csv_tables/<paper_name>/`.
4. **Merge:** After all PDFs are processed, it calls `merge_catalyst_tables()` to combine all those CSVs into:
   - `results/merged_catalyst_tables.csv` (raw merged)
   - `results/merged_catalyst_tables_normalized.csv` (unit-normalized, if ontology is used)

**How to run:**
```bash
python process_pdf_zip.py papers.zip --output-dir results
```

**Relevant functions in `process_pdf_zip.py`:**
- `main()` — parses args, extracts ZIP, loops over PDFs, then calls merge.
- `process_single_pdf()` — for one PDF: detect tables → filter catalyst → convert to CSV via Dolphin.
- `merge_catalyst_tables()` — merges all CSVs under `output_dir/csv_tables/` into one (and optionally normalizes).

**Where “tables → CSV” actually happens:**
- Table **detection** and **caption** extraction: `pipeline/extractors/vision_tables.py` (`detect_table_captions_from_layout`).
- Table **images → structured CSV**: `pipeline/extractors/dolphin_extractor.py` (`extract_tables_to_csv`), which is called from `process_single_pdf()`.

So: **getting tables** and **converting to CSV** are in `process_pdf_zip.py` + `pipeline/extractors/`; **merging** is in `process_pdf_zip.py` via `merge_catalyst_tables()`.

---

## Other scripts (alternative or partial flows)

| File | Purpose |
|------|--------|
| **`merge_csv_tables.py`** | Standalone script: loads CSVs from `data/CSV tables/`, stacks them into one long table, normalizes temperature/units, writes `stage1_long_table.csv` and `stage2_normalized_table.csv`. **Use this if you already have CSV files** and only want to merge/normalize. |
| **`run_dolphin_on_pngs.py`** | Assumes you already have **PNG images** of tables. Runs Dolphin on those PNGs, writes CSVs, then merges them into `merged_tables.csv`. **Use this if your starting point is table images, not PDFs.** |
| **`app.py`** | Streamlit UI: upload a single PDF or ZIP, run extraction (GROBID and/or Layout Parser + Dolphin), view/download results. Same idea as `process_pdf_zip.py` but via the web app. |
| **`pdftodataframe.py`** | Minimal example: one PDF → Dolphin → DataFrame (no layout detection, no ZIP, no merge). |

---

## Quick reference: “I want to…”

- **Run the full pipeline (ZIP of PDFs → tables → CSV → merged file)**  
  → Use **`process_pdf_zip.py`** (and optionally `--output-dir results`).

- **Only merge existing CSV files**  
  → Use **`merge_csv_tables.py`** (edit `DATA_DIR` at the top to point to your CSV folder) or call **`merge_catalyst_tables()`** from `process_pdf_zip.py` if your CSVs are under the same structure as the pipeline output.

- **Table images (PNGs) → CSV and merge**  
  → Use **`run_dolphin_on_pngs.py`**.

- **Update the feature ontology (Gemini)**  
  → Use **`scripts/update_ontology.py`** or the notebook `ontology_update_notebook.ipynb`.

---

## Directory layout after running `process_pdf_zip.py`

```
results/
├── csv_tables/           # One folder per PDF
│   ├── paper_1/
│   │   ├── table_1.csv
│   │   └── ...
│   ├── paper_2/
│   └── ...
├── table_images/         # Cropped table images per PDF
├── merged_catalyst_tables.csv
└── merged_catalyst_tables_normalized.csv
```

`process_pdf_zip.py` creates these and merges the CSVs from `csv_tables/` into the two merged files.
