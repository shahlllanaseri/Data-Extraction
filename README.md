# Scientific Table Extraction Pipeline

This repository contains a **Streamlit-based pipeline for extracting tables from scientific PDF documents** using two complementary strategies:

1. **Structure-aware extraction using GROBID (XML-based)**
2. **Layout-aware, vision-based table extraction from PDF page images**

The project supports **single PDF files** as well as **ZIP archives of PDFs**, making it suitable for batch processing of scientific literature.

---

## Features

- Upload **PDF** or **ZIP (PDFs)** via a web interface
- Convert PDFs to structured **TEI XML** using GROBID
- Extract tables using:
  - XML parsing (GROBID)
  - Vision-based layout detection
- Display and download extracted tables
- Modular design for extending into larger data extraction or knowledge-graph pipelines

---

## Project Structure

```
.
├── app.py                     # Streamlit application entry point
├── requirements.txt           # Python dependencies (pip-style reference)
├── grobid_client.py           # GROBID PDF → XML + table parsing
├── vision_tables.py           # Vision-based table extraction
```

---

## Environment Setup (Conda)

This project is intended to be run inside a **Conda environment** to avoid dependency conflicts (which PDFs enthusiastically cause).

### 1. Create Conda environment

```bash
conda create -n table-extraction python=3.9 -y
conda activate table-extraction
```

### 2. Install Python dependencies

```bash
pip install -r requirements.txt
```

> Note: `requirements.txt` is used for convenience, but the environment is managed by Conda.

---

## System Dependencies

Some dependencies must be installed **outside Python**.

### Poppler (required for pdf2image)

- **macOS**
  ```bash
  brew install poppler
  ```

- **Ubuntu / Debian**
  ```bash
  sudo apt-get install poppler-utils
  ```

### Java (required for GROBID)

- Java 8 or newer must be installed

```bash
java -version
```

---

## GROBID Setup

This project requires access to a running **GROBID service**.

### Option 1: Run GROBID with Docker (recommended)

```bash
docker run --rm -p 8070:8070 lfoppiano/grobid:0.8.0
```

By default, the pipeline expects GROBID at:

```
http://localhost:8070
```

If needed, update the endpoint in `grobid_client.py`.

---

## Running the Application

Start the Streamlit app:

```bash
streamlit run app.py
```

Then open the browser at:

```
http://localhost:8501
```

---

## Extraction Methods

### 1. GROBID-Based (XML) Table Extraction

- Converts PDF → TEI XML
- Parses `<table>` elements
- Preserves structure (rows, columns, captions)
- Best for **born-digital PDFs**

Implemented in:

```
grobid_client.py
```

---

### 2. Vision-Based Table Extraction

- Converts PDF pages to images
- Detects tables using layout analysis
- Useful for scanned PDFs or complex layouts

Implemented in:

```
vision_tables.py
```

---

## Output

- Extracted tables are returned as structured objects
- Easily extendable to:
  - CSV export
  - Pandas DataFrames
  - Databases
  - Knowledge graph pipelines

---

## Known Limitations

- GROBID performs best on **born-digital PDFs**
- Vision-based extraction may struggle with:
  - Dense multi-line cells
  - Complex merged headers
- Table normalization is not fully automatic

---

## Future Improvements

- Unified post-processing of XML and vision outputs
- Schema normalization across tables
- Cell-level semantic labeling
- Integration with Neo4j / NetworkX

---

## License

Add your license here (e.g., MIT, Apache 2.0).

---

## Acknowledgements

- GROBID
- Streamlit
- LayoutParser and the PDF processing ecosystem

---

PDFs are not documents. They are opinions.

