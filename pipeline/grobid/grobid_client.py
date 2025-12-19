import os
import glob
import argparse
from typing import List

import os
import sys
from typing import List

import pandas as pd
from bs4 import BeautifulSoup
import unidecode
from html.parser import HTMLParser
from scipy import stats

import requests


GROBID_URL = os.getenv("GROBID_URL", "http://localhost:8070")


def process_pdf(pdf_path: str, output_dir: str) -> str:
    """
    Send a PDF to a running GROBID server and save the returned TEI XML.

    Parameters
    ----------
    pdf_path : str
        Path to the input PDF file.
    output_dir : str
        Directory where the resulting XML file will be written.

    Returns
    -------
    str
        Path to the written XML file.
    """
    if not os.path.isfile(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    os.makedirs(output_dir, exist_ok=True)

    with open(pdf_path, "rb") as f:
        files = {"input": f}
        # processFulltextDocument returns full TEI XML for the article
        response = requests.post(
            f"{GROBID_URL}/api/processFulltextDocument",
            files=files,
            data={
                "consolidateHeader": 1,
                "consolidateCitations": 1,
            },
            timeout=120,
        )

    response.raise_for_status()
    xml_content = response.text

    base_name = os.path.splitext(os.path.basename(pdf_path))[0]
    xml_path = os.path.join(output_dir, f"{base_name}.xml")

    with open(xml_path, "w", encoding="utf-8") as out_f:
        out_f.write(xml_content)

    return xml_path


def process_pdfs_in_dir(pdf_dir: str, output_dir: str) -> List[str]:
    """
    Process all PDFs in a directory and return the list of XML paths.
    """
    pdf_paths = sorted(
        glob.glob(os.path.join(pdf_dir, "*.pdf"))
    )
    xml_paths: List[str] = []
    for pdf_path in pdf_paths:
        xml_paths.append(process_pdf(pdf_path, output_dir))
    return xml_paths


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Convert a PDF to TEI XML using a running GROBID server."
    )
    parser.add_argument(
        "pdf_path",
        help="Path to the input PDF file.",
    )
    parser.add_argument(
        "output_dir",
        nargs="?",
        default="data/xmls",
        help="Directory to write the XML file (default: data/xmls).",
    )
    return parser.parse_args()


def main():
    args = _parse_args()
    xml_path = process_pdf(args.pdf_path, args.output_dir)
    print(f"Wrote XML to: {xml_path}")






def _extract_doi_from_grobid_xml(xml_path: str) -> str:
    """
    Extract DOI from GROBID TEI XML file.
    
    Parameters
    ----------
    xml_path : str
        Path to the GROBID TEI XML file.
        
    Returns
    -------
    str
        DOI string, or empty string if not found.
    """
    try:
        with open(xml_path, 'r', encoding='utf-8') as f:
            soup = BeautifulSoup(f.read(), 'xml')
            # GROBID stores DOI in <idno type="DOI"> or <biblStruct> elements
            doi_elem = soup.find('idno', {'type': 'DOI'})
            if doi_elem:
                return doi_elem.text.strip()
            # Alternative: look in biblStruct
            bibl = soup.find('biblstruct')
            if bibl:
                doi_elem = bibl.find('idno', {'type': 'DOI'})
                if doi_elem:
                    return doi_elem.text.strip()
    except Exception:
        pass
    return ""


def extract_tables(xml_path: str) -> List[pd.DataFrame]:
    """
    Extract tables from a GROBID TEI XML file using MatSKRAFT's table extractor.
    
    Parameters
    ----------
    xml_path : str
        Path to the TEI XML file produced by GROBID.
        
    Returns
    -------
    List[pd.DataFrame]
        List of pandas DataFrames, one for each table found in the XML.
    """
    if not os.path.isfile(xml_path):
        raise FileNotFoundError(f"XML file not found: {xml_path}")
    
    # Extract DOI from GROBID XML (needed for MatSKRAFT's format detection)
    doi = _extract_doi_from_grobid_xml(xml_path)
    
    return extract_tables_from_grobid(xml_path)


def _make_unique(headers):
    seen = {}
    unique = []
    for h in headers:
        base = h if h else "col"
        if base not in seen:
            seen[base] = 0
            unique.append(base)
        else:
            seen[base] += 1
            unique.append(f"{base}_{seen[base]}")
    return unique


def extract_tables_from_grobid(xml_path):
    with open(xml_path, "r", encoding="utf-8") as f:
        soup = BeautifulSoup(f.read(), "xml")

    tables = []

    figures = soup.find_all("figure", {"type": "table"})

    for fig_id, fig in enumerate(figures):
        title = fig.find("head").get_text(strip=True) if fig.find("head") else None
        caption = fig.find("figDesc").get_text(strip=True) if fig.find("figDesc") else None

        table = fig.find("table")
        if table is None:
            print(f"[WARN] Table {fig_id} has no <table> tag")
            continue

        rows: list[list[str]] = []
        for row in table.find_all("row"):
            cells = [cell.get_text(strip=True) for cell in row.find_all("cell")]
            rows.append(cells)

        if len(rows) < 2:
            print(f"[WARN] Table {fig_id} ignored (too few rows)")
            continue

        # Normalize row lengths (pad with empty strings or truncate) so that
        # all rows, including header, have the same number of columns.
        max_len = max(len(r) for r in rows)
        norm_rows = []
        for r in rows:
            if len(r) < max_len:
                norm_rows.append(r + [""] * (max_len - len(r)))
            elif len(r) > max_len:
                norm_rows.append(r[:max_len])
            else:
                norm_rows.append(r)

        header = norm_rows[0]
        header = [h.strip() for h in header]
        header = [h if h else f"col_{idx}" for idx, h in enumerate(header)]
        header = _make_unique(header)

        df = pd.DataFrame(norm_rows[1:], columns=header)
        # Add metadata with names unlikely to clash
        df["_table_title"] = title
        df["_table_caption"] = caption
        df["_table_id"] = fig_id

        tables.append(df)

    return tables

if __name__ == "__main__":
    main()

