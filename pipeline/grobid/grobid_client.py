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
from requests.exceptions import ReadTimeout, ConnectionError, RequestException


GROBID_URL = os.getenv("GROBID_URL", "http://localhost:8070")
GROBID_TIMEOUT = int(os.getenv("GROBID_TIMEOUT", "1800"))  # Default 10 minutes for large PDFs


def check_grobid_server() -> bool:
    """
    Check if GROBID server is running and accessible.
    
    Returns
    -------
    bool
        True if server is accessible, False otherwise.
    """
    try:
        response = requests.get(f"{GROBID_URL}/api/isalive", timeout=5)
        return response.status_code == 200
    except (ConnectionError, RequestException):
        return False


def process_pdf(
    pdf_path: str,
    output_dir: str,
    timeout: int = None,
    consolidate_header: int = 1,
    consolidate_citations: int = 1,
) -> str:
    """
    Send a PDF to a running GROBID server and save the returned TEI XML.

    Parameters
    ----------
    pdf_path : str
        Path to the input PDF file.
    output_dir : str
        Directory where the resulting XML file will be written.
    timeout : int, optional
        Request timeout in seconds. Defaults to GROBID_TIMEOUT env var or 600.
    consolidate_header : int, optional
        1 to enable header consolidation (slower), 0 to disable (faster).
    consolidate_citations : int, optional
        1 to enable citation consolidation (slower), 0 to disable (faster).

    Returns
    -------
    str
        Path to the written XML file.
        
    Raises
    ------
    ConnectionError
        If GROBID server is not accessible.
    ReadTimeout
        If the request times out (PDF may be too large or server is slow).
    """
    if not os.path.isfile(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    # Check if GROBID server is running
    if not check_grobid_server():
        raise ConnectionError(
            f"GROBID server is not accessible at {GROBID_URL}. "
            f"Please make sure GROBID is running. "
            f"You can start it with: docker run -p 8070:8070 lfoppiano/grobid:0.8.0"
        )

    os.makedirs(output_dir, exist_ok=True)

    # Use provided timeout or default from env var
    request_timeout = timeout if timeout is not None else GROBID_TIMEOUT
    
    # Get file size for better error messages
    file_size_mb = os.path.getsize(pdf_path) / (1024 * 1024)
    
    try:
        with open(pdf_path, "rb") as f:
            files = {"input": f}
            # processFulltextDocument returns full TEI XML for the article
            response = requests.post(
                f"{GROBID_URL}/api/processFulltextDocument",
                files=files,
            data={
                "consolidateHeader": consolidate_header,
                "consolidateCitations": consolidate_citations,
            },
                timeout=request_timeout,
            )

        response.raise_for_status()
        xml_content = response.text

        base_name = os.path.splitext(os.path.basename(pdf_path))[0]
        xml_path = os.path.join(output_dir, f"{base_name}.xml")

        with open(xml_path, "w", encoding="utf-8") as out_f:
            out_f.write(xml_content)

        return xml_path
        
    except ReadTimeout as e:
        raise ReadTimeout(
            f"GROBID request timed out after {request_timeout} seconds. "
            f"PDF file size: {file_size_mb:.2f} MB. "
            f"This may happen with very large PDFs. "
            f"You can increase the timeout by setting GROBID_TIMEOUT environment variable "
            f"(current: {GROBID_TIMEOUT}s)."
        ) from e
    except ConnectionError as e:
        raise ConnectionError(
            f"Failed to connect to GROBID server at {GROBID_URL}. "
            f"Please make sure GROBID is running."
        ) from e


def process_pdfs_in_dir(pdf_dir: str, output_dir: str) -> List[str]:
    """
    Process all PDFs in a directory and return the list of XML paths.
    
    Parameters
    ----------
    pdf_dir : str
        Directory containing PDF files.
    output_dir : str
        Directory where XML files will be written.
        
    Returns
    -------
    List[str]
        List of paths to created XML files.
        
    Note
    ----
    If a PDF fails to process, it will be skipped and processing continues
    with the next PDF. Check logs for any failures.
    """
    pdf_paths = sorted(
        glob.glob(os.path.join(pdf_dir, "*.pdf"))
    )
    xml_paths: List[str] = []
    failed_pdfs: List[str] = []
    
    for pdf_path in pdf_paths:
        try:
            xml_path = process_pdf(pdf_path, output_dir)
            xml_paths.append(xml_path)
        except (ReadTimeout, ConnectionError) as e:
            print(f"[ERROR] Failed to process {pdf_path}: {e}")
            failed_pdfs.append(pdf_path)
        except Exception as e:
            print(f"[ERROR] Unexpected error processing {pdf_path}: {e}")
            failed_pdfs.append(pdf_path)
    
    if failed_pdfs:
        print(f"[WARN] {len(failed_pdfs)} PDF(s) failed to process:")
        for pdf in failed_pdfs:
            print(f"  - {pdf}")
    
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
    """
    Extract tables from GROBID TEI XML file.
    
    Handles multiple GROBID table structures:
    1. Tables inside <figure type="table"> (most common)
    2. Standalone <table> elements in the document body
    3. Tables with or without explicit headers
    """
    with open(xml_path, "r", encoding="utf-8") as f:
        soup = BeautifulSoup(f.read(), "xml")

    tables = []
    table_id = 0

    # Method 1: Tables inside <figure type="table"> (most common)
    figures = soup.find_all("figure", {"type": "table"})
    for fig in figures:
        title = fig.find("head")
        title = title.get_text(strip=True) if title else None
        
        caption = fig.find("figDesc")
        caption = caption.get_text(strip=True) if caption else None

        table = fig.find("table")
        if table is None:
            continue

        df = _parse_table_element(table, title, caption, table_id)
        if df is not None:
            tables.append(df)
            table_id += 1

    # Method 2: Standalone <table> elements (not in figure)
    # Only if we haven't found any tables yet, or as a fallback
    if not tables:
        standalone_tables = soup.find_all("table")
        for table in standalone_tables:
            # Skip if already processed in a figure
            if table.find_parent("figure"):
                continue
            
            df = _parse_table_element(table, None, None, table_id)
            if df is not None:
                tables.append(df)
                table_id += 1

    return tables


def _parse_table_element(table, title, caption, table_id):
    """
    Parse a single <table> element into a DataFrame.
    
    Parameters
    ----------
    table : BeautifulSoup element
        The <table> XML element
    title : str or None
        Table title
    caption : str or None
        Table caption
    table_id : int
        Unique table identifier
        
    Returns
    -------
    pd.DataFrame or None
        Parsed table, or None if table is invalid
    """
    rows: list[list[str]] = []
    
    # Handle both <row> and <tr> tags (GROBID may use either)
    for row in table.find_all(["row", "tr"]):
        # Handle both <cell> and <td>/<th> tags
        cells = []
        for cell in row.find_all(["cell", "td", "th"]):
            # Get text, handling nested elements
            cell_text = cell.get_text(separator=" ", strip=True)
            cells.append(cell_text)
        
        if cells:  # Only add non-empty rows
            rows.append(cells)

    if len(rows) < 1:
        print(f"[WARN] Table {table_id} ignored (no rows found)")
        return None

    # Normalize row lengths (pad with empty strings or truncate) so that
    # all rows, including header, have the same number of columns.
    max_len = max(len(r) for r in rows) if rows else 0
    if max_len == 0:
        return None
        
    norm_rows = []
    for r in rows:
        if len(r) < max_len:
            norm_rows.append(r + [""] * (max_len - len(r)))
        elif len(r) > max_len:
            norm_rows.append(r[:max_len])
        else:
            norm_rows.append(r)

    # Check if first row looks like a header (all non-empty, or has common header words)
    # If it does, use it as header; otherwise, create generic column names
    first_row = norm_rows[0]
    is_header = (
        len(first_row) > 0 and
        all(cell.strip() for cell in first_row) and
        len(norm_rows) > 1  # Need at least one data row
    )
    
    # Additional check: if first row has common header indicators
    if is_header and len(first_row) > 0:
        header_indicators = ["column", "header", "parameter", "variable", "property", "feature"]
        first_row_lower = " ".join(cell.lower() for cell in first_row)
        has_header_words = any(indicator in first_row_lower for indicator in header_indicators)
        # If it doesn't look like a header, treat first row as data
        if not has_header_words and len(norm_rows) == 1:
            is_header = False

    if is_header:
        header = first_row
        data_rows = norm_rows[1:]
    else:
        # Create generic column names
        header = [f"Column_{idx+1}" for idx in range(max_len)]
        data_rows = norm_rows

    # Clean and uniquify header names
    header = [h.strip() if h else "" for h in header]
    header = [h if h else f"col_{idx+1}" for idx, h in enumerate(header)]
    header = _make_unique(header)

    if not data_rows:
        # Only header row, create empty DataFrame
        df = pd.DataFrame(columns=header)
    else:
        df = pd.DataFrame(data_rows, columns=header)
    
    # Add metadata with names unlikely to clash
    df["_table_title"] = title
    df["_table_caption"] = caption
    df["_table_id"] = table_id

    return df

if __name__ == "__main__":
    main()

