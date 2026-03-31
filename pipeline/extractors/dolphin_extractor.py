"""
Dolphin table extraction integration.

This module integrates Dolphin (https://github.com/bytedance/Dolphin) to extract
structured data from table images.
"""

import os
import sys
from typing import List, Tuple, Optional
from PIL import Image
from pdf2image import convert_from_path

# Add Dolphin to path
_DOLPHIN_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
    "external",
    "Dolphin"
)

print(f"Checking for Dolphin at {_DOLPHIN_PATH}...")

if os.path.exists(_DOLPHIN_PATH):
    print(f"Found Dolphin at {_DOLPHIN_PATH}, attempting to import...")
    # Dolphin's demo_element.py uses `from utils.utils import *`; the project also has a
    # top-level `utils` package. Temporarily expose Dolphin on sys.path only for the import,
    # then restore both sys.modules and sys.path so project imports like `utils.functions`
    # keep resolving to this repository rather than Dolphin's internal package.
    _saved_modules = {k: v for k, v in sys.modules.items() if k == "utils" or k.startswith("utils.")}
    _saved_sys_path = list(sys.path)
    for k in list(_saved_modules.keys()):
        del sys.modules[k]
    if _DOLPHIN_PATH not in sys.path:
        sys.path.insert(0, _DOLPHIN_PATH)
    print(f"Added {_DOLPHIN_PATH} to sys.path")
    try:
        from demo_element import DOLPHIN
        print("✓ Dolphin module imported successfully")
        DOLPHIN_AVAILABLE = True
        DOLPHIN_MODEL_PATH = os.path.join(_DOLPHIN_PATH, "hf_model")
        IMPORT_ERROR = None
    except Exception as e:
        DOLPHIN_AVAILABLE = False
        DOLPHIN_MODEL_PATH = None
        IMPORT_ERROR = f"Failed to import Dolphin module: {str(e)}"
        print(f"[ERROR] {IMPORT_ERROR}")
    finally:
        # Restore the original import state after loading Dolphin.
        for k in list(sys.modules.keys()):
            if k == "utils" or k.startswith("utils."):
                del sys.modules[k]
        for k, v in _saved_modules.items():
            sys.modules[k] = v
        sys.path[:] = _saved_sys_path
else:
    DOLPHIN_AVAILABLE = False
    DOLPHIN_MODEL_PATH = None
    IMPORT_ERROR = "Dolphin directory not found"


def save_table_images(table_images: List[Image.Image], output_dir: str) -> List[str]:
    """
    Save table images to disk.
    
    Parameters
    ----------
    table_images : List[Image.Image]
        List of PIL Image objects containing table images
    output_dir : str
        Directory to save the images
        
    Returns
    -------
    List[str]
        List of paths to saved image files
    """
    os.makedirs(output_dir, exist_ok=True)
    
    saved_paths = []
    for i, img in enumerate(table_images):
        img_path = os.path.join(output_dir, f"table_{i+1}.png")
        img.save(img_path, "PNG")
        saved_paths.append(img_path)
    
    return saved_paths


def process_tables_with_dolphin(
    table_images: List[Image.Image],
    model_path: Optional[str] = None,
    output_dir: Optional[str] = None,
) -> Tuple[List[dict], Optional[str]]:
    """
    output_dir : optional. If set, .md files are written here (one folder per paper).
    If None, uses results/dolphin (legacy).
    """

    if not DOLPHIN_AVAILABLE:
        error_msg = (
            f"Dolphin not available. {IMPORT_ERROR}. "
            "Make sure Dolphin is cloned to external/Dolphin and model is downloaded. "
            "See: https://github.com/bytedance/Dolphin"
        )
        return [], error_msg
    
    if not table_images:
        return [], "No table images provided"
    
    model_path = model_path or DOLPHIN_MODEL_PATH
    
    if not os.path.exists(model_path):
        error_msg = (
            f"Dolphin model not found at {model_path}. "
            "Please download the model. See: https://github.com/bytedance/Dolphin"
        )
        return [], error_msg
    
    try:
        # ---- load / cache model ----
        print(f"Loading Dolphin model from {model_path}...")
        if not hasattr(process_tables_with_dolphin, "_cached_model"):
            process_tables_with_dolphin._cached_model = DOLPHIN(model_path)
            process_tables_with_dolphin._cached_model_path = model_path

        if process_tables_with_dolphin._cached_model_path != model_path:
            process_tables_with_dolphin._cached_model = DOLPHIN(model_path)
            process_tables_with_dolphin._cached_model_path = model_path

        model = process_tables_with_dolphin._cached_model

        # ---- output directory (per-paper when output_dir is passed) ----
        md_dir = output_dir if output_dir else os.path.join("results", "dolphin")
        os.makedirs(md_dir, exist_ok=True)

        results = []

        for i, img in enumerate(table_images):
            try:
                prompt = "Parse the table in the image."
                md_text = model.chat(prompt, img).strip()

                md_path = os.path.join(md_dir, f"table_{i+1}.md")

                with open(md_path, "w", encoding="utf-8") as f:
                    f.write(md_text)

                results.append({
                    "table_id": i + 1,
                    "markdown": md_path,   # 👈 now a FILE PATH
                    "md_path": md_path     # 👈 convenience for Streamlit
                })

            except Exception as e:
                results.append({
                    "table_id": i + 1,
                    "error": str(e)
                })

        return results, None

    except Exception as e:
        return [], f"Failed to process tables with Dolphin: {str(e)}"



def extract_table_dataframe_from_dolphin(dolphin_result: dict) -> Optional['pd.DataFrame']:
    """
    Convert Dolphin markdown table result to pandas DataFrame.
    
    Parameters
    ----------
    dolphin_result : dict
        Result from process_tables_with_dolphin containing 'markdown' or 'text'
        
    Returns
    -------
    pd.DataFrame or None
        Parsed DataFrame if successful
    """
    import pandas as pd
    import re
    
    markdown_text = dolphin_result.get('markdown') or dolphin_result.get('text')
    if not markdown_text:
        return None
    
    try:
        # Parse markdown table format
        lines = [line.strip() for line in markdown_text.split('\n') if line.strip()]
        
        # Find table rows (lines with |)
        table_lines = [line for line in lines if '|' in line]
        
        if len(table_lines) < 1:
            return None
        
        # Parse markdown table
        rows = []
        for line in table_lines:
            # Skip markdown separator rows (e.g., |---|---|)
            if re.match(r'^\|[\s\-:]+\|', line):
                continue
            
            # Remove leading/trailing | and split
            # Split by | but keep empty cells
            cells = [cell.strip() for cell in line.split('|')]
            # Remove empty first/last cells if they're from leading/trailing |
            if cells and not cells[0]:
                cells = cells[1:]
            if cells and not cells[-1]:
                cells = cells[:-1]
            
            if cells:
                rows.append(cells)
        
        if not rows:
            return None
        
        # Normalize row lengths
        max_cols = max(len(row) for row in rows) if rows else 0
        normalized_rows = []
        for row in rows:
            padded_row = row + [''] * (max_cols - len(row))
            normalized_rows.append(padded_row)
        
        # First row is the header - use it as column names
        if len(normalized_rows) > 0:
            header = normalized_rows[0]
            # Clean up header names (remove empty strings, use defaults)
            clean_header = []
            for idx, h in enumerate(header):
                if h and h.strip():
                    clean_header.append(h.strip())
                else:
                    clean_header.append(f"Column_{idx+1}")
            
            # Use header as column names, include all rows including header
            if len(normalized_rows) > 1:
                # Header row + data rows
                df = pd.DataFrame(normalized_rows[1:], columns=clean_header)
            else:
                # Only header row, create empty DataFrame with headers
                df = pd.DataFrame(columns=clean_header)
        
        return df
        
    except Exception as e:
        # If markdown parsing fails, return None
        return None



from pathlib import Path
import subprocess

def run_dolphin_on_image(
    image_path,
    dolphin_root="external/Dolphin",
    output_dir="results/dolphin_md"
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    md_path = output_dir / (Path(image_path).stem + ".md")

    cmd = [
        "python",
        f"{dolphin_root}/demo_page.py",
        "--image", str(image_path),
        "--output", str(md_path),
        "--model_path", f"{dolphin_root}/hf_model",
    ]

    subprocess.run(cmd, check=True)
    return md_path


import pandas as pd
import re
from bs4 import BeautifulSoup

def dolphin_md_to_dataframe(md_path):
    """
    Convert Dolphin markdown/HTML output to pandas DataFrame.
    
    Handles both:
    1. HTML format (with <table> tags)
    2. Markdown table format (with | separators)
    """
    with open(md_path, "r", encoding="utf-8") as f:
        content = f.read()

    # Try HTML format first
    soup = BeautifulSoup(content, "html.parser")
    table = soup.find("table")

    if table is not None:
        # HTML format - Handle rowspan and colspan properly
        grid = []
        rowspan_tracker = {}

        for row_idx, tr in enumerate(table.find_all("tr")):
            cells = []
            col_idx = 0

            # Fill in active rowspans from previous rows
            while col_idx in rowspan_tracker:
                cells.append(rowspan_tracker[col_idx]["value"])
                rowspan_tracker[col_idx]["rows_left"] -= 1
                if rowspan_tracker[col_idx]["rows_left"] == 0:
                    del rowspan_tracker[col_idx]
                col_idx += 1

            # Process cells in this row
            for td in tr.find_all(["td", "th"]):
                text = td.get_text(strip=True)

                # Get rowspan and colspan attributes
                raw_rowspan = td.get("rowspan", "1")
                raw_colspan = td.get("colspan", "1")

                # Handle non-numeric or missing values
                try:
                    rowspan = int(raw_rowspan) if raw_rowspan and str(raw_rowspan).isdigit() else 1
                    colspan = int(raw_colspan) if raw_colspan and str(raw_colspan).isdigit() else 1
                except (ValueError, TypeError):
                    rowspan = 1
                    colspan = 1

                # Add cell text for each column span
                for _ in range(colspan):
                    cells.append(text)

                    # Track rowspan for future rows
                    if rowspan > 1:
                        rowspan_tracker[col_idx] = {
                            "value": text,
                            "rows_left": rowspan - 1
                        }

                    col_idx += 1

            grid.append(cells)

        # Remove empty rows
        grid = [row for row in grid if any(cell.strip() for cell in row)]

        if not grid or len(grid) < 1:
            return None

        # First row is the header
        header = grid[0]
        data = grid[1:] if len(grid) > 1 else []

        # Normalize column count
        max_cols = max(len(r) for r in grid) if grid else len(header)
        if max_cols == 0:
            return None

        # Normalize all rows (including header) to same length
        normalized_data = []
        for r in data:
            padded_row = r + [''] * (max_cols - len(r))
            normalized_data.append(padded_row[:max_cols])
        
        # Normalize header too
        normalized_header = header + [''] * (max_cols - len(header))
        normalized_header = normalized_header[:max_cols]
        
        # Clean header names
        clean_header = []
        for idx, h in enumerate(normalized_header):
            if h and str(h).strip():
                clean_header.append(str(h).strip())
            else:
                clean_header.append(f"Column_{idx+1}")

        return pd.DataFrame(normalized_data, columns=clean_header)

    # Try markdown table format
    lines = [line.strip() for line in content.split('\n') if line.strip()]
    table_lines = [line for line in lines if '|' in line]
    
    if len(table_lines) < 1:
        return None

    # Parse markdown table
    rows = []
    for line in table_lines:
        # Skip markdown separator rows (e.g., |---|---|)
        if re.match(r'^\|[\s\-:]+\|', line):
            continue
        
        # Remove leading/trailing | and split
        cells = [cell.strip() for cell in line.split('|')]
        # Remove empty first/last cells if they're from leading/trailing |
        if cells and not cells[0]:
            cells = cells[1:]
        if cells and not cells[-1]:
            cells = cells[:-1]
        
        if cells:
            rows.append(cells)

    if not rows:
        return None

    # Normalize row lengths
    max_cols = max(len(row) for row in rows) if rows else 0
    normalized_rows = []
    for row in rows:
        padded_row = row + [''] * (max_cols - len(row))
        normalized_rows.append(padded_row[:max_cols])

    # First row is the header
    if len(normalized_rows) > 0:
        header = normalized_rows[0]
        # Clean up header names
        clean_header = []
        for idx, h in enumerate(header):
            if h and h.strip():
                clean_header.append(h.strip())
            else:
                clean_header.append(f"Column_{idx+1}")
        
        # Use header as column names
        if len(normalized_rows) > 1:
            df = pd.DataFrame(normalized_rows[1:], columns=clean_header)
        else:
            df = pd.DataFrame(columns=clean_header)
        
        return df

    return None



from pathlib import Path

def extract_tables_to_csv(
    table_images: List[Image.Image],
    captions: List[dict],
    api_keys_path: str,
    output_dir: str = "results/csv_tables",
    pdf_path: str = None,
    md_output_dir: str = None,
    llm_provider: str = "gemini",
    doi: str = None,
) -> List[str]:
    """
    Convert table images to CSV files using Dolphin.

    Parameters
    ----------
    table_images : List[Image.Image]
        List of PIL Image objects containing table images
    captions : List[dict], optional
        List of caption dictionaries with keys: page, caption_text, table_bbox
        If provided, captions will be added as a column in the CSV
    output_dir : str
        Directory to save CSV files (and catalyst_extracted_table_*.csv)
    pdf_path : str, optional
        Path to the source PDF file (used if DOI not provided).
    doi : str, optional
        DOI link (e.g., "https://doi.org/10.1234/example"). If provided, used instead of pdf_path in CSV.
    md_output_dir : str, optional
        Directory to save .md files from Dolphin (one folder per paper). If None, uses output_dir.

    Returns
    -------
    List[str]
        List of paths to created CSV files
    """
    import pandas as pd

    # Convert to Path object to support path operations
    output_dir_path = Path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)
    # MD files: per-paper folder (same level as csv_tables and table_images)
    md_dir = md_output_dir if md_output_dir else str(output_dir_path)
    Path(md_dir).mkdir(parents=True, exist_ok=True)

    if not DOLPHIN_AVAILABLE:
        raise RuntimeError(
            f"Dolphin not available. {IMPORT_ERROR}. "
            "Make sure Dolphin is cloned to external/Dolphin and model is downloaded."
        )

    from unit_analyzer import check_md_catalyst_relevance_and_extract

    csv_paths = []
    dolphin_results, error = process_tables_with_dolphin(table_images, output_dir=md_dir)
    if error:
        raise RuntimeError(f"Dolphin processing failed: {error}")

    for i, result in enumerate(dolphin_results, start=1):
        try:
            if "error" in result:
                print(f"[ERROR] Table {i}: {result['error']}")
                continue

            caption = ""
            if captions and i <= len(captions):
                caption = captions[i - 1].get("caption_text", "")

            md_path = result.get("md_path") or result.get("markdown")
            if not md_path:
                print(f"[WARN] No markdown path for table {i}")
                continue
            if not os.path.exists(md_path):
                print(f"[WARN] Markdown file not found: {md_path}")
                continue

            catalyst_csv_path = str(output_dir_path / f"catalyst_extracted_table_{i}.csv")
            catalyst_result = check_md_catalyst_relevance_and_extract(
                md_path,
                api_keys_path,
                output_csv_path=catalyst_csv_path,
                caption=caption,
                pdf_path=pdf_path,
                llm_provider=llm_provider,
                doi=doi,
            )
            if catalyst_result.get("is_catalyst_relevant") and catalyst_result.get("table_rows"):
                csv_paths.append(catalyst_csv_path)
            print(f"   Table {i}: catalyst_relevant={catalyst_result.get('is_catalyst_relevant')}, rows={len(catalyst_result.get('table_rows') or [])}")

        except Exception as e:
            import traceback
            print(f"[ERROR] Failed to process table {i}: {e}")
            traceback.print_exc()
            continue

    return csv_paths