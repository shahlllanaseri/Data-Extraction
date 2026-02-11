"""
Dolphin table extraction integration.

This module integrates Dolphin (https://github.com/bytedance/Dolphin) to extract
structured data from table images.
"""

import os
import sys
from typing import List, Tuple, Optional
from PIL import Image

# Add Dolphin to path
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DOLPHIN_ROOT = PROJECT_ROOT / "external" / "Dolphin"

if DOLPHIN_ROOT.exists():
    sys.path.insert(0, str(DOLPHIN_ROOT.parent))
    sys.path.insert(0, str(DOLPHIN_ROOT))
    try:
        from demo_element import DOLPHIN
        DOLPHIN_AVAILABLE = True
        DOLPHIN_MODEL_PATH = str(DOLPHIN_ROOT / "hf_model")
        IMPORT_ERROR = None
    except Exception as e:
        DOLPHIN_AVAILABLE = False
        IMPORT_ERROR = str(e)
else:
    DOLPHIN_AVAILABLE = False
    IMPORT_ERROR = f"Dolphin not found at {DOLPHIN_ROOT}"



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
    model_path: Optional[str] = None
) -> Tuple[List[dict], Optional[str]]:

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

        # ---- output directory ----
        output_dir = os.path.join("results", "dolphin")
        os.makedirs(output_dir, exist_ok=True)

        results = []

        for i, img in enumerate(table_images):
            try:
                prompt = "Parse the table in the image."
                md_text = model.chat(prompt, img).strip()

                md_path = os.path.join(output_dir, f"table_{i+1}.md")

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

