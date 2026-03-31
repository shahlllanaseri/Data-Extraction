#!/usr/bin/env python3
"""
User-friendly script to extract tables from PDF files in a ZIP archive.

This script uses:
- Layout Parser: to detect table locations in PDFs
- OCR: to extract captions from tables
- Dolphin: to convert table images to structured CSV files

Usage:
    python process_pdf_zip.py <zip_file_path> [--output-dir OUTPUT_DIR] [--ocr-method METHOD] [--ontology PATH]

Example:
    python process_pdf_zip.py papers.zip --output-dir results --ocr-method tesseract
    python process_pdf_zip.py papers.zip --ontology ontology/feature_ontology.json
"""

import os
import sys
import zipfile
import argparse
import json
import re
from pathlib import Path
from typing import List, Optional, Dict
import shutil



# Pipeline imports
try:
    from pipeline.extractors.vision_tables import detect_table_captions_from_layout
    from pipeline.extractors.dolphin_extractor import extract_tables_to_csv
    from pdf2image import convert_from_path
except ImportError as e:
    print(f"❌ Error: Missing required dependencies. Please install: pip install -r requirements.txt")
    print(f"   Import error: {e}")
    sys.exit(1)



def extract_doi_from_pdf(pdf_path: str) -> str:
    """
    Extract DOI from a PDF file using multiple methods.
    
    Tries:
    1. PDF metadata (if available)
    2. Text extraction from first page (regex pattern)
    3. GROBID XML (if GROBID is available and XML exists)
    
    Parameters
    ----------
    pdf_path : str
        Path to the PDF file
        
    Returns
    -------
    str
        DOI string (e.g., "10.1234/example.doi"), or empty string if not found.
        Returns DOI link format: "https://doi.org/10.1234/example.doi" if DOI found.
    """
    doi = ""
    
    # Method 1: Try PDF metadata
    try:
        import PyPDF2
        with open(pdf_path, 'rb') as f:
            reader = PyPDF2.PdfReader(f)
            metadata = reader.metadata
            if metadata:
                # Check common metadata fields
                for field in ['/doi', '/DOI', '/Subject']:
                    if field in metadata:
                        text = str(metadata[field])
                        # Look for DOI pattern
                        doi_match = re.search(r'10\.\d{4,}/[^\s]+', text, re.IGNORECASE)
                        if doi_match:
                            doi = doi_match.group(0)
                            break
    except ImportError:
        pass  # PyPDF2 not installed
    except Exception:
        pass
    
    # Method 2: Extract from PDF text (first page)
    if not doi:
        try:
            from pdf2image import convert_from_path
            import pytesseract
            
            # Convert first page to image and OCR
            pages = convert_from_path(pdf_path, dpi=200, first_page=1, last_page=1)
            if pages:
                text = pytesseract.image_to_string(pages[0])
                # DOI pattern: 10.xxxx/xxxxx
                doi_match = re.search(r'10\.\d{4,}/[^\s\n]+', text, re.IGNORECASE)
                if doi_match:
                    doi = doi_match.group(0)
        except Exception:
            pass
    
    # Method 3: Try GROBID XML if available
    if not doi:
        try:
            from pipeline.grobid.grobid_client import _extract_doi_from_grobid_xml, check_grobid_server
            # Check if GROBID XML exists for this PDF
            pdf_stem = Path(pdf_path).stem
            xml_path = Path(pdf_path).parent / f"{pdf_stem}.xml"
            if xml_path.exists():
                doi = _extract_doi_from_grobid_xml(str(xml_path))
        except Exception:
            pass
    
    # Format as DOI link if found
    if doi:
        # Clean up DOI (remove trailing punctuation)
        doi = re.sub(r'[.,;:)\]]+$', '', doi.strip())
        # Return as DOI link
        return f"https://doi.org/{doi}"
    
    return ""


def extract_zip(zip_path: str, extract_to: str) -> List[str]:
    """
    Extract PDF files from a ZIP archive.
    
    Parameters
    ----------
    zip_path : str
        Path to the ZIP file
    extract_to : str
        Directory to extract files to
        
    Returns
    -------
    List[str]
        List of paths to extracted PDF files
    """
    pdf_files = []
    
    print(f"📦 Extracting ZIP file: {zip_path}")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        # Get list of all files
        all_files = zip_ref.namelist()
        
        # Filter for PDF files (skip macOS resource forks like ._paper_1.pdf)
        pdf_names = [
            f for f in all_files
            if f.lower().endswith('.pdf') and not os.path.basename(f).startswith('._')
        ]
        
        if not pdf_names:
            print("⚠️  No PDF files found in ZIP archive.")
            return []
        
        print(f"   Found {len(pdf_names)} PDF file(s)")
        
        # Extract PDFs
        os.makedirs(extract_to, exist_ok=True)
        for pdf_name in pdf_names:
            # Get safe filename (handle subdirectories in zip)
            safe_name = os.path.basename(pdf_name)
            if not safe_name:
                safe_name = f"extracted_{len(pdf_files) + 1}.pdf"
            
            extract_path = os.path.join(extract_to, safe_name)
            
            # Handle duplicate names
            counter = 1
            original_path = extract_path
            while os.path.exists(extract_path):
                name, ext = os.path.splitext(original_path)
                extract_path = f"{name}_{counter}{ext}"
                counter += 1
            
            # Extract file
            with zip_ref.open(pdf_name) as source, open(extract_path, 'wb') as target:
                shutil.copyfileobj(source, target)
            
            pdf_files.append(extract_path)
            print(f"   ✓ Extracted: {safe_name}")
    
    return pdf_files


def process_single_pdf(
    api_keys_path: str,
    pdf_path: str,
    output_base_dir: str,
    ocr_method: str = "tesseract",
    padding: int = 10,
    min_confidence: float = 0.0,
    min_area_ratio: float = 0.0,
    require_caption: bool = False,
    min_width_ratio: float = 0.0,
    llm_provider: str = "gemini",
) -> dict:
    """
    Process a single PDF file to extract tables.
    
    Parameters
    ----------
    pdf_path : str
        Path to the PDF file
    output_base_dir : str
        Base directory for output files
    ocr_method : str
        OCR method to use ("tesseract" or "paddleocr")
    padding : int
        Padding around table bounding boxes
    min_confidence : float
        Layout Parser: keep only tables with score >= this (0–1). Use e.g. 0.6–0.8 to drop false positives.
    min_area_ratio : float
        Keep only tables with area >= this fraction of page (e.g. 0.01 = 1%).
    require_caption : bool
        Keep only tables that have a "Table N" caption above them.
    min_width_ratio : float
        Keep only tables with width >= this fraction of page width (e.g. 0.1).
        
    Returns
    -------
    dict
        Results dictionary with status, CSV files, and metadata
    """
    pdf_name = os.path.basename(pdf_path)
    pdf_stem = Path(pdf_path).stem
    
    print(f"\n{'='*70}")
    print(f"📄 Processing: {pdf_name}")
    print(f"{'='*70}")
    
    results = {
        "pdf_name": pdf_name,
        "pdf_path": pdf_path,
        "status": "error",
        "csv_files": [],
        "num_tables": 0,
        "error": None
    }
    
    try:
        # Step 1: Detect tables and captions using Layout Parser + OCR
        print("\n🔍 Step 1: Detecting tables and captions...")
        captions, error = detect_table_captions_from_layout(
            pdf_path,
            ocr_method=ocr_method,
            padding=padding,
            min_confidence=min_confidence,
            min_area_ratio=min_area_ratio,
            require_caption=require_caption,
            min_width_ratio=min_width_ratio,
        )
        
        if error:
            results["error"] = f"Table detection failed: {error}"
            print(f"❌ {error}")
            return results
        
        if not captions:
            results["error"] = "No tables detected in PDF"
            print("⚠️  No tables detected in this PDF.")
            results["status"] = "no_tables"
            return results
        
        print(f"   ✓ Found {len(captions)} table(s)")
        results["num_tables"] = len(captions)
        
        # Step 1.5: Extract and filter tables for catalyst-related content
        print("\n🔬 Step 1.5: Extracting table images and filtering catalyst-related tables...")
        pages = convert_from_path(pdf_path, dpi=200)
        
        # Create directory for table images
        images_output_dir = os.path.join(output_base_dir, "table_images", pdf_stem)
        os.makedirs(images_output_dir, exist_ok=True)
        
        table_captions = []
        table_images = []
        non_catalyst_count = 0
        
        for i, item in enumerate(captions, start=1):
            caption_text = item.get("caption_text", f"Table {i}")
            
            # Extract table image first (for all tables, so we can save them)
            table_img = None
            page_idx = item.get("page", 1) - 1
            if 0 <= page_idx < len(pages):
                page_img = pages[page_idx]
                if item.get("table_bbox"):
                    x1, y1, x2, y2 = item["table_bbox"]
                    x1, y1, x2, y2 = int(float(x1)), int(float(y1)), int(float(x2)), int(float(y2))
                    table_img = page_img.crop((x1, y1, x2, y2))
                    
                    # Save table image
                    img_filename = f"table_{i}_page_{item.get('page', '?')}.png"
                    img_path = os.path.join(images_output_dir, img_filename)
                    table_img.save(img_path, "PNG")
            
            table_captions.append(item)
            table_images.append(table_img)
            
        
        
        
        # Step 3: Convert table images to CSV using Dolphin
        print(f"\n🐬 Step 3: Converting {len(table_images)} table(s) to CSV using Dolphin...")
        print("   (This may take a few minutes for each table...)")
        
        # Create output directories for this PDF (one folder per paper for CSV, MD, and figures)
        pdf_output_dir = os.path.join(output_base_dir, "csv_tables", pdf_stem)
        md_output_dir = os.path.join(output_base_dir, "md_tables", pdf_stem)
        os.makedirs(pdf_output_dir, exist_ok=True)
        os.makedirs(md_output_dir, exist_ok=True)
        
        # Get DOI for this PDF (extract it here)
        pdf_stem = Path(pdf_path).stem
        doi = extract_doi_from_pdf(pdf_path)
        
        csv_files = extract_tables_to_csv(
            table_images=table_images,
            captions=table_captions,
            api_keys_path=api_keys_path,
            output_dir=pdf_output_dir,
            pdf_path=pdf_path,
            md_output_dir=md_output_dir,
            llm_provider=llm_provider,
            doi=doi,
        )
        
        results["csv_files"] = csv_files
        results["status"] = "success"
        
        print(f"\n✅ Successfully processed {pdf_name}")
        print(f"   - Total tables detected: {results['num_tables']}")
        print(f"   - Catalyst-related tables: {len(table_captions)}")
        print(f"   - CSV files created: {len(csv_files)}")
        print(f"   - CSV/output directory: {pdf_output_dir}")
        print(f"   - MD files directory: {md_output_dir}")
        
    except Exception as e:
        results["error"] = str(e)
        print(f"\n❌ Error processing {pdf_name}: {e}")
        import traceback
        traceback.print_exc()
    
    return results


def merge_catalyst_tables(
    output_dir: str,
    pdf_path_mapping: dict,
    doi_mapping: Dict[str, str],
    merged_filename: str,
    api_keys_path: str,
    llm_provider: str = "gemini",
) -> Optional[tuple]:
    """
    Merge all catalyst-related CSV files into a single file, then normalize with normalize_csv.

    Returns
    -------
    Optional[tuple]
        Tuple of (merged_path, normalized_path) or None if merge failed.
        normalized_path may be None if normalization failed.
    """
    import pandas as pd
    from pathlib import Path
    
    csv_tables_dir = Path(output_dir) / "csv_tables"
    
    if not csv_tables_dir.exists():
        print(f"❌ CSV tables directory not found: {csv_tables_dir}")
        return None
    
    print(f"\n{'='*70}")
    print(f"🔄 Merging catalyst tables...")
    print(f"{'='*70}")
    
    # Find all CSV files recursively
    csv_files = list(csv_tables_dir.rglob("*.csv"))
    
    if not csv_files:
        print("⚠️  No CSV files found to merge.")
        return None
    
    print(f"   Found {len(csv_files)} CSV file(s)")
    
    # Load and stack all tables
    all_rows = []
    skipped_files = []
    
    if pdf_path_mapping is None:
        pdf_path_mapping = {}
    
    for csv_file in csv_files:
        try:
            df = pd.read_csv(csv_file)
            
            if df.empty:
                skipped_files.append((csv_file.name, "Empty file"))
                continue
            
            # Get PDF info
            pdf_stem = csv_file.parent.name  # PDF name without extension
            pdf_path = pdf_path_mapping.get(pdf_stem, "Unknown")
            doi_link = doi_mapping.get(pdf_stem, "")
            
            # Use DOI link if available, otherwise fall back to PDF path
            source_identifier = doi_link if doi_link else pdf_path
            
            for idx, row in df.iterrows():
                record = row.to_dict()
                # Replace pdf_path with DOI link (or keep pdf_path if no DOI)
                if "pdf_path" in record:
                    record["doi"] = doi_link if doi_link else record.get("pdf_path", "")
                    # Remove pdf_path column
                    record.pop("pdf_path", None)
                else:
                    record["doi"] = source_identifier
                all_rows.append(record)
            
            print(f"   ✓ Loaded: {csv_file.relative_to(csv_tables_dir)} ({len(df)} rows)")
            print(f"      {'DOI: ' + doi_link if doi_link else 'PDF: ' + pdf_path}")
            
        except Exception as e:
            skipped_files.append((csv_file.name, str(e)))
            print(f"   ❌ Failed to load: {csv_file.name} - {e}")
    
    if not all_rows:
        print("❌ No data to merge (all files were empty or failed to load).")
        return None
    
    # Create merged DataFrame
    merged_df = pd.DataFrame(all_rows)
    
    # Reorder columns: move metadata columns to the end
    # Define metadata columns that should be at the end
    metadata_cols = [
        "Catalyst",
        "Reaction", 
        "source_file",
        "source_pdf",
        "source_path",
        "source_row_id",
        "doi",  # DOI link (replaces source_pdf_path)
        "source_pdf_path",  # Keep for backward compatibility if present
        "caption"  # Caption should be at the very end
    ]
    
    # Get all columns
    all_cols = list(merged_df.columns)
    
    # Separate data columns from metadata columns
    data_cols = [col for col in all_cols if col not in metadata_cols]
    metadata_cols_present = [col for col in metadata_cols if col in all_cols]
    
    # Reorder: data columns first, then metadata columns (with doi and caption at the very end)
    # Put doi second-to-last, caption at the absolute end
    other_metadata = []
    doi_col = None
    caption_col = None
    
    for col in metadata_cols_present:
        if col == "doi":
            doi_col = col
        elif col == "caption":
            caption_col = col
        else:
            other_metadata.append(col)
    
    # Final column order: data columns, then other metadata, then doi, then caption (last)
    end_cols = []
    if doi_col:
        end_cols.append(doi_col)
    if caption_col:
        end_cols.append(caption_col)  # Caption is always last
    
    new_column_order = data_cols + other_metadata + end_cols
    
    # Reorder the DataFrame
    merged_df = merged_df[new_column_order]
    
    # Step 1: Save merged file with all original features (CSV + Excel)
    merged_path = Path(output_dir) / merged_filename
    merged_df.to_csv(merged_path, index=False)
    merged_df.to_excel(merged_path.with_suffix(".xlsx"), index=False, engine="openpyxl")

    print(f"\n✅ Step 1: Merged file saved (all original features)")
    print(f"   - Total rows: {len(merged_df)}")
    print(f"   - Total columns: {len(merged_df.columns)}")
    print(f"   - Files processed: {len(csv_files) - len(skipped_files)}")
    print(f"   - Files skipped: {len(skipped_files)}")
    print(f"   - Merged file: {merged_path}")
    
    # Print skipped files details if any
    if skipped_files:
        print(f"\n⚠️  Skipped files:")
        for name, reason in skipped_files:
            print(f"      - {name}: {reason}")

    # Step 2: Normalize using normalize_csv.py (Catalyst first, features, doi, caption; md_path removed)
    normalized_path = Path(output_dir) / f"normalized_{merged_filename}"
    print(f"\n🔧 Step 2: Normalizing columns with normalize_csv ({llm_provider})...")
    try:
        import normalize_csv
        normalize_csv.run(api_keys_path, merged_path, normalized_path, llm_provider=llm_provider)
        print(f"   - Normalized file: {normalized_path}")
        pd.read_csv(normalized_path).to_excel(normalized_path.with_suffix(".xlsx"), index=False, engine="openpyxl")
        return (str(merged_path), str(normalized_path))
    except Exception as e:
        print(f"   ⚠️  Normalization failed: {e}")
        return (str(merged_path), None)


def main():
    """Main entry point for the script."""
    parser = argparse.ArgumentParser(
        description="Extract tables from PDF files in a ZIP archive using Layout Parser, OCR, and Dolphin",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process a ZIP file with default settings
  python process_pdf_zip.py papers.zip
  
  # Specify output directory and OCR method
  python process_pdf_zip.py papers.zip --output-dir results --ocr-method paddleocr
  
  # Use tesseract for OCR (default)
  python process_pdf_zip.py papers.zip --ocr-method tesseract
        """
    )
    
    parser.add_argument(
        "zip_file",
        type=str,
        help="Path to ZIP file containing PDF files"
    )
    
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Output directory for CSV files and results (default: results)"
    )
    
    parser.add_argument(
        "--ocr-method",
        type=str,
        choices=["tesseract", "paddleocr"],
        default="tesseract",
        help="OCR method to use for caption extraction (default: tesseract)"
    )
    
    parser.add_argument(
        "--padding",
        type=int,
        default=10,
        help="Padding around table bounding boxes in pixels (default: 10)"
    )
    
    # Layout Parser: reduce false positives (non-tables detected as tables)
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.0,
        metavar="0-1",
        help="Keep only tables with Layout Parser score >= this (default: 0). Use e.g. 0.6–0.8 to drop false positives."
    )
    parser.add_argument(
        "--min-area-ratio",
        type=float,
        default=0.0,
        metavar="RATIO",
        help="Keep only tables with area >= this fraction of page (e.g. 0.01 = 1%%, default: 0)."
    )
    parser.add_argument(
        "--require-caption",
        action="store_true",
        help="Keep only tables that have a caption like 'Table 1' above them; drop the rest."
    )
    parser.add_argument(
        "--min-width-ratio",
        type=float,
        default=0.0,
        metavar="RATIO",
        help="Keep only tables with width >= this fraction of page width (e.g. 0.1, default: 0)."
    )
    
    parser.add_argument(
        "--extracted-dir",
        type=str,
        default="extracted_pdfs",
        help="Directory name for extracted PDF files (default: extracted_pdfs). Old files are automatically overwritten."
    )

    parser.add_argument(
        "--api-keys-path",
        type=str,
        default="data/gemini_keys.txt",
        metavar="PATH",
        help=(
            "Path to LLM API keys file (one key per line). "
            "Defaults to data/gemini_keys.txt (or data/openai_key.txt when --llm-provider openai)."
        ),
    )

    parser.add_argument(
        "--llm-provider",
        type=str,
        choices=["gemini", "openai"],
        default="gemini",
        help="LLM backend for catalyst extraction and normalization (default: gemini).",
    )
    
    args = parser.parse_args()
    
    # Resolve API keys path based on provider (if user kept default)
    api_keys_path = args.api_keys_path
    if (
        args.llm_provider == "openai"
        and api_keys_path == "data/gemini_keys.txt"
    ):
        api_keys_path = "data/openai_key.txt"

    # Validate ZIP file
    if not os.path.exists(args.zip_file):
        print(f"❌ Error: ZIP file not found: {args.zip_file}")
        sys.exit(1)
    
    if not zipfile.is_zipfile(args.zip_file):
        print(f"❌ Error: Not a valid ZIP file: {args.zip_file}")
        sys.exit(1)
    
    # Create output directory and clean old results
    output_dir = Path(args.output_dir)
    project_root = Path(__file__).parent.absolute()
    
    # Clean old results if they exist
    csv_tables_dir = output_dir / "csv_tables"
    table_images_dir = output_dir / "table_images"
    md_tables_dir = output_dir / "md_tables"
    merged_file = output_dir / "merged_catalyst_tables.csv"
    merged_normalized_file = output_dir / "merged_catalyst_tables_normalized.csv"
    extracted_pdfs_dir = project_root / args.extracted_dir
    
    print(f"\n🧹 Cleaning old results...")
    
    # Clean CSV tables
    if csv_tables_dir.exists():
        shutil.rmtree(csv_tables_dir)
        print(f"   ✓ Removed old CSV tables directory: {csv_tables_dir}")
    
    # Clean table images
    if table_images_dir.exists():
        shutil.rmtree(table_images_dir)
        print(f"   ✓ Removed old table images directory: {table_images_dir}")
    # Clean MD tables
    if md_tables_dir.exists():
        shutil.rmtree(md_tables_dir)
        print(f"   ✓ Removed old MD tables directory: {md_tables_dir}")

    # Clean merged files
    if merged_file.exists():
        merged_file.unlink()
        print(f"   ✓ Removed old merged file: {merged_file}")
    if merged_normalized_file.exists():
        merged_normalized_file.unlink()
        print(f"   ✓ Removed old normalized merged file: {merged_normalized_file}")
    
    # Clean extracted PDFs directory
    if extracted_pdfs_dir.exists():
        shutil.rmtree(extracted_pdfs_dir)
        print(f"   ✓ Removed old extracted PDFs directory: {extracted_pdfs_dir}")
    
    # Create fresh output directories
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_tables_dir.mkdir(parents=True, exist_ok=True)
    table_images_dir.mkdir(parents=True, exist_ok=True)
    md_tables_dir.mkdir(parents=True, exist_ok=True)
    extracted_pdfs_dir.mkdir(parents=True, exist_ok=True)
    print(f"   ✓ Created fresh output directories (csv_tables, table_images, md_tables)")
    print(f"\n📁 Extracting PDFs to: {extracted_pdfs_dir}")
    
    # Extract PDFs from ZIP
    pdf_files = extract_zip(args.zip_file, str(extracted_pdfs_dir))
    
    if not pdf_files:
        print("\n❌ No PDF files found in ZIP archive. Exiting.")
        sys.exit(1)
    
    # Process each PDF and track PDF paths + DOIs
    all_results = []
    pdf_path_mapping = {}  # Map PDF stem to full path
    doi_mapping = {}  # Map PDF stem to DOI link
    
    for i, pdf_path in enumerate(pdf_files, start=1):
        print(f"\n\n{'#'*70}")
        print(f"Processing PDF {i}/{len(pdf_files)}")
        print(f"{'#'*70}")
        
        # Extract DOI for this PDF
        pdf_stem = Path(pdf_path).stem
        print(f"🔍 Extracting DOI from PDF...")
        doi = extract_doi_from_pdf(pdf_path)
        if doi:
            print(f"   ✓ Found DOI: {doi}")
            doi_mapping[pdf_stem] = doi
        else:
            print(f"   ⚠️  DOI not found, will use PDF path")
            doi_mapping[pdf_stem] = ""
        
        result = process_single_pdf(
            api_keys_path=api_keys_path,
            pdf_path=pdf_path,
            output_base_dir=str(output_dir),
            ocr_method=args.ocr_method,
            padding=args.padding,
            min_confidence=args.min_confidence,
            min_area_ratio=args.min_area_ratio,
            require_caption=args.require_caption,
            min_width_ratio=args.min_width_ratio,
            llm_provider=args.llm_provider,
        )
        
        all_results.append(result)
        
        # Track PDF path mapping (use PDF stem as key)
        # Store relative path from project root for cleaner paths
        try:
            # Convert to relative path from project root
            pdf_path_relative = Path(pdf_path).relative_to(project_root)
            pdf_path_mapping[pdf_stem] = str(pdf_path_relative)
        except ValueError:
            # If not under project root, use absolute path
            pdf_path_mapping[pdf_stem] = str(Path(pdf_path).absolute())
    
    # Print summary
    print(f"\n\n{'='*70}")
    print("📊 PROCESSING SUMMARY")
    print(f"{'='*70}")
    
    successful = [r for r in all_results if r["status"] == "success"]
    failed = [r for r in all_results if r["status"] == "error"]
    no_tables = [r for r in all_results if r["status"] == "no_tables"]
    
    print(f"\n✅ Successfully processed: {len(successful)}/{len(all_results)} PDF(s)")
    print(f"⚠️  No tables found: {len(no_tables)} PDF(s)")
    print(f"❌ Failed: {len(failed)} PDF(s)")
    
    total_tables = sum(r["num_tables"] for r in successful)
    total_csvs = sum(len(r["csv_files"]) for r in successful)
    
    print(f"\n📈 Statistics:")
    print(f"   - Total tables detected: {total_tables}")
    print(f"   - Total CSV files created: {total_csvs}")
    print(f"   - Output directory: {output_dir.absolute()}")
    
    if failed:
        print(f"\n❌ Failed PDFs:")
        for r in failed:
            print(f"   - {r['pdf_name']}: {r.get('error', 'Unknown error')}")
    
    if no_tables:
        print(f"\n⚠️  PDFs with no tables:")
        for r in no_tables:
            print(f"   - {r['pdf_name']}")
    
    # Merge all catalyst-related CSV files
    if successful:
        print(f"\n")
        result = merge_catalyst_tables(
            str(output_dir),
            pdf_path_mapping=pdf_path_mapping,
            doi_mapping=doi_mapping,
            merged_filename="merged_catalyst_tables.csv",
            api_keys_path=api_keys_path,
            llm_provider=args.llm_provider,
        )

        

        if result:
            merged_path, normalized_path = result if isinstance(result, tuple) else (result, None)
            print(f"\n✅ All catalyst tables have been processed!")
            print(f"   📄 Original merged file: {merged_path}")
            if normalized_path:
                print(f"   🔧 Normalized file: {normalized_path}")
            print(f"   The merged CSV includes a 'doi' column with DOI links (or PDF path if DOI not found).")
    
    print(f"\n📁 Extracted PDFs saved in: {extracted_pdfs_dir}")


if __name__ == "__main__":
    main()
