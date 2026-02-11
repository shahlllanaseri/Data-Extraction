"""
Unified table extraction pipeline that merges:
- GROBID: table captions (semantic truth)
- Layout Parser: table locations (spatial)
- Dolphin: table cell content

Matches tables by page + spatial overlap.
"""

import os
from typing import List, Dict, Optional, Tuple
from PIL import Image

from pipeline.grobid.grobid_client import extract_tables_from_grobid
from pipeline.extractors.vision_tables import extract_tables_from_pdf
from pipeline.extractors.dolphin_extractor import process_tables_with_dolphin


def _parse_grobid_coords(coords_text: str) -> Tuple[Optional[int], Optional[Tuple[float, float, float, float]]]:
    """
    Parse GROBID coords attribute and return page and bbox.

    Supported formats (examples):
    - "1,98,198,412,59" -> page,x,y,w,h
    - "98,198,412,59"   -> x,y,w,h
    - "98 198 412 59"   -> x,y,w,h
    - "98,198,510,198,510,260,98,260" -> polygon (x1,y1,x2,y2,x3,y3,x4,y4)
    """
    import re

    if not coords_text:
        return None, None

    nums = [float(n) for n in re.findall(r"[-+]?\d*\.?\d+", coords_text)]
    if len(nums) < 4:
        return None, None

    page = None
    bbox = None

    if len(nums) >= 5:
        # Assume page,x,y,w,h
        page = int(nums[0])
        x, y, w, h = nums[1:5]
        bbox = (x, y, x + w, y + h)
    elif len(nums) == 4:
        # Assume x,y,w,h
        x, y, w, h = nums
        bbox = (x, y, x + w, y + h)
    elif len(nums) == 8:
        # Polygon -> bounding box
        xs = nums[0::2]
        ys = nums[1::2]
        bbox = (min(xs), min(ys), max(xs), max(ys))

    return page, bbox


def _extract_grobid_table_coords(xml_path: str) -> List[Dict]:
    """
    Extract page and bbox coordinates for tables from GROBID XML.

    Returns list of dicts with:
    - page: page number (1-indexed if available)
    - coordinates: (x1, y1, x2, y2) if available
    - caption_coordinates: (x1, y1, x2, y2) if available
    - caption_page: page number for caption if available
    """
    from bs4 import BeautifulSoup

    with open(xml_path, "r", encoding="utf-8") as f:
        soup = BeautifulSoup(f.read(), "xml")

    coords_list = []
    figures = soup.find_all("figure", {"type": "table"})

    for fig in figures:
        coords_text = None
        caption_coords_text = None

        # Try coords on figure
        if fig.has_attr("coords"):
            coords_text = fig.get("coords")

        # Try coords on graphic inside figure
        if coords_text is None:
            graphic = fig.find("graphic")
            if graphic and graphic.has_attr("coords"):
                coords_text = graphic.get("coords")

        # Try coords on table element
        if coords_text is None:
            table = fig.find("table")
            if table and table.has_attr("coords"):
                coords_text = table.get("coords")

        # Try coords on caption/title if available
        fig_desc = fig.find("figDesc")
        if fig_desc and fig_desc.has_attr("coords"):
            caption_coords_text = fig_desc.get("coords")
        if caption_coords_text is None:
            head = fig.find("head")
            if head and head.has_attr("coords"):
                caption_coords_text = head.get("coords")

        page, bbox = _parse_grobid_coords(coords_text) if coords_text else (None, None)
        cap_page, cap_bbox = _parse_grobid_coords(caption_coords_text) if caption_coords_text else (None, None)
        if page is None and cap_page is not None:
            page = cap_page

        coords_list.append({
            "page": page,
            "coordinates": bbox,
            "caption_coordinates": cap_bbox,
            "caption_page": cap_page,
        })

    return coords_list


def extract_grobid_table_metadata(xml_path: str) -> List[Dict]:
    """
    Extract table metadata from GROBID XML.
    
    Returns list of dicts with:
    - table_id: sequential ID
    - caption: table caption text
    - title: table title text
    - grobid_df: DataFrame from GROBID (may be incomplete)
    """
    grobid_tables = extract_tables_from_grobid(xml_path)
    grobid_coords = _extract_grobid_table_coords(xml_path)
    
    metadata = []
    for idx, df in enumerate(grobid_tables):
        caption = None
        title = None
        
        if "_table_caption" in df.columns:
            caption = df["_table_caption"].iloc[0] if not df["_table_caption"].isna().all() else None
        if "_table_title" in df.columns:
            title = df["_table_title"].iloc[0] if not df["_table_title"].isna().all() else None
        
        coord_info = grobid_coords[idx] if idx < len(grobid_coords) else {}
        metadata.append({
            "table_id": idx + 1,
            "grobid_table_id": df["_table_id"].iloc[0] if "_table_id" in df.columns else idx,
            "caption": caption,
            "title": title,
            "grobid_df": df,
            "page": coord_info.get("page"),
            "coordinates": coord_info.get("coordinates"),
            "caption_coordinates": coord_info.get("caption_coordinates"),
            "caption_page": coord_info.get("caption_page"),
        })
    
    return metadata


def extract_vision_table_locations(pdf_path: str) -> Tuple[List[Dict], Optional[str]]:
    """
    Extract table locations from PDF using Layout Parser.
    
    Returns tuple: (list of dicts with table info, error_message)
    Each dict contains:
    - image: PIL Image of table
    - page: page number (1-indexed)
    - coordinates: (x1, y1, x2, y2)
    """
    from pdf2image import convert_from_path
    
    try:
        images = convert_from_path(pdf_path, dpi=200)
    except Exception as e:
        return [], f"Failed to convert PDF to images: {e}"
    
    # Re-detect with page tracking
    import layoutparser as lp

    try:
        # Check layoutparser version and provide guidance
        lp_version = getattr(lp, "__version__", "unknown")
        if lp_version.startswith("0.2"):
            return [], (
                f"LayoutParser version {lp_version} is too old and doesn't support layout models. "
                "Please upgrade: pip install --upgrade 'layoutparser[layoutmodels]' "
                "or install detectron2/paddlepaddle. "
                "Alternatively, use: pip install layoutparser[all]"
            )

        # Try to load model (expanded logic, same as vision_tables)
        model = None
        model_errors = []

        # AutoLayoutModel (preferred)
        if hasattr(lp, "AutoLayoutModel"):
            try:
                model = lp.AutoLayoutModel(
                    "lp://PubLayNet/ppyolov2_r50vd_dcn_365e/config",
                    label_map={0: "Text", 1: "Title", 2: "List", 3: "Table", 4: "Figure"},
                )
            except Exception as e:
                model_errors.append(f"AutoLayoutModel: {e}")

        # EfficientDetLayoutModel (alternative)
        if model is None and hasattr(lp, "EfficientDetLayoutModel"):
            try:
                model = lp.EfficientDetLayoutModel(
                    "lp://PubLayNet/efficientdet-PubLayNet/config",
                    label_map={0: "Text", 1: "Title", 2: "List", 3: "Table", 4: "Figure"},
                )
            except Exception as e:
                model_errors.append(f"EfficientDetLayoutModel: {e}")

        # PaddleDetectionLayoutModel (alternative)
        if model is None and hasattr(lp, "PaddleDetectionLayoutModel"):
            try:
                model = lp.PaddleDetectionLayoutModel(
                    "lp://PubLayNet/ppyolov2_r50vd_dcn_365e/config",
                    label_map={0: "Text", 1: "Title", 2: "List", 3: "Table", 4: "Figure"},
                )
            except Exception as e:
                model_errors.append(f"PaddleDetectionLayoutModel: {e}")

        # Detectron2LayoutModel (alternative)
        if model is None and hasattr(lp, "Detectron2LayoutModel"):
            try:
                model = lp.Detectron2LayoutModel(
                    "lp://PubLayNet/mask_rcnn_X_101_32x8d_FPN_3x/config",
                    label_map={0: "Text", 1: "Title", 2: "List", 3: "Table", 4: "Figure"},
                )
            except Exception as e:
                model_errors.append(f"Detectron2LayoutModel: {e}")

        if model is None:
            return [], (
                "LayoutParser model not available. "
                f"Errors: {', '.join(model_errors)}. "
                "Try: pip install --upgrade 'layoutparser[layoutmodels]' "
                "and install detectron2 or paddlepaddle."
            )

        vision_tables = []
        for page_num, img in enumerate(images):
            try:
                layout = model.detect(img)
                for block in layout:
                    if block.type == "Table":
                        x_1, y_1, x_2, y_2 = block.coordinates
                        table_img = img.crop((x_1, y_1, x_2, y_2))
                        vision_tables.append({
                            "image": table_img,
                            "page": page_num + 1,  # 1-indexed
                            "coordinates": (x_1, y_1, x_2, y_2),
                            "center_x": (x_1 + x_2) / 2,
                            "center_y": (y_1 + y_2) / 2,
                            "width": x_2 - x_1,
                            "height": y_2 - y_1,
                        })
            except Exception as e:
                return [], f"Error processing page {page_num + 1}: {e}"
        
        return vision_tables, None
        
    except Exception as e:
        return [], f"LayoutParser error: {e}"


def calculate_spatial_overlap(box1: Dict, box2: Dict) -> float:
    """
    Calculate IoU (Intersection over Union) between two bounding boxes.
    
    Parameters
    ----------
    box1, box2 : dict
        Dicts with keys: x1, y1, x2, y2 (or coordinates tuple)
        
    Returns
    -------
    float
        IoU value between 0 and 1
    """
    # Handle both coordinate formats
    if "coordinates" in box1:
        x1_1, y1_1, x1_2, y1_2 = box1["coordinates"]
    else:
        x1_1, y1_1, x1_2, y1_2 = box1.get("x1", 0), box1.get("y1", 0), box1.get("x2", 0), box1.get("y2", 0)
    
    if "coordinates" in box2:
        x2_1, y2_1, x2_2, y2_2 = box2["coordinates"]
    else:
        x2_1, y2_1, x2_2, y2_2 = box2.get("x1", 0), box2.get("y1", 0), box2.get("x2", 0), box2.get("y2", 0)
    
    # Calculate intersection
    inter_x1 = max(x1_1, x2_1)
    inter_y1 = max(y1_1, y2_1)
    inter_x2 = min(x1_2, x2_2)
    inter_y2 = min(y1_2, y2_2)
    
    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0
    
    inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    
    # Calculate union
    area1 = (x1_2 - x1_1) * (y1_2 - y1_1)
    area2 = (x2_2 - x2_1) * (y2_2 - y2_1)
    union_area = area1 + area2 - inter_area
    
    if union_area == 0:
        return 0.0
    
    return inter_area / union_area


def _horizontal_overlap_ratio(b1: Tuple[float, float, float, float], b2: Tuple[float, float, float, float]) -> float:
    """
    Calculate horizontal overlap ratio between two bboxes.
    Returns overlap width divided by min width.
    """
    x1_1, _, x2_1, _ = b1
    x1_2, _, x2_2, _ = b2

    overlap = max(0.0, min(x2_1, x2_2) - max(x1_1, x1_2))
    w1 = max(1.0, x2_1 - x1_1)
    w2 = max(1.0, x2_2 - x1_2)
    return overlap / min(w1, w2)


def match_tables_by_page_and_spatial(
    grobid_metadata: List[Dict],
    vision_tables: List[Dict],
    pdf_path: str
) -> List[Dict]:
    """
    Match GROBID tables with vision-detected tables by page and spatial overlap.
    
    Strategy: Match sequentially by order, assuming tables appear in the same order.
    If we have multiple tables per page, we match by spatial proximity.
    
    Parameters
    ----------
    grobid_metadata : List[Dict]
        Table metadata from GROBID
    vision_tables : List[Dict]
        Table locations from Layout Parser
    pdf_path : str
        Path to PDF (for reference)
        
    Returns
    -------
    List[Dict]
        Matched tables with all information combined
    """
    matched_tables = []
    used_vision = set()

    # If we have GROBID coordinates, match by page + spatial overlap
    has_grobid_coords = any(g.get("coordinates") for g in grobid_metadata)

    if has_grobid_coords and vision_tables:
        for grobid_table in grobid_metadata:
            best_match_idx = None
            best_iou = 0.0

            # Restrict candidates to same page if available
            candidates = []
            for idx, vt in enumerate(vision_tables):
                if idx in used_vision:
                    continue
                if grobid_table.get("page") and vt.get("page") and grobid_table["page"] != vt["page"]:
                    continue
                candidates.append(idx)

            # If we have coordinates, use IoU to find best match
            if grobid_table.get("coordinates"):
                for idx in candidates:
                    vt = vision_tables[idx]
                    iou = calculate_spatial_overlap(
                        {"coordinates": grobid_table["coordinates"]},
                        {"coordinates": vt["coordinates"]}
                    )
                    if iou > best_iou:
                        best_iou = iou
                        best_match_idx = idx

            # Fallback: first available candidate
            if best_match_idx is None and candidates:
                best_match_idx = candidates[0]

            best_match = vision_tables[best_match_idx] if best_match_idx is not None else None
            if best_match_idx is not None:
                used_vision.add(best_match_idx)

            matched_tables.append({
                "table_number": grobid_table["table_id"],
                "caption": grobid_table.get("caption"),
                "title": grobid_table.get("title"),
                "grobid_df": grobid_table.get("grobid_df"),
                "image": best_match["image"] if best_match else None,
                "page": best_match["page"] if best_match else grobid_table.get("page"),
                "coordinates": best_match["coordinates"] if best_match else grobid_table.get("coordinates"),
                "vision_index": best_match_idx,
            })
    elif vision_tables and any(g.get("caption_coordinates") for g in grobid_metadata):
        # Match by caption proximity to vision table (caption above/below)
        for grobid_table in grobid_metadata:
            best_match_idx = None
            best_score = None

            cap_bbox = grobid_table.get("caption_coordinates")
            cap_page = grobid_table.get("caption_page") or grobid_table.get("page")
            if not cap_bbox:
                # If no caption bbox, fallback to sequential in later block
                break

            candidates = []
            for idx, vt in enumerate(vision_tables):
                if idx in used_vision:
                    continue
                if cap_page and vt.get("page") and cap_page != vt.get("page"):
                    continue
                candidates.append(idx)

            for idx in candidates:
                vt = vision_tables[idx]
                vt_bbox = vt.get("coordinates")
                if not vt_bbox:
                    continue

                # Prefer captions that are horizontally aligned with the table
                h_overlap = _horizontal_overlap_ratio(cap_bbox, vt_bbox)
                penalty = 10000.0 if h_overlap < 0.1 else 0.0

                # Vertical distance: caption usually above or below table
                _, cap_y1, _, cap_y2 = cap_bbox
                _, vt_y1, _, vt_y2 = vt_bbox
                if cap_y2 <= vt_y1:
                    dist = vt_y1 - cap_y2  # caption above
                elif vt_y2 <= cap_y1:
                    dist = cap_y1 - vt_y2  # caption below
                else:
                    # Overlapping vertically: use center distance
                    cap_center = (cap_y1 + cap_y2) / 2
                    vt_center = (vt_y1 + vt_y2) / 2
                    dist = abs(vt_center - cap_center)

                score = dist + penalty
                if best_score is None or score < best_score:
                    best_score = score
                    best_match_idx = idx

            best_match = vision_tables[best_match_idx] if best_match_idx is not None else None
            if best_match_idx is not None:
                used_vision.add(best_match_idx)

            matched_tables.append({
                "table_number": grobid_table["table_id"],
                "caption": grobid_table.get("caption"),
                "title": grobid_table.get("title"),
                "grobid_df": grobid_table.get("grobid_df"),
                "image": best_match["image"] if best_match else None,
                "page": best_match["page"] if best_match else grobid_table.get("page"),
                "coordinates": best_match["coordinates"] if best_match else grobid_table.get("coordinates"),
                "vision_index": best_match_idx,
            })
    else:
        # Fallback: sequential matching
        vision_idx = 0
        for grobid_table in grobid_metadata:
            best_match = None
            if vision_idx < len(vision_tables):
                best_match = vision_tables[vision_idx]
                vision_idx += 1

            matched_tables.append({
                "table_number": grobid_table["table_id"],
                "caption": grobid_table.get("caption"),
                "title": grobid_table.get("title"),
                "grobid_df": grobid_table.get("grobid_df"),
                "image": best_match["image"] if best_match else None,
                "page": best_match["page"] if best_match else grobid_table.get("page"),
                "coordinates": best_match["coordinates"] if best_match else grobid_table.get("coordinates"),
                "vision_index": vision_idx - 1 if best_match else None,
            })

        used_vision = set(range(vision_idx))

    # Handle any remaining vision tables that weren't matched to GROBID
    for idx, vt in enumerate(vision_tables):
        if idx in used_vision:
            continue
        matched_tables.append({
            "table_number": len(matched_tables) + 1,
            "caption": None,
            "title": None,
            "grobid_df": None,
            "image": vt["image"],
            "page": vt["page"],
            "coordinates": vt["coordinates"],
            "vision_index": idx,
        })

    return matched_tables


def extract_unified_tables(
    pdf_path: str,
    xml_path: str,
    use_dolphin: bool = True
) -> Tuple[List[Dict], Optional[str]]:
    """
    Unified table extraction pipeline.
    
    Combines:
    1. GROBID → table captions (semantic truth)
    2. Layout Parser → table locations (spatial)
    3. Dolphin → table cell content
    
    Parameters
    ----------
    pdf_path : str
        Path to PDF file
    xml_path : str
        Path to GROBID XML file
    use_dolphin : bool
        Whether to process tables with Dolphin
        
    Returns
    -------
    Tuple[List[Dict], Optional[str]]
        (list of unified table dicts, error_message)
        
    Each table dict contains:
    - table_number: sequential table number
    - caption: table caption from GROBID
    - title: table title from GROBID
    - page: page number where table was found
    - coordinates: (x1, y1, x2, y2) bounding box
    - image: PIL Image of table
    - grobid_df: DataFrame from GROBID (may be incomplete)
    - dolphin_df: DataFrame from Dolphin (if processed)
    - dolphin_markdown: Markdown text from Dolphin (if processed)
    """
    # Step 1: Extract GROBID metadata
    try:
        grobid_metadata = extract_grobid_table_metadata(xml_path)
    except Exception as e:
        return [], f"GROBID extraction failed: {e}"
    
    # Step 2: Extract vision table locations
    vision_tables, vision_error = extract_vision_table_locations(pdf_path)
    if vision_error and not vision_tables:
        # If vision fails, we can still use GROBID data
        vision_tables = []
    
    # Step 3: Match tables
    matched_tables = match_tables_by_page_and_spatial(
        grobid_metadata, vision_tables, pdf_path
    )
    
    # Step 4: Process with Dolphin if requested
    if use_dolphin:
        # Collect images from matched tables
        table_images = [t["image"] for t in matched_tables if t["image"] is not None]
        
        if table_images:
            dolphin_results, dolphin_error = process_tables_with_dolphin(table_images)
            
            if dolphin_results:
                # Map Dolphin results back to matched tables
                dolphin_idx = 0
                for table in matched_tables:
                    if table["image"] is not None and dolphin_idx < len(dolphin_results):
                        result = dolphin_results[dolphin_idx]
                        
                        # Handle markdown - could be file path or text
                        md_path = result.get("md_path") or result.get("markdown")
                        md_text = None
                        
                        if md_path and os.path.exists(md_path):
                            # It's a file path, read it
                            with open(md_path, "r", encoding="utf-8") as f:
                                md_text = f.read()
                            table["dolphin_markdown"] = md_text
                        else:
                            # It's text or None
                            md_text = result.get("text") or md_path
                            table["dolphin_markdown"] = md_text
                        
                        # Try to convert to DataFrame
                        from pipeline.extractors.dolphin_extractor import extract_table_dataframe_from_dolphin
                        if md_text:
                            result_for_df = {"markdown": md_text, "text": md_text}
                            table["dolphin_df"] = extract_table_dataframe_from_dolphin(result_for_df)
                        else:
                            table["dolphin_df"] = None
                        
                        dolphin_idx += 1
    
    return matched_tables, None
