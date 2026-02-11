# ============================================================
# Imports & Availability Checks
# ============================================================

try:
    from pdf2image import convert_from_path
    import layoutparser as lp
    from PIL import Image
    LAYOUTPARSER_AVAILABLE = True
    IMPORT_ERROR = None
    try:
        LP_VERSION = lp.__version__
    except Exception:
        LP_VERSION = "unknown"

    if not hasattr(Image, "LINEAR"):
        try:
            Image.LINEAR = Image.Resampling.LINEAR
        except Exception:
            pass
except ImportError as e:
    LAYOUTPARSER_AVAILABLE = False
    IMPORT_ERROR = str(e)
    LP_VERSION = None


try:
    from paddleocr import PaddleOCR
    PADDLEOCR_AVAILABLE = True
except ImportError:
    PADDLEOCR_AVAILABLE = False

try:
    import pytesseract
    TESSERACT_AVAILABLE = True
except ImportError:
    TESSERACT_AVAILABLE = False


# ============================================================
# OCR Cache
# ============================================================

_OCR_CACHE = {}

def _get_paddle_ocr():
    if "paddle" not in _OCR_CACHE:
        try:
            _OCR_CACHE["paddle"] = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
        except TypeError:
            _OCR_CACHE["paddle"] = PaddleOCR(use_angle_cls=True, lang="en")
    return _OCR_CACHE["paddle"]


# ============================================================
# Utility Functions
# ============================================================

def _horizontal_overlap_ratio(b1, b2):
    x1_1, _, x2_1, _ = b1
    x1_2, _, x2_2, _ = b2
    overlap = max(0, min(x2_1, x2_2) - max(x1_1, x1_2))
    w1 = max(1.0, x2_1 - x1_1)
    w2 = max(1.0, x2_2 - x1_2)
    return overlap / min(w1, w2)


def _preprocess_image_for_ocr(img):
    """Preprocess image to improve OCR accuracy."""
    import numpy as np
    import cv2
    from PIL import Image, ImageEnhance
    
    # Convert PIL to numpy
    img_array = np.array(img)
    
    # Convert to grayscale if color
    if len(img_array.shape) == 3:
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    else:
        gray = img_array
    
    # Increase contrast
    gray = cv2.convertScaleAbs(gray, alpha=1.5, beta=20)
    
    # Denoise
    gray = cv2.fastNlMeansDenoising(gray, None, h=10, templateWindowSize=7, searchWindowSize=21)
    
    # Sharpen
    kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
    gray = cv2.filter2D(gray, -1, kernel)
    
    # Convert back to PIL
    return Image.fromarray(gray)


def _ocr_text_from_image(img, method="paddleocr"):
    import numpy as np
    import cv2
    
    # Preprocess image for better OCR
    try:
        img = _preprocess_image_for_ocr(img)
    except Exception:
        pass  # Continue with original image if preprocessing fails

    if method == "paddleocr" and PADDLEOCR_AVAILABLE:
        try:
            ocr = _get_paddle_ocr()
            img_array = np.array(img)
            if len(img_array.shape) == 3:
                img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)

            try:
                result = ocr.ocr(img_array, cls=True)
            except TypeError:
                result = ocr.ocr(img_array)

            if not result or not result[0]:
                return ""

            texts = []
            for line in result[0]:
                if line and len(line) >= 2:
                    text = line[1][0]
                    if text.strip():
                        texts.append(text.strip())

            return " ".join(texts)

        except Exception:
            pass

    if TESSERACT_AVAILABLE:
        try:
            return pytesseract.image_to_string(img, config="--psm 6").strip()
        except Exception:
            return ""

    return ""


def _ocr_text_raw(img, method="paddleocr"):
    """OCR without preprocessing - direct OCR on image."""
    import numpy as np
    import cv2
    
    if method == "paddleocr" and PADDLEOCR_AVAILABLE:
        try:
            ocr = _get_paddle_ocr()
            img_array = np.array(img)
            if len(img_array.shape) == 3:
                img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)

            try:
                result = ocr.ocr(img_array, cls=True)
            except TypeError:
                result = ocr.ocr(img_array)

            if result and result[0]:
                texts = []
                for line in result[0]:
                    if line and len(line) >= 2:
                        text = line[1][0]
                        if text.strip():
                            texts.append(text.strip())
                if texts:
                    return " ".join(texts)
        except Exception:
            pass

    if TESSERACT_AVAILABLE:
        try:
            # Try different PSM modes for better text detection
            for psm in [6, 7, 11, 12]:
                try:
                    text = pytesseract.image_to_string(img, config=f"--psm {psm}").strip()
                    if text and len(text) >= 3:
                        return text
                except Exception:
                    continue
            # Fallback to default
            return pytesseract.image_to_string(img).strip()
        except Exception:
            return ""

    return ""


def _extend_caption_down(img, bbox, ocr_method="paddleocr", max_extra=60):
    x1, y1, x2, y2 = map(int, bbox)
    ny1 = y2
    ny2 = min(img.height, y2 + max_extra)
    if ny2 <= ny1:
        return ""
    extra_img = img.crop((x1, ny1, x2, ny2))
    return _ocr_text_from_image(extra_img, method=ocr_method)


# ============================================================
# Layout Model Loader
# ============================================================

def _load_layout_model():
    if LP_VERSION and LP_VERSION.startswith("0.2"):
        raise RuntimeError(
            "LayoutParser 0.2.x is unsupported. "
            "Upgrade with: pip install --upgrade layoutparser paddlepaddle"
        )

    errors = []

    if hasattr(lp, "PaddleDetectionLayoutModel"):
        try:
            return lp.PaddleDetectionLayoutModel(
                "lp://PubLayNet/ppyolov2_r50vd_dcn_365e/config",
                label_map={0: "Text", 1: "Title", 2: "List", 3: "Table", 4: "Figure"},
            )
        except Exception as e:
            errors.append(f"PaddleDetectionLayoutModel failed: {e}")

    if hasattr(lp, "AutoLayoutModel"):
        try:
            return lp.AutoLayoutModel(
                "lp://PubLayNet/ppyolov2_r50vd_dcn_365e/config",
                label_map={0: "Text", 1: "Title", 2: "List", 3: "Table", 4: "Figure"},
            )
        except Exception as e:
            errors.append(f"AutoLayoutModel failed: {e}")

    raise RuntimeError(
        "Layout model could not be loaded.\n"
        "This means NO backend (Paddle / Detectron2) is working.\n"
        "Errors:\n- " + "\n- ".join(errors)
    )



# ============================================================
# Table Caption Detection
# ============================================================

def detect_table_captions_from_layout(
    pdf_path,
    ocr_method="tesseract",
    padding=10,
    min_confidence=0.0,
    min_area_ratio=0.0,
    require_caption=False,
    min_width_ratio=0.0,
):
    """
    Detect table regions and their captions using Layout Parser + OCR.

    Optional filters to reduce false positives (regions wrongly detected as tables):
    - min_confidence: keep only tables with model score >= this (0.0–1.0). Use e.g. 0.7 to drop low-confidence detections.
    - min_area_ratio: keep only tables with area >= this fraction of page area (e.g. 0.01 = 1% of page).
    - require_caption: if True, keep only tables that have a caption like "Table 1" above them; drop the rest.
    - min_width_ratio: keep only tables with width >= this fraction of page width (e.g. 0.1 to drop very narrow strips).
    """
    import re
    import numpy as np
    import cv2
    from PIL import Image
    import pytesseract
    from pdf2image import convert_from_path

    # ===============================
    # Safety check
    # ===============================
    if not LAYOUTPARSER_AVAILABLE:
        return [], f"LayoutParser not available: {IMPORT_ERROR}"

    # ===============================
    # OCR helpers
    # ===============================
    def _preprocess_for_ocr(pil_img):
        img = np.array(pil_img.convert("L"))
        img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        return Image.fromarray(img)

    def _ocr_text(img, method="tesseract"):
        if method == "tesseract":
            proc = _preprocess_for_ocr(img)
            return pytesseract.image_to_string(
                proc,
                config="--psm 3"
            ).strip()
        elif method == "paddleocr":
            return _ocr_text_paddle(img)
        return ""

    # ===============================
    # Caption regex (header only)
    # ===============================
    caption_header = re.compile(
        r"^\s*(table|tab\.?|tbl\.?)\s*[\divxlcdm\-\.]+",
        re.IGNORECASE,
    )

    # ===============================
    # Helper: collect multiline caption blocks
    # ===============================
    def _collect_caption_blocks(start_block, text_blocks, table_bbox, max_gap=40):
        sx1, sy1, sx2, sy2 = start_block.coordinates
        _, table_top, _, _ = table_bbox

        collected = [start_block]
        last_y = sy2

        # sort text blocks top-to-bottom
        for blk in sorted(text_blocks, key=lambda b: b.coordinates[1]):
            bx1, by1, bx2, by2 = blk.coordinates

            # must be below the header line
            if by1 <= sy1:
                continue

            # stop if we reached the table
            if by1 >= table_top:
                break

            # stop if vertical gap too large
            if by1 - last_y > max_gap:
                break

            # must overlap horizontally
            if _horizontal_overlap_ratio(start_block.coordinates, blk.coordinates) < 0.3:
                break

            collected.append(blk)
            last_y = by2

        return collected

    # ===============================
    # Load PDF + model
    # ===============================
    images = convert_from_path(pdf_path, dpi=200)
    model = _load_layout_model()
    results = []

    # ===============================
    # Page loop
    # ===============================
    for page_num, img in enumerate(images):
        layout = model.detect(img)
        w_img = img.width
        h_img = img.height
        page_area = w_img * h_img

        tables = [b for b in layout if b.type == "Table"]
        # Optional: filter by model confidence score (if the block has .score)
        if min_confidence > 0:
            tables = [b for b in tables if getattr(b, "score", 1.0) >= min_confidence]
        # Optional: filter by minimum area (e.g. skip tiny false positives)
        if min_area_ratio > 0 and page_area > 0:
            def _area(b):
                x1, y1, x2, y2 = b.coordinates
                return max(0, x2 - x1) * max(0, y2 - y1)
            tables = [b for b in tables if _area(b) >= min_area_ratio * page_area]
        # Optional: filter by minimum width (e.g. skip very narrow strips)
        if min_width_ratio > 0 and w_img > 0:
            tables = [b for b in tables if (b.coordinates[2] - b.coordinates[0]) >= min_width_ratio * w_img]

        texts = [b for b in layout if b.type in ("Text", "Title")]

        for tbl in tables:
            t_x1, t_y1, t_x2, t_y2 = tbl.coordinates

            best_text = ""
            best_bbox = None
            best_score = None

            # ===============================
            # PASS 1: find caption header
            # ===============================
            for block in texts:
                b_x1, b_y1, b_x2, b_y2 = block.coordinates

                # basic geometric filtering
                if b_y2 >= t_y1:
                    continue

                if _horizontal_overlap_ratio(tbl.coordinates, block.coordinates) < 0.25:
                    continue

                # OCR only the header line
                crop = img.crop((
                    max(0, int(b_x1 - padding)),
                    max(0, int(b_y1 - padding)),
                    min(img.width, int(b_x2 + padding)),
                    min(img.height, int(b_y2 + padding)),
                ))

                text = _ocr_text(crop, method=ocr_method)
                if not text:
                    continue

                first_line = text.strip().split("\n")[0]

                if not caption_header.match(first_line):
                    continue

                # ===============================
                # MULTILINE FIX: collect continuation blocks
                # ===============================
                caption_blocks = _collect_caption_blocks(
                    block,
                    texts,
                    tbl.coordinates
                )

                # merge blocks into one bbox
                x1 = min(b.coordinates[0] for b in caption_blocks)
                y1 = min(b.coordinates[1] for b in caption_blocks)
                x2 = max(b.coordinates[2] for b in caption_blocks)
                y2 = max(b.coordinates[3] for b in caption_blocks)

                merged_bbox = (
                    max(0, int(x1 - padding)),
                    max(0, int(y1 - padding)),
                    min(img.width, int(x2 + padding)),
                    min(img.height, int(y2 + padding)),
                )

                merged_crop = img.crop(merged_bbox)

                full_text = _ocr_text(merged_crop, method=ocr_method)
                lines = [l.strip() for l in full_text.split("\n") if l.strip()]
                full_caption = " ".join(lines)

                # scoring: closer to table = better
                score = t_y1 - y2

                if best_score is None or score < best_score:
                    best_score = score
                    best_text = full_caption
                    best_bbox = merged_bbox

            # ===============================
            # Fallback: expanded strip above table
            # ===============================
            if not best_text:
                strip_h = int((t_y1) * 0.5)
                sy1 = max(0, int(t_y1 - strip_h))
                sy2 = int(t_y1 - 5)
                sx1 = max(0, int(t_x1 - padding * 3))
                sx2 = min(img.width, int(t_x2 + padding * 3))

                strip = img.crop((sx1, sy1, sx2, sy2))
                text = _ocr_text(strip, method=ocr_method)

                lines = [l.strip() for l in text.split("\n") if l.strip()]
                if lines and caption_header.match(lines[0]):
                    best_text = " ".join(lines)
                    best_bbox = (sx1, sy1, sx2, sy2)

            # ===============================
            # Final safety bbox
            # ===============================
            if best_bbox is None:
                best_bbox = (
                    max(0, int(t_x1 - padding)),
                    max(0, int(t_y1 - (t_y2 - t_y1) * 0.6)),
                    min(img.width, int(t_x2 + padding)),
                    int(t_y1),
                )

            # Optional: drop tables with no caption (reduces false positives when require_caption=True)
            if require_caption and not (best_text and best_text.strip()):
                continue

            results.append({
                "page": page_num + 1,
                "table_bbox": tbl.coordinates,
                "caption_text": best_text.strip() if best_text else "",
                "caption_bbox": best_bbox,
            })

    return results, None