try:
    from pdf2image import convert_from_path
    import layoutparser as lp
    from PIL import Image
    LAYOUTPARSER_AVAILABLE = True
    IMPORT_ERROR = None
    # Check layoutparser version
    try:
        LP_VERSION = lp.__version__
    except:
        LP_VERSION = "unknown"
    
    # Workaround for PIL.Image.LINEAR issue in layoutparser 0.2.0
    # Some versions of layoutparser try to access Image.LINEAR incorrectly
    if not hasattr(Image, 'LINEAR'):
        try:
            # Try to add LINEAR if it's missing (shouldn't happen in Pillow 9.x, but just in case)
            Image.LINEAR = Image.Resampling.LINEAR if hasattr(Image, 'Resampling') else 1
        except:
            pass
except ImportError as e:
    LAYOUTPARSER_AVAILABLE = False
    IMPORT_ERROR = str(e)
    LP_VERSION = None


def extract_tables_from_pdf(pdf_path):
    """
    Extract table images from PDF using layoutparser vision model.
    
    Returns tuple: (table_images_list, error_message_string)
    - If successful: (list of PIL Images, None)
    - If failed: ([], error_message)
    """
    if not LAYOUTPARSER_AVAILABLE:
        error_msg = (
            f"LayoutParser not available. Import error: {IMPORT_ERROR}. "
            "Install with: pip install 'layoutparser[layoutmodels]' pdf2image"
        )
        return [], error_msg
    
    try:
        images = convert_from_path(pdf_path, dpi=200)
    except Exception as e:
        error_msg = f"Failed to convert PDF to images: {e}. Make sure poppler is installed (brew install poppler on macOS)."
        return [], error_msg
    
    model = None
    model_type = None
    
    try:
        # Check version and provide appropriate guidance
        if LP_VERSION and LP_VERSION.startswith("0.2"):
            error_msg = (
                f"LayoutParser version {LP_VERSION} is too old and doesn't support layout models. "
                "Please upgrade to a newer version: pip install --upgrade 'layoutparser[layoutmodels]' "
                "or install detectron2/paddlepaddle separately. "
                "Alternatively, use: pip install layoutparser[all]"
            )
            return [], error_msg
        
        # Try the newer API first
        if hasattr(lp, 'AutoLayoutModel'):
            try:
                model = lp.AutoLayoutModel(
                    "lp://PubLayNet/ppyolov2_r50vd_dcn_365e/config",
                    label_map={0: "Text", 1: "Title", 2: "List", 3: "Table", 4: "Figure"}
                )
                model_type = "AutoLayoutModel"
            except Exception as e:
                # If AutoLayoutModel fails, try PaddleDetectionLayoutModel
                pass
        
        if model is None and hasattr(lp, 'PaddleDetectionLayoutModel'):
            try:
                model = lp.PaddleDetectionLayoutModel(
                    "lp://PubLayNet/ppyolov2_r50vd_dcn_365e/config",
                    label_map={0: "Text", 1: "Title", 2: "List", 3: "Table", 4: "Figure"}
                )
                model_type = "PaddleDetectionLayoutModel"
            except Exception as e:
                pass
        
        if model is None and hasattr(lp, 'models') and hasattr(lp.models, 'AutoLayoutModel'):
            try:
                model = lp.models.AutoLayoutModel(
                    "lp://PubLayNet/ppyolov2_r50vd_dcn_365e/config",
                    label_map={0: "Text", 1: "Title", 2: "List", 3: "Table", 4: "Figure"}
                )
                model_type = "models.AutoLayoutModel"
            except Exception as e:
                pass
        
        if model is None:
            error_msg = (
                f"LayoutParser model classes not available or failed to initialize (version {LP_VERSION}). "
                "Available attributes: " + ", ".join([attr for attr in dir(lp) if 'Model' in attr or 'Layout' in attr][:5]) + ". "
                "Try: pip install --upgrade 'layoutparser[layoutmodels]' "
                "or: pip install layoutparser[all] detectron2"
            )
            return [], error_msg
            
    except Exception as e:
        error_str = str(e)
        # Check for Pillow compatibility issues
        if "LINEAR" in error_str or "PIL.Image" in error_str:
            error_msg = (
                f"Pillow (PIL) compatibility issue with layoutparser {LP_VERSION}: {e}. "
                "This is a known bug in layoutparser 0.2.0. "
                "Solutions:\n"
                "1. Upgrade layoutparser: pip install --upgrade layoutparser[all] detectron2\n"
                "2. Or try: pip uninstall layoutparser && pip install layoutparser[all]\n"
                "3. If upgrading doesn't work, this feature may not be available with your current setup."
            )
        else:
            error_msg = (
                f"Failed to load layout model (layoutparser {LP_VERSION}): {e}. "
                "Make sure you have installed: pip install 'layoutparser[layoutmodels]' "
                "and optionally: pip install paddlepaddle. "
                "If you see PIL.Image errors, try upgrading: pip install --upgrade layoutparser[all]"
            )
        return [], error_msg

    if model is None:
        error_msg = (
            f"Layout model failed to load (layoutparser {LP_VERSION}). "
            "PaddlePaddle is installed, but model initialization failed. "
            "This may be due to layoutparser 0.2.0 limitations. "
            "Try: pip install --upgrade layoutparser[all] detectron2"
        )
        return [], error_msg

    table_images = []
    total_blocks = 0

    for page_num, img in enumerate(images):
        try:
            layout = model.detect(img)
            for block in layout:
                total_blocks += 1
                if block.type == "Table":
                    # Crop the table region from the image
                    x_1, y_1, x_2, y_2 = block.coordinates
                    table_img = img.crop((x_1, y_1, x_2, y_2))
                    table_images.append(table_img)
        except Exception as e:
            error_msg = f"Error processing page {page_num + 1}: {e}"
            return [], error_msg

    if not table_images:
        error_msg = f"No tables detected in PDF. Model processed {len(images)} page(s) and found {total_blocks} layout blocks, but none were identified as tables."
        return [], error_msg

    return table_images, None
