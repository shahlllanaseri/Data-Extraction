import os
import zipfile

import streamlit as st
import requests

from pipeline.grobid.grobid_client import process_pdf, process_pdfs_in_dir, extract_tables, check_grobid_server
from run_dolphin_on_pngs import dolphin_md_to_dataframe, merge_csv_files
from pipeline.extractors.dolphin_extractor import (
    save_table_images,
    process_tables_with_dolphin,
    extract_table_dataframe_from_dolphin
)
from pipeline.unified_table_extractor import (
    extract_unified_tables,
    extract_grobid_table_metadata,
    extract_vision_table_locations,
    match_tables_by_page_and_spatial,
)



st.title("Scientific Table Extraction")

st.write(
    "Upload a **single PDF** or a **ZIP file containing multiple PDFs**. "
    "They will be converted to TEI XML via GROBID."
)

upload_type = st.radio(
    "What do you want to upload?",
    options=["Single PDF", "ZIP of PDFs"],
    horizontal=True,
)

if upload_type == "Single PDF":
    uploaded_file = st.file_uploader("Upload PDF", type="pdf")

    if uploaded_file:
        os.makedirs("data/pdfs", exist_ok=True)
        os.makedirs("data/xmls", exist_ok=True)

        pdf_path = os.path.join("data", "pdfs", "temp.pdf")
        with open(pdf_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        # Option to use unified pipeline
        use_unified = st.checkbox(
            "Use unified pipeline (GROBID + Layout Parser + Dolphin)", 
            value=False,
            help="Combines GROBID captions, Layout Parser locations, and Dolphin content"
        )
        
        # Option to enable vision-based detection (legacy)
        enable_vision = st.checkbox("Enable vision-based table detection (requires layoutparser)", value=False)
        
        if st.button("Run Extraction for this PDF"):
            # Check GROBID server before processing
            if not check_grobid_server():
                st.error("❌ **GROBID server is not running!**")
                st.info("💡 **Please start GROBID server first:**")
                st.code("docker run -p 8070:8070 lfoppiano/grobid:0.8.0", language="bash")
                st.info("Or check if GROBID is running on a different port and set GROBID_URL environment variable.")
                st.stop()
            
            if use_unified:
                # Unified pipeline: GROBID + Layout Parser + Dolphin
                st.info("Running unified extraction pipeline...")
                st.info("Step 1/3: Processing with GROBID...")
                try:
                    xml_path = process_pdf(pdf_path, "data/xmls")
                    st.success(f"Created XML: {xml_path}")
                except requests.exceptions.ReadTimeout as e:
                    st.error(f"⏱️ **Timeout Error**: {str(e)}")
                    st.info("💡 **Tips to resolve:**")
                    st.markdown("""
                    - The PDF may be very large. Try processing a smaller PDF or split it.
                    - Increase the timeout by setting environment variable: `export GROBID_TIMEOUT=1200` (20 minutes)
                    - Check if GROBID server is running properly: `docker ps` or check GROBID logs
                    - Restart GROBID server if it seems stuck
                    """)
                    st.stop()
                except requests.exceptions.ConnectionError as e:
                    st.error(f"🔌 **Connection Error**: {str(e)}")
                    st.stop()
                except Exception as e:
                    st.error(f"❌ **Error processing PDF**: {str(e)}")
                    st.stop()
                
                st.info("Step 2/3: Detecting table locations with Layout Parser...")
                st.info("Step 3/3: Extracting table content with Dolphin...")
                
                unified_tables, error = extract_unified_tables(pdf_path, xml_path, use_dolphin=True)
                
                if unified_tables:
                    st.success(f"✅ Found {len(unified_tables)} table(s) with unified pipeline")
                    
                    for table in unified_tables:
                        # Display table header
                        table_num = table.get("table_number", 0)
                        st.subheader(f"Table {table_num}")
                        
                        # Display caption prominently
                        caption = table.get("caption")
                        title = table.get("title")
                        
                        if caption or title:
                            st.markdown("---")
                            if caption:
                                st.markdown(f"### 📋 **Caption:** {caption}")
                            if title and title != caption:
                                st.markdown(f"### 📌 **Title:** {title}")
                            st.markdown("---")
                        else:
                            st.info("⚠️ No caption found for this table")
                        
                        # Show metadata
                        col1, col2 = st.columns(2)
                        with col1:
                            if table.get("page"):
                                st.write(f"**Page:** {table['page']}")
                        with col2:
                            if table.get("coordinates"):
                                st.write(f"**Location:** Detected")
                        
                        # Show table image if available
                        if table.get("image"):
                            st.image(table["image"], width='stretch')
                        
                        # Show DataFrame - prefer Dolphin, fallback to GROBID
                        df_to_show = None
                        df_source = None
                        
                        if table.get("dolphin_df") is not None and not table["dolphin_df"].empty:
                            df_to_show = table["dolphin_df"]
                            df_source = "Dolphin"
                        elif table.get("grobid_df") is not None:
                            df_to_show = table["grobid_df"]
                            df_source = "GROBID"
                            # Remove metadata columns from display
                            if "_table_caption" in df_to_show.columns:
                                df_to_show = df_to_show.drop(columns=["_table_caption", "_table_title", "_table_id"], errors='ignore')
                        
                        if df_to_show is not None:
                            st.write(f"**Table Data ({df_source}):**")
                            st.dataframe(df_to_show)
                        else:
                            st.info("No table data extracted")
                        
                        # Show Dolphin markdown if available
                        if table.get("dolphin_markdown"):
                            with st.expander("View Dolphin Markdown"):
                                st.code(table["dolphin_markdown"], language="markdown")
                        
                        st.divider()
                else:
                    if error:
                        st.warning(f"Unified extraction: {error}")
                    else:
                        st.info("No tables found with unified pipeline")
            else:
                # Original separate pipelines
                st.info("Running GROBID on single PDF...")
                try:
                    xml_path = process_pdf(pdf_path, "data/xmls")
                    st.success(f"Created XML: {xml_path}")
                except requests.exceptions.ReadTimeout as e:
                    st.error(f"⏱️ **Timeout Error**: {str(e)}")
                    st.info("💡 **Tips to resolve:**")
                    st.markdown("""
                    - The PDF may be very large. Try processing a smaller PDF or split it.
                    - Increase the timeout by setting environment variable: `export GROBID_TIMEOUT=1200` (20 minutes)
                    - Check if GROBID server is running properly: `docker ps` or check GROBID logs
                    - Restart GROBID server if it seems stuck
                    """)
                    st.stop()
                except requests.exceptions.ConnectionError as e:
                    st.error(f"🔌 **Connection Error**: {str(e)}")
                    st.info("💡 **Make sure GROBID server is running:**")
                    st.code("docker run -p 8070:8070 lfoppiano/grobid:0.8.0", language="bash")
                    st.stop()
                except Exception as e:
                    st.error(f"❌ **Error processing PDF**: {str(e)}")
                    st.stop()

                st.info("Extracting tables from XML...")
                tables = extract_tables(xml_path)

                if tables:
                    st.success(f"Found {len(tables)} table(s) from XML")
                    for i, df in enumerate(tables):
                        # Pull caption/title metadata if available
                        caption = df["_table_caption"].iloc[0] if "_table_caption" in df.columns else ""
                        title = df["_table_title"].iloc[0] if "_table_title" in df.columns else ""
                        label = caption or title or f"Table {i + 1}"
                        st.subheader(f"{label} (XML)")
                        st.dataframe(df)
                else:
                    st.info("No tables found in XML")

                # Vision-based detection (optional) - extracts table images for use with Dolphin
                if enable_vision:
                    st.info("Detecting tables visually from PDF...")
                    vision_tables, error_msg = extract_vision_table_locations(pdf_path)
                    if vision_tables:
                        st.success(f"Found {len(vision_tables)} table image(s) via vision model")

                        # Match vision tables to GROBID captions
                        grobid_metadata = extract_grobid_table_metadata(xml_path)
                        matched_tables = match_tables_by_page_and_spatial(
                            grobid_metadata, vision_tables, pdf_path
                        )

                        # Prepare images for Dolphin in the matched order
                        table_images = [t["image"] for t in matched_tables if t["image"] is not None]

                        # Save table images
                        table_images_dir = os.path.join("data", "table_images")
                        saved_image_paths = save_table_images(table_images, table_images_dir)
                        st.info(f"💾 Saved {len(saved_image_paths)} table image(s) to {table_images_dir}")

                        # Process with Dolphin
                        st.info("Processing table images with Dolphin...")
                        dolphin_results, dolphin_error = process_tables_with_dolphin(table_images)

                        if dolphin_results:
                            st.success(f"✅ Processed {len(dolphin_results)} table(s) with Dolphin")

                            dolphin_idx = 0
                            for i, table in enumerate(matched_tables):
                                if table.get("image") is None:
                                    continue

                                st.subheader(f"Table {i + 1} (Vision + Dolphin)")

                                caption = table.get("caption") or table.get("title")
                                if caption:
                                    st.markdown("---")
                                    st.markdown(f"### 📋 **Caption:** {caption}")
                                    st.markdown("---")
                                else:
                                    st.info("⚠️ No caption found for this table")

                                st.image(table["image"], width='stretch')

                                if dolphin_idx < len(dolphin_results):
                                    result = dolphin_results[dolphin_idx]
                                    dolphin_idx += 1

                                    # Show Dolphin extraction result
                                    if result.get("md_path"):
                                        st.write("**Dolphin Extraction Result (Markdown file):**")
                                        md_path = result["md_path"]
                                        st.code(open(md_path, "r", encoding="utf-8").read(), language="markdown")

                                        df = dolphin_md_to_dataframe(md_path)
                                        if df is not None:
                                            st.write("**Extracted DataFrame:**")
                                            st.dataframe(df)
                                        else:
                                            st.warning("Could not parse Dolphin result into a DataFrame.")
                        else:
                            if dolphin_error:
                                st.warning(f"Dolphin processing: {dolphin_error}")
                            else:
                                st.info("No results from Dolphin processing")
                    else:
                        if error_msg:
                            st.warning(f"Vision-based table detection: {error_msg}")
                        else:
                            st.info("No tables detected via vision model.")
                else:
                    st.info("💡 Tip: Enable vision-based detection above to extract table images and process with Dolphin")


            

else:
    uploaded_zip = st.file_uploader("Upload ZIP containing PDFs", type="zip")

    if uploaded_zip:
        os.makedirs("data/pdfs/batch", exist_ok=True)
        os.makedirs("data/xmls/batch", exist_ok=True)

        zip_path = os.path.join("data", "pdfs", "batch_pdfs.zip")
        with open(zip_path, "wb") as f:
            f.write(uploaded_zip.getbuffer())

        extract_dir = os.path.join("data", "pdfs", "batch")

        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            zip_ref.extractall(extract_dir)

        if st.button("Run Extraction for all PDFs in ZIP"):
            # Check GROBID server before processing
            if not check_grobid_server():
                st.error("❌ **GROBID server is not running!**")
                st.info("💡 **Please start GROBID server first:**")
                st.code("docker run -p 8070:8070 lfoppiano/grobid:0.8.0", language="bash")
                st.stop()
            
            st.info("Running GROBID on all PDFs in ZIP...")
            try:
                xml_paths = process_pdfs_in_dir(extract_dir, "data/xmls/batch")
                st.success(f"Processed {len(xml_paths)} PDF(s).")
                st.write("XML files created:")
                for path in xml_paths:
                    st.write(f"- {path}")
            except requests.exceptions.ReadTimeout as e:
                st.error(f"⏱️ **Timeout Error**: {str(e)}")
                st.info("💡 **Tips to resolve:**")
                st.markdown("""
                - One or more PDFs may be very large. Try processing smaller PDFs or split them.
                - Increase the timeout by setting environment variable: `export GROBID_TIMEOUT=1200` (20 minutes)
                - Check if GROBID server is running properly: `docker ps` or check GROBID logs
                - Restart GROBID server if it seems stuck
                """)
            except requests.exceptions.ConnectionError as e:
                st.error(f"🔌 **Connection Error**: {str(e)}")
                st.info("💡 **Make sure GROBID server is running:**")
                st.code("docker run -p 8070:8070 lfoppiano/grobid:0.8.0", language="bash")
            except Exception as e:
                st.error(f"❌ **Error processing PDFs**: {str(e)}")
