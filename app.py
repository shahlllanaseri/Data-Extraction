import os
import zipfile

import streamlit as st

from pipeline.grobid.grobid_client import process_pdf, process_pdfs_in_dir, extract_tables
from pipeline.extractors.vision_tables import extract_tables_from_pdf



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

        if st.button("Run Extraction for this PDF"):
            st.info("Running GROBID on single PDF...")
            xml_path = process_pdf(pdf_path, "data/xmls")

            st.success(f"Created XML: {xml_path}")


            st.info("Extracting tables from XML...")
            tables = extract_tables(xml_path)

            for i, df in enumerate(tables):
                st.subheader(f"Table {i + 1}")
                st.dataframe(df)    

            st.info("Detecting tables visually from PDF...")
            table_images, error_msg = extract_tables_from_pdf(pdf_path)
            if table_images:
                st.success(f"Found {len(table_images)} table(s) via vision model")
                for i, img in enumerate(table_images):
                    st.subheader(f"Detected Table (Vision) {i + 1}")
                    st.image(img)
            else:
                if error_msg:
                    st.warning(f"Vision-based table detection: {error_msg}")
                else:
                    st.info("No tables detected via vision model.")


            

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
            st.info("Running GROBID on all PDFs in ZIP...")
            xml_paths = process_pdfs_in_dir(extract_dir, "data/xmls/batch")

            st.success(f"Processed {len(xml_paths)} PDF(s).")
            st.write("XML files created:")
            for path in xml_paths:
                st.write(f"- {path}")
