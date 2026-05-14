"""
pdf_extractor.py
----------------
Handles extraction of raw text from uploaded PDF files using PyPDF2.
"""

import PyPDF2


def extract_text_from_pdf(uploaded_file) -> str:
    """
    Extract and concatenate text from all pages of a PDF file.

    Args:
        uploaded_file: A file-like object (e.g., from st.file_uploader).

    Returns:
        A single string containing all extracted text from the PDF,
        or an empty string if extraction fails.
    """
    full_text = []
    try:
        reader = PyPDF2.PdfReader(uploaded_file)
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                full_text.append(page_text)
    except Exception as e:
        print(f"[pdf_extractor] Error reading PDF: {e}")
        return ""

    return "\n".join(full_text)
