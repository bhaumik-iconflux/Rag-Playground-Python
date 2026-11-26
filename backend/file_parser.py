"""
File Parser — Extract text from multiple file types.
Supported: .txt, .pdf, .docx, .md, .html, .csv, .pptx, .xlsx
"""

import os
import logging

# pypdf logs a warning for every malformed font-map line it works around; it recovers fine
logging.getLogger("pypdf").setLevel(logging.ERROR)

SUPPORTED_EXTENSIONS = {".txt", ".pdf", ".docx", ".md", ".html", ".csv", ".pptx", ".xlsx"}


def extract_text(file_path: str) -> str:
    """Extract text from a file based on its extension."""
    ext = os.path.splitext(file_path)[1].lower()

    parsers = {
        ".txt": _parse_txt,
        ".md": _parse_txt,        # Markdown is plain text
        ".pdf": _parse_pdf,
        ".docx": _parse_docx,
        ".html": _parse_html,
        ".csv": _parse_csv,
        ".pptx": _parse_pptx,
        ".xlsx": _parse_xlsx,
    }

    parser = parsers.get(ext)
    if not parser:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"Unsupported file type: {ext}. Supported: {supported}")

    return parser(file_path)


def _parse_txt(file_path: str) -> str:
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


def _parse_pdf(file_path: str) -> str:
    from pypdf import PdfReader

    reader = PdfReader(file_path)
    pages = []
    for i, page in enumerate(reader.pages, 1):
        # One malformed page (e.g. a broken font map) shouldn't fail the whole document
        try:
            text = page.extract_text()
        except Exception as e:
            print(f"⚠️  page {i} of {os.path.basename(file_path)} skipped: {e}")
            continue
        if text:
            pages.append(text)
    return "\n\n".join(pages)


def _parse_docx(file_path: str) -> str:
    from docx import Document

    doc = Document(file_path)
    paragraphs = []
    for para in doc.paragraphs:
        if para.text.strip():
            paragraphs.append(para.text)
    return "\n\n".join(paragraphs)


def _parse_html(file_path: str) -> str:
    from bs4 import BeautifulSoup

    with open(file_path, "r", encoding="utf-8") as f:
        soup = BeautifulSoup(f.read(), "html.parser")

    # Remove script and style tags
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()

    text = soup.get_text(separator="\n")
    # Clean up excessive blank lines
    lines = [line.strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def _parse_csv(file_path: str) -> str:
    import csv

    rows = []
    with open(file_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        headers = None
        for i, row in enumerate(reader):
            if i == 0:
                headers = row
                rows.append(" | ".join(row))
                rows.append("-" * 40)
            else:
                # Format as "Header1: Value1, Header2: Value2" for better embedding
                if headers:
                    pairs = [f"{h}: {v}" for h, v in zip(headers, row) if v.strip()]
                    rows.append(", ".join(pairs))
                else:
                    rows.append(" | ".join(row))
    return "\n".join(rows)


def _parse_pptx(file_path: str) -> str:
    from pptx import Presentation

    prs = Presentation(file_path)
    slides = []
    for i, slide in enumerate(prs.slides, 1):
        texts = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                for para in shape.text_frame.paragraphs:
                    text = para.text.strip()
                    if text:
                        texts.append(text)
        if texts:
            slides.append(f"--- Slide {i} ---\n" + "\n".join(texts))
    return "\n\n".join(slides)


def _parse_xlsx(file_path: str) -> str:
    from openpyxl import load_workbook

    wb = load_workbook(file_path, read_only=True, data_only=True)
    sheets = []
    for sheet_name in wb.sheetnames:
        ws = wb[sheet_name]
        rows = []
        headers = None
        for i, row in enumerate(ws.iter_rows(values_only=True)):
            # Skip completely empty rows
            values = [str(cell) if cell is not None else "" for cell in row]
            if not any(v.strip() for v in values):
                continue

            if i == 0:
                headers = values
                rows.append(" | ".join(values))
                rows.append("-" * 40)
            else:
                if headers:
                    pairs = [f"{h}: {v}" for h, v in zip(headers, values) if v.strip()]
                    rows.append(", ".join(pairs))
                else:
                    rows.append(" | ".join(values))

        if rows:
            sheets.append(f"=== Sheet: {sheet_name} ===\n" + "\n".join(rows))
    wb.close()
    return "\n\n".join(sheets)
