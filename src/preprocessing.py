"""Text extraction and cleaning for medical reports."""
import re

from pypdf import PdfReader


def extract_text_from_pdf(pdf_path: str) -> str:
    """Read every page of a PDF and return one cleaned string."""
    reader = PdfReader(pdf_path)
    pages = [(page.extract_text() or "") for page in reader.pages]
    return clean_text("\n".join(pages))


def clean_text(text: str) -> str:
    """Collapse whitespace and strip page-number artifacts like '-1-'."""
    text = re.sub(r"-\s*\d+\s*-", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def lead_sentences(text: str, n: int = 3) -> str:
    """Lead-N baseline: the first n sentences of the text."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return " ".join(sentences[:n])
