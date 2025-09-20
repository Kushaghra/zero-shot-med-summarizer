import PyPDF2
import re

def extract_text_from_pdf(pdf_path):
    reader = PyPDF2.PdfReader(open(pdf_path, "rb"))
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return clean_text(text)

def clean_text(text):
    text = re.sub(r'\s+', ' ', text)
    return text.strip()