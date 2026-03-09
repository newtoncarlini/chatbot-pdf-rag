from pathlib import Path
from pypdf import PdfReader

PDF_DIR = Path("inputs/pdfs")

def extract_text_from_pdf(pdf_path: Path) -> str:
    reader = PdfReader(str(pdf_path))
    text = []

    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text.append(page_text)

    return "\n".join(text)

if __name__ == "__main__":

    for pdf_file in PDF_DIR.glob("*.pdf"):
        content = extract_text_from_pdf(pdf_file)

        print(f"\n--- {pdf_file.name} ---\n")
        print(content[:1500])
