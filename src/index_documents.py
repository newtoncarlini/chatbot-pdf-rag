from pathlib import Path
import pickle
import faiss

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

PDF_DIR = Path("inputs/pdfs")
VECTORSTORE_DIR = Path("vectorstore")

MODEL_NAME = "all-MiniLM-L6-v2"


def extract_text_from_pdf(pdf_path: Path):

    reader = PdfReader(str(pdf_path))
    text = []

    for page in reader.pages:

        page_text = page.extract_text()

        if page_text:
            text.append(page_text)

    return "\n".join(text)


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100):

    chunks = []
    start = 0

    while start < len(text):

        end = start + chunk_size
        chunks.append(text[start:end])

        start += chunk_size - overlap

    return chunks


def main():

    documents = []
    metadata = []

    pdf_files = list(PDF_DIR.glob("*.pdf"))

    if not pdf_files:
        print("Nenhum PDF encontrado em inputs/pdfs/")
        return

    for pdf_file in pdf_files:

        text = extract_text_from_pdf(pdf_file)

        chunks = chunk_text(text)

        for i, chunk in enumerate(chunks):

            documents.append(chunk)

            metadata.append({
                "source": pdf_file.name,
                "chunk": i
            })

    model = SentenceTransformer(MODEL_NAME)

    embeddings = model.encode(documents, convert_to_numpy=True)

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)

    index.add(embeddings)

    VECTORSTORE_DIR.mkdir(exist_ok=True)

    faiss.write_index(index, "vectorstore/index.faiss")

    with open("vectorstore/metadata.pkl", "wb") as f:

        pickle.dump({
            "documents": documents,
            "metadata": metadata
        }, f)

    print("Base vetorial criada com sucesso.")
    print(f"Chunks indexados: {len(documents)}")


if __name__ == "__main__":
    main()
