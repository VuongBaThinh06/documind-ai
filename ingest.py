import json
import os
from pypdf import PdfReader
from openai import OpenAI
from dotenv import load_dotenv

# Load GEMINI_API_KEY from .env and point client to Gemini's OpenAI-compatible endpoint
load_dotenv()
client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

def extract_and_chunk_pdf(pdf_path: str, chunk_size: int = 700, overlap: int = 120) -> list[dict]:
    """Extract text page-by-page from a PDF and split into overlapping chunks with page metadata."""
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF file not found at: {pdf_path}")

    reader = PdfReader(pdf_path)
    chunks = []

    for page_idx, page in enumerate(reader.pages):
        raw_text = page.extract_text() or ""
        # Normalize extra whitespace and line breaks
        clean_text = " ".join(raw_text.split())
        if not clean_text:
            continue

        start = 0
        while start < len(clean_text):
            end = start + chunk_size
            chunk_text = clean_text[start:end]
            chunks.append({
                "page": page_idx + 1,
                "text": chunk_text
            })
            # Slide window forward by (chunk_size - overlap) so consecutive chunks share context
            start += (chunk_size - overlap)

    return chunks

def build_vector_store(pdf_path: str, output_path: str = "vector_store.json"):
    """Generate embeddings for all PDF chunks and save them to a local JSON vector store."""
    print(f"[1/3] Reading and chunking PDF: {pdf_path}...")
    chunks = extract_and_chunk_pdf(pdf_path)

    if not chunks:
        raise ValueError("No text extracted from PDF. The file might be a scanned image.")

    texts = [item["text"] for item in chunks]
    print(f"[2/3] Generating embeddings for {len(texts)} chunks...")

    # Batch all chunks in a single API call using Gemini's embedding model
    response = client.embeddings.create(
        model="gemini-embedding-001",
        input=texts
    )

    # Attach each embedding vector back to its corresponding chunk
    for idx, embedding_obj in enumerate(response.data):
        chunks[idx]["embedding"] = embedding_obj.embedding

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False)

    print(f"[3/3] Done! Saved {len(chunks)} vectors to '{output_path}'.")

if __name__ == "__main__":
    build_vector_store("data/sample.pdf")