# DocuMind AI — Grounded Document Q&A System (RAG)

DocuMind AI is a Retrieval-Augmented Generation (RAG) application that allows users to upload text-based PDF documents, index their contents into semantic vector embeddings, and ask grounded questions with verifiable page-level citations.

## Demo Preview
<img width="2549" height="908" alt="image" src="https://github.com/user-attachments/assets/b3c6f2dd-1785-481a-907d-253561f99309" />
<img width="2551" height="914" alt="image" src="https://github.com/user-attachments/assets/ed757298-5ec1-464c-9b9c-9cd171c44903" />
<img width="2546" height="911" alt="image" src="https://github.com/user-attachments/assets/71861f47-4b8e-4727-b2c8-3e8e4807242e" />
<img width="2544" height="915" alt="image" src="https://github.com/user-attachments/assets/66c528f6-ee64-4e49-a4eb-68e7bc42fd4b" />



## Architecture & Core Pipeline

The system separates document processing from query-time inference into two decoupled workflows:

1. **Offline Ingestion (`ingest.py`):**
   - Extracts text page-by-page using `pypdf` to preserve exact page numbers as metadata.
   - Splits text into overlapping windows (`chunk_size=700`, `overlap=120`) to prevent context loss across chunk boundaries.
   - Generates dense vector embeddings in batches via `gemini-embedding-001` and persists them to a local JSON vector store.

2. **Online Retrieval & Grounded Generation (`rag_engine.py`):**
   - Embeds incoming user queries into the same vector space and computes **Cosine Similarity** from scratch using `NumPy`.
   - Applies a similarity threshold guardrail (`score >= 0.25`) to reject out-of-scope queries early and reduce hallucination.
   - Injects the `top_k=4` retrieved chunks into a strict system prompt (`temperature=0.1`) that enforces `[Page X]` citations for every claim.

3. **Interactive Web Interface (`app.py`):**
   - Built with **Streamlit** for live PDF uploads, one-click indexing, and expandable source inspection showing raw chunks and similarity scores.

## Project Structure

```text
documind-ai/
├── ingest.py           # PDF parsing, overlapping chunking, and batch embedding pipeline
├── rag_engine.py       # NumPy cosine similarity retrieval and grounded LLM generation
├── app.py              # Streamlit web UI with source citation viewer
├── requirements.txt    # Project dependencies
└── .gitignore          # Excludes .env, venv/, uploaded PDFs, and local vector store
```

## Setup & Local Execution

1. **Clone the repository and activate a virtual environment:**
   ```bash
   git clone [https://github.com/](https://github.com/)VuongBaThinh06/documind-ai.git
   cd documind-ai
   python -m venv venv
   # Windows:
   .\venv\Scripts\activate
   # macOS / Linux:
   source venv/bin/activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables:**
   Create a `.env` file in the project root:
   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   ```

4. **Run the Streamlit app:**
   ```bash
   streamlit run app.py
   ```

## Future Improvements
- **Recursive / Semantic Chunking:** Split text on paragraph and sentence boundaries instead of fixed character offsets to avoid mid-word splits.
- **Hybrid Search (Dense + BM25):** Combine vector similarity with keyword matching for exact part numbers, acronyms, and proper nouns.
- **Persistent Vector Database:** Migrate from local JSON storage to ChromaDB or FAISS to scale across multi-document collections.
