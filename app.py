import os
import streamlit as st
from ingest import build_vector_store
from rag_engine import ask_documind

st.set_page_config(page_title="DocuMind AI", page_icon="📄", layout="wide")
st.title("DocuMind AI — Document Q&A with RAG")
st.caption("Upload a PDF to index its contents and ask grounded questions with page-level citations.")

VECTOR_STORE_PATH = "vector_store.json"

# Sidebar for PDF upload and indexing
with st.sidebar:
    st.header("1. Upload & Index PDF")
    uploaded_file = st.file_uploader("Choose a text-based PDF file", type=["pdf"])

    if uploaded_file is not None:
        if st.button("Process & Build Index", type="primary", use_container_width=True):
            os.makedirs("data", exist_ok=True)
            saved_pdf_path = os.path.join("data", uploaded_file.name)

            with open(saved_pdf_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

            try:
                with st.spinner("Chunking PDF and generating embeddings..."):
                    build_vector_store(saved_pdf_path, VECTOR_STORE_PATH)
                st.session_state["indexed_file"] = uploaded_file.name
                st.success(f"Indexed '{uploaded_file.name}' successfully!")
            except Exception as e:
                st.error(f"Failed to process PDF: {e}")

    if "indexed_file" in st.session_state:
        st.info(f"Active document: **{st.session_state['indexed_file']}**")
    elif os.path.exists(VECTOR_STORE_PATH):
        st.info("Active vector store loaded from disk.")

# Main panel for asking questions
st.header("2. Ask a Question")
query = st.text_input(
    "Enter your question about the document:",
    placeholder="e.g., What are the main conclusions or key technical skills mentioned?"
)

if st.button("Ask DocuMind") and query.strip():
    if not os.path.exists(VECTOR_STORE_PATH):
        st.warning("Please upload and index a PDF file in the sidebar first.")
    else:
        with st.spinner("Retrieving relevant passages and generating answer..."):
            try:
                result = ask_documind(query.strip(), VECTOR_STORE_PATH)
                st.subheader("Answer")
                st.markdown(result["answer"])

                if result["sources"]:
                    with st.expander("View Retrieved Source Chunks & Similarity Scores"):
                        for idx, src in enumerate(result["sources"], start=1):
                            st.markdown(
                                f"**Source {idx} — Page {src['page']}** "
                                f"(`Cosine Score: {src['score']:.3f}`)"
                            )
                            st.caption(src["text"])
                            if idx < len(result["sources"]):
                                st.divider()
            except Exception as e:
                st.error(f"Error generating response: {e}")