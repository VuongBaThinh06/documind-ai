import json
import os
import urllib.error
import urllib.request
import numpy as np
from openai import OpenAI
from dotenv import load_dotenv

# Load GEMINI_API_KEY from .env
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Keep OpenAI-compatible client for embeddings
client = OpenAI(
    api_key=GEMINI_API_KEY,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine similarity between two embedding vectors."""
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))

def get_candidate_models() -> list[str]:
    """Fetch active Gemini models that support text generation, ordered by preference."""
    url = f"https://generativelanguage.googleapis.com/v1beta/models?key={GEMINI_API_KEY}"
    with urllib.request.urlopen(url) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    excluded_tags = ("image", "audio", "tts", "embedding", "robotics", "computer-use")
    valid_models = [
        m["name"].replace("models/", "")
        for m in data.get("models", [])
        if "generateContent" in m.get("supportedGenerationMethods", [])
        and not any(tag in m["name"].lower() for tag in excluded_tags)
    ]

    # Prioritize general-purpose Flash models first, then keep remaining valid models as fallbacks
    prioritized = []
    for keyword in ("flash", "gemini"):
        for name in valid_models:
            if keyword in name.lower() and name not in prioritized:
                prioritized.append(name)

    return prioritized or valid_models

def generate_grounded_response(full_prompt: str) -> str:
    """Call Gemini's native generateContent endpoint with automatic model fallback."""
    candidates = get_candidate_models()
    if not candidates:
        raise RuntimeError("No text-generation models available for this API key.")

    payload = json.dumps({
        "contents": [{"parts": [{"text": full_prompt}]}],
        "generationConfig": {"temperature": 0.1}
    }).encode("utf-8")

    last_error = None
    for model_name in candidates:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={GEMINI_API_KEY}"
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST"
        )
        try:
            with urllib.request.urlopen(req) as resp:
                result = json.loads(resp.read().decode("utf-8"))
                return result["candidates"][0]["content"]["parts"][0]["text"]
        except urllib.error.HTTPError as e:
            last_error = e
            # Try the next available model if this one is unavailable (404) or rate-limited (429)
            if e.code in (404, 429):
                continue
            raise

    raise RuntimeError(f"All candidate Gemini models failed. Last error: {last_error}")

def retrieve_top_chunks(query: str, store_path: str = "vector_store.json", top_k: int = 4) -> list[dict]:
    """Embed the user query and return the top_k most semantically similar chunks."""
    if not os.path.exists(store_path):
        raise FileNotFoundError(f"Vector store not found at: {store_path}")

    with open(store_path, "r", encoding="utf-8") as f:
        store = json.load(f)

    # Convert the user's question into an embedding vector using the same model
    query_res = client.embeddings.create(
        model="gemini-embedding-001",
        input=[query]
    )
    query_vec = np.array(query_res.data[0].embedding)

    scored_chunks = []
    for item in store:
        doc_vec = np.array(item["embedding"])
        score = cosine_similarity(query_vec, doc_vec)
        scored_chunks.append({
            "score": score,
            "page": item["page"],
            "text": item["text"]
        })

    # Rank chunks from highest to lowest similarity score
    scored_chunks.sort(key=lambda x: x["score"], reverse=True)
    return scored_chunks[:top_k]

def ask_documind(query: str, store_path: str = "vector_store.json") -> dict:
    """Generate a grounded answer strictly from retrieved PDF chunks with page citations."""
    top_chunks = retrieve_top_chunks(query, store_path=store_path, top_k=4)

    # Guardrail: reject early if the closest chunk falls below the similarity threshold
    if not top_chunks or top_chunks[0]["score"] < 0.25:
        return {
            "answer": "I could not find relevant information in the uploaded document to answer this question.",
            "sources": []
        }

    context_blocks = [
        f"[Page {c['page']}] (Similarity: {c['score']:.2f}): {c['text']}"
        for c in top_chunks
    ]
    context_str = "\n\n---\n\n".join(context_blocks)

    prompt = f"""You are DocuMind AI, a strict document analysis assistant.
Follow these rules without exception:
1. Answer ONLY using facts explicitly stated in the provided CONTEXT below.
2. Do NOT use outside knowledge or extrapolate. If the CONTEXT lacks the answer, reply: "I cannot find this information in the provided document."
3. Cite the exact source page at the end of every key claim using the format [Page X].

CONTEXT:
{context_str}

QUESTION: {query}"""

    answer = generate_grounded_response(prompt)
    return {
        "answer": answer,
        "sources": top_chunks
    }

if __name__ == "__main__":
    # Quick CLI test against the generated vector store
    sample_question = "Summarize the main points of this document."
    print(f"Question: {sample_question}\n")
    result = ask_documind(sample_question)
    print("Answer:\n", result["answer"])
    print("\nTop retrieved sources:")
    for src in result["sources"]:
        print(f"- Page {src['page']} | Cosine Score: {src['score']:.3f}")