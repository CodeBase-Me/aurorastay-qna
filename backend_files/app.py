
# Import necessary libraries
from flask import Flask, request, jsonify
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Import RAG utility functions
from rag_utils import retrieve, rag


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

EMBED_MODEL = "HarishMaths/Hotel-Policy-Embedding"
VECTORSTORE_PATH = "faiss_index"

# Default retrieval depth. This matches the value selected during offline
# evaluation, so the deployed API behaves like the system that was measured.
DEFAULT_K = 10


# ---------------------------------------------------------
# Initialize the Flask application
# ---------------------------------------------------------

rag_api = Flask("Aurora Stay API")


# ---------------------------------------------------------
# Load the embedding model
# ---------------------------------------------------------

embeddings = HuggingFaceEmbeddings(
    model_name=EMBED_MODEL,
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)


# ---------------------------------------------------------
# Load the saved FAISS vector store
# ---------------------------------------------------------

vectorstore = FAISS.load_local(
    VECTORSTORE_PATH,
    embeddings,
    allow_dangerous_deserialization=True
)

print(f"Vectors stored: {vectorstore.index.ntotal}")


# ---------------------------------------------------------
# Request validation
# ---------------------------------------------------------

def read_request():
    """
    Read and validate the JSON body of an inference request.

    Returns (payload, None) when the request is usable, or (None, message)
    describing what is wrong. Validating here keeps every endpoint consistent
    and means a malformed request produces a clear 400 rather than an
    unhandled exception and a 500 with a stack trace.
    """
    data = request.get_json(silent=True)

    if data is None:
        return None, "Request body must be valid JSON with a Content-Type of application/json."

    if "query" not in data:
        return None, "Missing required field: 'query'."

    query = data["query"]

    if not isinstance(query, str) or not query.strip():
        return None, "Field 'query' must be a non-empty string."

    # Retrieval depth must be a positive integer; fall back to the evaluated
    # default when the caller does not supply one.
    k = data.get("k", DEFAULT_K)

    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        return None, "Field 'k' must be a positive integer."

    return {
        "query": query,
        "k": k,
        "model_name": data.get("model_name", "gpt-4o-mini"),
        "temperature": data.get("temperature", 0.0),
        "top_p": data.get("top_p", 1.0),
        "max_tokens": data.get("max_tokens", 512),
    }, None


# ---------------------------------------------------------
# Default route
# ---------------------------------------------------------

@rag_api.get("/")
def home():
    """
    Handles GET requests to the root URL.
    """
    return "Welcome to the Aurora Stay RAG API!"


# ---------------------------------------------------------
# Health check
# ---------------------------------------------------------

@rag_api.get("/health")
def health():
    """
    Reports that the service is up and that the index loaded.
    Useful for confirming a deployment before sending real traffic.
    """
    return jsonify({
        "status": "ok",
        "vectors_indexed": vectorstore.index.ntotal,
        "default_k": DEFAULT_K
    })


# ---------------------------------------------------------
# Relevant chunks endpoint
# ---------------------------------------------------------

@rag_api.post("/v1/relevant_chunks")
def relevant_chunks():
    """
    Handles POST requests to /v1/relevant_chunks.

    Example request:
    {
        "query": "What is the pet fee at ASH-CHI Loop?",
        "k": 10
    }

    Returns the top-k relevant chunks retrieved from the vector store.
    """
    payload, error = read_request()

    if error:
        return jsonify({"error": error}), 400

    try:
        chunks = retrieve(
            query=payload["query"],
            k=payload["k"],
            vectorstore=vectorstore
        )
    except Exception as exc:
        # Retrieval failures are reported rather than surfaced as a stack trace.
        return jsonify({"error": "Retrieval failed.", "detail": str(exc)}), 500

    return jsonify({
        "query": payload["query"],
        "k": payload["k"],
        "relevant_chunks": chunks
    })


# ---------------------------------------------------------
# Answer with relevant chunks endpoint
# ---------------------------------------------------------

@rag_api.post("/v1/answer_with_relevant_chunks")
def answer_with_relevant_chunks():
    """
    Handles POST requests to /v1/answer_with_relevant_chunks.

    Returns both the generated answer and the chunks used to generate it,
    which lets a reviewer check the answer against its sources.
    """
    payload, error = read_request()

    if error:
        return jsonify({"error": error}), 400

    try:
        answer, chunks = rag(
            query=payload["query"],
            k=payload["k"],
            model_name=payload["model_name"],
            temperature=payload["temperature"],
            top_p=payload["top_p"],
            max_tokens=payload["max_tokens"],
            vectorstore=vectorstore
        )
    except Exception as exc:
        # The language model call can fail on credentials, quota or timeout.
        return jsonify({"error": "Answer generation failed.", "detail": str(exc)}), 500

    return jsonify({
        "query": payload["query"],
        "k": payload["k"],
        "model_name": payload["model_name"],
        "temperature": payload["temperature"],
        "top_p": payload["top_p"],
        "max_tokens": payload["max_tokens"],
        "relevant_chunks": chunks,
        "answer": answer
    })


# ---------------------------------------------------------
# Answer endpoint
# ---------------------------------------------------------

@rag_api.post("/v1/answer")
def answer():
    """
    Handles POST requests to /v1/answer.

    Returns only the generated answer.
    """
    payload, error = read_request()

    if error:
        return jsonify({"error": error}), 400

    try:
        generated_answer, _ = rag(
            query=payload["query"],
            k=payload["k"],
            model_name=payload["model_name"],
            temperature=payload["temperature"],
            top_p=payload["top_p"],
            max_tokens=payload["max_tokens"],
            vectorstore=vectorstore
        )
    except Exception as exc:
        return jsonify({"error": "Answer generation failed.", "detail": str(exc)}), 500

    return jsonify({
        "answer": generated_answer
    })


# ---------------------------------------------------------
# Catch-all for unknown routes
# ---------------------------------------------------------

@rag_api.errorhandler(404)
def not_found(_):
    """Returns JSON rather than an HTML error page for an unknown path."""
    return jsonify({"error": "Unknown endpoint."}), 404


# ---------------------------------------------------------
# Run the Flask application
# ---------------------------------------------------------

if __name__ == "__main__":
    # Gunicorn serves the app inside the container; this fallback is for local
    # runs. Binding to 0.0.0.0 makes the service reachable from outside the
    # container, and the debugger stays off outside development.
    rag_api.run(host="0.0.0.0", port=7860, debug=False)
