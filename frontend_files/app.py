
import streamlit as st
import requests
import os


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

# The backend address can be overridden with an environment variable so the
# container can be pointed at a different host without rebuilding the image.
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:7860")

# Seconds to wait for the API. The backend allows 120 seconds for a slow model
# response, so the client waits slightly longer before giving up.
REQUEST_TIMEOUT = 150


def show_answer(text):
    """
    Render an answer, escaping dollar signs.

    Streamlit's markdown treats text between two dollar signs as LaTeX, so an
    answer quoting two amounts ("$50 per night ... $150 per stay") renders the
    text between them as a formula. Escaping the dollar signs keeps prices
    readable, which matters for a tool whose answers are mostly fees.
    """
    st.write(text.replace("$", r"\$"))


# ---------------------------------------------------------
# Page configuration
# ---------------------------------------------------------

st.set_page_config(
    page_title="Aurora Stays",
    page_icon="🏨",
    layout="wide"
)


# ---------------------------------------------------------
# Sidebar  -  Model parameters
# ---------------------------------------------------------

with st.sidebar:

    st.header("⚙️ Parameters")

    # Defaults to 10 to match the retrieval depth selected during offline
    # evaluation, so the app behaves like the system that was measured.
    k = st.slider(
        "k (chunks to retrieve)",
        min_value=1,
        max_value=15,
        value=10,
        help="Number of relevant chunks fetched from the vector store. "
             "The evaluated configuration uses 10."
    )

    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=0.0,
        step=0.1,
        help="Higher values make the output more creative; lower values make it more focused. "
             "Policy answers are evaluated at 0.0 for reproducibility."
    )

    max_tokens = st.slider(
        "Max tokens",
        min_value=64,
        max_value=2048,
        value=512,
        step=64,
        help="Maximum number of tokens in the generated answer."
    )


# ---------------------------------------------------------
# Main area
# ---------------------------------------------------------

st.title("🏨 Aurora Stays")
st.write("Ask a question about AuroraStay hotel policies.")


# ---------------------------------------------------------
# Response type selection (two options only)
# ---------------------------------------------------------

response_type = st.radio(
    "Response mode",
    ["Answer only", "Answer + Relevant Chunks"],
    horizontal=True
)


# ---------------------------------------------------------
# Query input
# ---------------------------------------------------------

query = st.text_input(
    "Your question",
    placeholder="e.g., What is the pet fee at ASH-CHI Loop, and does it apply to service animals?"
)


# ---------------------------------------------------------
# Submit
# ---------------------------------------------------------

if st.button("Submit", type="primary"):

    if not query.strip():
        st.warning("Please enter a question.")

    else:

        # Pick endpoint
        if response_type == "Answer only":
            endpoint = "/v1/answer"
        else:
            endpoint = "/v1/answer_with_relevant_chunks"

        # Build request payload with parameters
        payload = {
            "query": query,
            "k": k,
            "temperature": temperature,
            "max_tokens": max_tokens
        }

        try:
            with st.spinner("Thinking…"):
                response = requests.post(
                    f"{BACKEND_URL}{endpoint}",
                    json=payload,
                    timeout=REQUEST_TIMEOUT
                )

            if response.status_code == 200:

                result = response.json()

                # -- Answer only --------------------------------
                if response_type == "Answer only":

                    st.subheader("Answer")
                    show_answer(result["answer"])

                # -- Answer + Relevant Chunks -------------------
                else:

                    st.subheader("Answer")
                    show_answer(result["answer"])

                    st.subheader("Relevant Chunks")
                    for i, chunk in enumerate(result["relevant_chunks"], start=1):
                        with st.expander(f"Chunk {i}"):
                            st.write(chunk)

            else:
                # The API returns a JSON body describing what went wrong.
                # Showing it makes a bad request diagnosable from the UI.
                try:
                    detail = response.json().get("error", response.text)
                except ValueError:
                    detail = response.text

                st.error(
                    f"The RAG API returned status {response.status_code}: {detail}"
                )

        except requests.exceptions.Timeout:
            st.error(
                f"The request timed out after {REQUEST_TIMEOUT} seconds. "
                "The backend may still be loading the embedding model on first use."
            )

        except requests.exceptions.RequestException:
            st.error(
                "Unable to connect to the RAG API at "
                f"{BACKEND_URL}. Please make sure the backend service is running."
            )
