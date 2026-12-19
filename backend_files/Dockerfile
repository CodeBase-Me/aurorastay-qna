
FROM python:3.13.15-slim

WORKDIR /app
COPY . .

RUN pip install --no-cache-dir --upgrade pip

# Install the CPU build of torch explicitly. The default wheel pulls in CUDA
# libraries worth gigabytes that a CPU-only container never uses.
RUN pip install --no-cache-dir \
    torch \
    --index-url https://download.pytorch.org/whl/cpu

RUN pip install --no-cache-dir -r requirements.txt

ENV HF_HOME=/app/huggingface

# Download the embedding model at build time rather than on first request, so
# the weights are baked into the image and the first query is not slowed by a
# download. This also means the running container needs no access to the
# Hugging Face hub.
RUN python -c "\
from langchain_huggingface import HuggingFaceEmbeddings; \
HuggingFaceEmbeddings( \
    model_name='HarishMaths/Hotel-Policy-Embedding', \
    model_kwargs={'device': 'cpu'}, \
    encode_kwargs={'normalize_embeddings': True} \
)"

# Force offline mode at runtime so it uses the cached model
ENV TRANSFORMERS_OFFLINE=1
ENV HF_HUB_OFFLINE=1

# Declare the port the API listens on. Gunicorn binds to 7860 below, and this
# is what tells Docker and the Codespaces port forwarder which port to surface.
EXPOSE 7860

# One worker, because each worker loads its own copy of the embedding model and
# the FAISS index into memory. The 120-second timeout allows for a slow model
# response without the worker being killed mid-request.
CMD ["gunicorn", "-w", "1", "--timeout", "120", "-b", "0.0.0.0:7860", "app:rag_api"]
