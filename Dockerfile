FROM python:3.11-slim

WORKDIR /code

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Demo config: free Groq LLM, no AWS account needed
ENV LLM_PROVIDER=groq
ENV USE_SAGEMAKER_ENDPOINT=false

# Render injects a PORT environment variable at runtime -- the app must
# bind to it. Defaults to 8000 for local/other platforms.
EXPOSE 8000

CMD python scripts/ingest.py && \
    python scripts/train_classifier.py && \
    uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}
