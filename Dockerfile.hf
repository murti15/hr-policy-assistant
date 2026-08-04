FROM python:3.11-slim

WORKDIR /code

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# ---- Demo config: free Groq LLM, no AWS card zaroori nahi ----
ENV LLM_PROVIDER=groq
ENV USE_SAGEMAKER_ENDPOINT=false

# Hugging Face Spaces port 7860 expect karta hai
EXPOSE 7860

# Container start hote hi: documents ingest karo, classifier train karo, phir app run karo
CMD python scripts/ingest.py && \
    python scripts/train_classifier.py && \
    uvicorn app.main:app --host 0.0.0.0 --port 7860
