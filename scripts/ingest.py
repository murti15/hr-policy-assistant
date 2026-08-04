"""
Document ingestion script.

This script:
1. Loads HR documents from the data/ folder
2. Splits them into chunks (LangChain text splitter)
3. Generates embeddings for each chunk
4. Stores them in a Chroma vector database

Run:
    python scripts/ingest.py

NOTE: For production with AWS Bedrock, AWS credentials must be configured
(via `aws configure` or environment variables) and LLM_PROVIDER=bedrock set.
"""

import os
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma

# ---- Config ----
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
VECTOR_DB_DIR = os.path.join(os.path.dirname(__file__), "..", "chroma_db")
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "groq")


def get_embeddings():
    """
    LLM_PROVIDER="bedrock" -> AWS Bedrock Titan Embeddings (production)
    LLM_PROVIDER="groq"    -> local HuggingFace embeddings (demo, no AWS account needed)
    """
    if LLM_PROVIDER == "bedrock":
        from langchain_aws import BedrockEmbeddings
        return BedrockEmbeddings(
            model_id="amazon.titan-embed-text-v2:0",
            region_name=os.environ.get("AWS_REGION", "us-east-1"),
        )
    else:
        from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
        return FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")


def ingest():
    print(f"Loading documents from {DATA_DIR} ...")
    loader = DirectoryLoader(DATA_DIR, glob="**/*.txt", loader_cls=TextLoader)
    documents = loader.load()
    print(f"Loaded {len(documents)} document(s)")

    # Split into chunks so retrieval returns focused, relevant context
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
    )
    chunks = splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks")

    embeddings = get_embeddings()

    print("Generating embeddings and storing in Chroma vector DB ...")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=VECTOR_DB_DIR,
    )
    vectorstore.persist()
    print(f"Vector store ready at: {VECTOR_DB_DIR}")


if __name__ == "__main__":
    ingest()
