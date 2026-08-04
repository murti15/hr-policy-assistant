"""
INGESTION SCRIPT
=================
Ye script HR documents ko:
1. Load karta hai (data/ folder se)
2. Chunks mein todta hai (LangChain text splitter)
3. Embeddings banata hai (Bedrock Titan Embeddings)
4. Chroma vector database mein store karta hai

Chalane ka tarika:
    python scripts/ingest.py

NOTE: Real AWS Bedrock use karne ke liye AWS credentials configure hone chahiye
(aws configure ya environment variables se). Agar Bedrock access nahi hai,
neeche FAKE_EMBEDDINGS=True set karo local testing ke liye.
"""

import os
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma

# ---- CONFIG ----
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
VECTOR_DB_DIR = os.path.join(os.path.dirname(__file__), "..", "chroma_db")
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "groq")


def get_embeddings():
    """
    LLM_PROVIDER="bedrock" -> AWS Bedrock Titan Embeddings (production)
    LLM_PROVIDER="groq"    -> Local free HuggingFace embeddings (demo, no card)
    """
    if LLM_PROVIDER == "bedrock":
        from langchain_aws import BedrockEmbeddings
        return BedrockEmbeddings(
            model_id="amazon.titan-embed-text-v2:0",
            region_name=os.environ.get("AWS_REGION", "us-east-1"),
        )
    else:
        from langchain_community.embeddings import HuggingFaceEmbeddings
        return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


def ingest():
    print(f"📂 Loading documents from {DATA_DIR} ...")
    loader = DirectoryLoader(DATA_DIR, glob="**/*.txt", loader_cls=TextLoader)
    documents = loader.load()
    print(f"✅ Loaded {len(documents)} document(s)")

    # Documents ko chunks mein todo -- taaki retrieval accurate rahe
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
    )
    chunks = splitter.split_documents(documents)
    print(f"✂️  Split into {len(chunks)} chunks")

    embeddings = get_embeddings()

    print("🔢 Generating embeddings and storing in Chroma vector DB ...")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=VECTOR_DB_DIR,
    )
    vectorstore.persist()
    print(f"✅ Vector store ready at: {VECTOR_DB_DIR}")


if __name__ == "__main__":
    ingest()
