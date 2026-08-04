"""
RAG (Retrieval-Augmented Generation) pipeline built with LangChain.

Flow:
  User question --> retrieve relevant chunks from the vector store
                 --> pass chunks + question to the LLM
                 --> LLM generates a grounded answer
"""

import os
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

VECTOR_DB_DIR = os.path.join(os.path.dirname(__file__), "..", "chroma_db")

# LLM_PROVIDER options: "bedrock" (production, requires AWS) | "groq" (free demo, no card)
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "groq")

# Custom prompt so the model only answers from the provided context,
# and says it doesn't know rather than making something up.
PROMPT_TEMPLATE = """You are a helpful HR assistant. Answer the employee's
question using only the HR policy context provided below.

If the answer isn't in the context, say clearly:
"I don't have that information available -- please contact the HR team."

Context:
{context}

Question: {question}

Answer (clear and concise):"""


def get_llm():
    """
    Returns the LLM based on LLM_PROVIDER:
      - "bedrock" -> Claude via AWS Bedrock (production, requires an AWS account)
      - "groq"    -> Llama via the free Groq API (demo/portfolio use, no card required)
    """
    if LLM_PROVIDER == "bedrock":
        from langchain_aws import ChatBedrock
        return ChatBedrock(
            model_id="anthropic.claude-3-5-sonnet-20241022-v2:0",
            region_name=os.environ.get("AWS_REGION", "us-east-1"),
            model_kwargs={"temperature": 0.2, "max_tokens": 500},
        )
    elif LLM_PROVIDER == "groq":
        from langchain_groq import ChatGroq
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GROQ_API_KEY is not set. Get a free API key from "
                "https://console.groq.com (no card required)."
            )
        return ChatGroq(
            model="llama-3.3-70b-versatile",
            temperature=0.2,
            max_tokens=500,
            api_key=api_key,
        )
    else:
        raise RuntimeError(f"Unknown LLM_PROVIDER: {LLM_PROVIDER}")


def get_embeddings():
    if LLM_PROVIDER == "bedrock":
        from langchain_aws import BedrockEmbeddings
        return BedrockEmbeddings(
            model_id="amazon.titan-embed-text-v2:0",
            region_name=os.environ.get("AWS_REGION", "us-east-1"),
        )
    else:
        # Groq doesn't offer an embeddings API, so we use a free local
        # HuggingFace model instead -- no API key required.
        from langchain_community.embeddings import HuggingFaceEmbeddings
        return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


class RAGPipeline:
    """Initialized once at app startup and reused across requests."""

    def __init__(self):
        embeddings = get_embeddings()
        self.vectorstore = Chroma(
            persist_directory=VECTOR_DB_DIR,
            embedding_function=embeddings,
        )
        self.retriever = self.vectorstore.as_retriever(search_kwargs={"k": 3})

        prompt = PromptTemplate(
            template=PROMPT_TEMPLATE,
            input_variables=["context", "question"],
        )

        self.qa_chain = RetrievalQA.from_chain_type(
            llm=get_llm(),
            retriever=self.retriever,
            chain_type_kwargs={"prompt": prompt},
            return_source_documents=True,
        )

    def ask(self, question: str) -> dict:
        result = self.qa_chain.invoke({"query": question})
        sources = [
            doc.metadata.get("source", "unknown")
            for doc in result.get("source_documents", [])
        ]
        return {
            "answer": result["result"],
            "sources": list(set(sources)),
        }
