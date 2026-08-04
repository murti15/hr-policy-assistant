"""
RAG PIPELINE
============
Yahan LangChain se poora RAG (Retrieval-Augmented Generation) pipeline
setup hota hai:

  User Question --> Vector Store se relevant chunks Retrieve
                 --> Chunks + Question, Claude (Bedrock) ko bhejo
                 --> Claude accurate answer generate karta hai
"""

import os
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

VECTOR_DB_DIR = os.path.join(os.path.dirname(__file__), "..", "chroma_db")

# LLM_PROVIDER options: "bedrock" (production, AWS chahiye) | "groq" (free demo, no card)
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "groq")

# Custom prompt -- taaki Claude sirf company docs pe base ho kar jawab de,
# aur agar answer na mile to seedha bol de bajaye galat jawab banane ke.
PROMPT_TEMPLATE = """Tum ek helpful HR assistant ho. Neeche diye gaye HR
policy context ke aadhar par employee ke sawaal ka jawab do.

Agar context mein answer nahi mil raha, toh saaf bol do:
"Ye information mere paas available nahi hai, HR team se contact karein."

Context:
{context}

Question: {question}

Answer (clear aur concise):"""


def get_llm():
    """
    LLM_PROVIDER ke hisaab se model return karta hai:
      - "bedrock" -> AWS Bedrock ke through Claude (production, AWS account chahiye)
      - "groq"    -> Groq free API se Llama model (demo/CV ke liye, no card chahiye)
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
                "GROQ_API_KEY environment variable set nahi hai. "
                "https://console.groq.com se free API key lo (card nahi chahiye)."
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
        # Groq embeddings provide nahi karta, isliye free local HuggingFace
        # embeddings use karte hain (bilkul free, koi API key nahi chahiye)
        from langchain_community.embeddings import HuggingFaceEmbeddings
        return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


class RAGPipeline:
    """RAG pipeline ko app startup pe ek baar initialize karo, phir reuse karo."""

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
