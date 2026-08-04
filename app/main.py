"""
FastAPI backend for the HR Policy Assistant.

Run locally:
    uvicorn app.main:app --reload

Endpoints:
    POST /ask     -> Ask a question about HR policy
    GET  /health  -> Health check
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from app.rag_pipeline import RAGPipeline
from app.sagemaker_router import QueryRouter

app = FastAPI(
    title="Smart HR Policy Assistant",
    description="RAG-based chatbot that answers company HR policy questions (Bedrock + LangChain + SageMaker)",
    version="1.0.0",
)

# Loaded once at startup and reused across requests
rag_pipeline: RAGPipeline | None = None
query_router: QueryRouter | None = None


@app.on_event("startup")
def startup_event():
    global rag_pipeline, query_router

    try:
        rag_pipeline = RAGPipeline()
        print("RAG pipeline loaded successfully")
    except Exception as e:
        # If the LLM provider isn't configured correctly, the app still
        # starts but /ask will return a clear error instead of crashing.
        print(f"Failed to load RAG pipeline: {e}")
        rag_pipeline = None

    try:
        query_router = QueryRouter()
        print("Query router loaded successfully")
    except Exception as e:
        print(f"Failed to load query router: {e}")
        query_router = None


class Query(BaseModel):
    question: str


class Answer(BaseModel):
    answer: str
    sources: list[str]
    escalated: bool  # True if the query was flagged sensitive and routed to a human


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "rag_ready": rag_pipeline is not None,
        "router_ready": query_router is not None,
    }


@app.post("/ask", response_model=Answer)
async def ask_question(query: Query):
    if not query.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    if rag_pipeline is None:
        raise HTTPException(
            status_code=503,
            detail="RAG pipeline is not ready. Check that GROQ_API_KEY (or AWS Bedrock "
                   "credentials) is configured correctly.",
        )

    # Step 1: classify the query -- normal or sensitive?
    if query_router is not None:
        try:
            label = query_router.classify(query.question)
        except Exception as e:
            print(f"Router error, defaulting to 'normal': {e}")
            label = "normal"

        if label == "sensitive":
            return Answer(
                answer=(
                    "This looks like a sensitive topic. The bot can't answer this "
                    "directly -- your query has been forwarded to the HR team, "
                    "and they will get in touch with you shortly."
                ),
                sources=[],
                escalated=True,
            )

    # Step 2: normal query -> RAG pipeline (LLM + vector store)
    try:
        result = rag_pipeline.ask(query.question)
        return Answer(answer=result["answer"], sources=result["sources"], escalated=False)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")
