"""
FASTAPI BACKEND
===============
Chalane ka tarika (local):
    uvicorn app.main:app --reload

Endpoints:
    POST /ask   -> HR policy se related sawaal poocho
    GET  /health -> health check
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from app.rag_pipeline import RAGPipeline
from app.sagemaker_router import QueryRouter

app = FastAPI(
    title="Smart HR Policy Assistant",
    description="RAG-based chatbot jo company HR policies ka answer deta hai (Bedrock + LangChain + SageMaker)",
    version="1.0.0",
)

# App startup pe RAG pipeline aur Query Router ek baar hi load hote hain (baar baar nahi)
rag_pipeline: RAGPipeline | None = None
query_router: QueryRouter | None = None


@app.on_event("startup")
def startup_event():
    global rag_pipeline, query_router

    try:
        rag_pipeline = RAGPipeline()
        print("✅ RAG pipeline loaded successfully")
    except Exception as e:
        # Agar LLM_PROVIDER galat/missing configure hai,
        # app phir bhi start hoga but /ask call fail hoga -- helpful error ke saath
        print(f"⚠️  RAG pipeline load nahi ho paya: {e}")
        rag_pipeline = None

    try:
        query_router = QueryRouter()
        print("✅ SageMaker query router loaded successfully")
    except Exception as e:
        print(f"⚠️  Query router load nahi ho paya: {e}")
        query_router = None


class Query(BaseModel):
    question: str


class Answer(BaseModel):
    answer: str
    sources: list[str]
    escalated: bool  # True agar query sensitive thi aur human HR ko route hui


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
        raise HTTPException(status_code=400, detail="Question khali nahi ho sakta")

    if rag_pipeline is None:
        raise HTTPException(
            status_code=503,
            detail="RAG pipeline ready nahi hai. AWS Bedrock credentials check karein "
                   "(GROQ_API_KEY set hai ya nahi check karein).",
        )

    # ---- STEP 1: SageMaker se classify karo -- normal ya sensitive? ----
    if query_router is not None:
        try:
            label = query_router.classify(query.question)
        except Exception as e:
            print(f"⚠️  Router error, default 'normal' treat kar rahe hain: {e}")
            label = "normal"

        if label == "sensitive":
            return Answer(
                answer=(
                    "Ye ek sensitive topic lagta hai. Bot is par direct answer nahi "
                    "de sakta -- aapki query HR team ko forward kar di gayi hai, "
                    "wo jaldi aapse contact karenge."
                ),
                sources=[],
                escalated=True,
            )

    # ---- STEP 2: Normal query -> RAG pipeline (Bedrock + Chroma) ----
    try:
        result = rag_pipeline.ask(query.question)
        return Answer(answer=result["answer"], sources=result["sources"], escalated=False)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")
