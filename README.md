# 🤖 HR Policy Assistant

> An AI-powered HR chatbot that answers company policy questions using
> Retrieval-Augmented Generation (RAG) — grounded in real HR documents,
> not hallucinated.

**[🔗 Live Demo](https://hr-policy-assistant-2bc9.onrender.com/docs)** &nbsp;•&nbsp;
**[📂 GitHub](https://github.com/YOUR-USERNAME/hr-policy-assistant)**

> ⚠️ Hosted on a free tier — the first request after idle time may take
> 30-60 seconds to wake up.

---

## What It Does

Employees ask HR policy questions in plain English and get accurate
answers grounded in the company's actual HR documents — instead of a
generic or hallucinated response. Sensitive queries (harassment, legal,
mental health) are automatically detected and routed to a human HR rep
instead of being answered by the bot.

```
"What is the maternity leave policy?"
        │
        ▼
   ┌─────────────┐
   │  Classifier  │──── sensitive? ──▶ Escalate to human HR
   └──────┬──────┘
          │ normal
          ▼
   ┌─────────────┐      ┌──────────────┐      ┌─────────┐
   │  Retrieve    │─────▶│  LLM (RAG)   │─────▶│  Answer  │
   │ (vector DB)  │      │              │      │          │
   └─────────────┘      └──────────────┘      └─────────┘
```

## Tech Stack

| Layer | Technology |
|---|---|
| API | FastAPI |
| Orchestration | LangChain |
| Vector Store | ChromaDB |
| Embeddings | FastEmbed (ONNX, lightweight) |
| LLM (demo) | Groq — Llama 3.3 70B |
| LLM (production design) | AWS Bedrock — Claude |
| Query classifier | scikit-learn (local) / AWS SageMaker Endpoint (production design) |
| Infrastructure-as-Code | AWS CDK (ECS Fargate, ALB, IAM, Auto Scaling) |
| Containerization | Docker |
| Hosting (demo) | Render |

## Key Features

- **RAG pipeline** — retrieves relevant policy chunks before generating an answer, reducing hallucination
- **Sensitive-query routing** — a lightweight classifier detects harassment/legal/mental-health topics and escalates to a human instead of letting the bot respond
- **Provider-agnostic LLM layer** — a single environment variable (`LLM_PROVIDER`) switches between Groq (free demo) and AWS Bedrock (production), with no code changes
- **Production-ready AWS design** — full infrastructure defined as code in `cdk/`, ready to deploy to ECS Fargate with a single `cdk deploy`

## Architecture Decisions

- **Why RAG instead of a raw LLM call?** An LLM's knowledge is frozen at training time. RAG retrieves current, company-specific documents at query time, which keeps answers accurate as policy changes and reduces hallucination.
- **Why a separate classifier for sensitive queries?** A general-purpose LLM isn't a reliable filter for compliance-sensitive routing. A small, dedicated classifier gives predictable, auditable behavior for this specific decision.
- **Why Groq for the live demo instead of Bedrock?** The production architecture is fully designed for AWS Bedrock and SageMaker (see `cdk/`), but the live demo runs on Groq's free API since it doesn't require a billing account — a deliberate cost-conscious choice. Switching to Bedrock in production is a one-line config change.
- **Why FastEmbed instead of sentence-transformers?** sentence-transformers pulls in `torch`, which caused out-of-memory failures on free-tier hosting (512MB RAM). FastEmbed uses ONNX Runtime instead — same embedding quality, a fraction of the memory footprint.

## Project Structure

```
hr-assistant/
├── app/
│   ├── main.py               # FastAPI app, endpoints, routing logic
│   ├── rag_pipeline.py       # LangChain RAG pipeline (Groq / Bedrock)
│   └── sagemaker_router.py   # Sensitive-query classifier (local / SageMaker)
├── scripts/
│   ├── ingest.py             # Document ingestion → chunking → embeddings → vector DB
│   └── train_classifier.py   # Trains the sensitive-query classifier
├── cdk/                       # AWS infrastructure as code (ECS, ALB, IAM, Auto Scaling)
├── data/                      # Sample HR policy documents
├── Dockerfile                 # Container definition (Render/production)
└── requirements.txt
```

## Running Locally

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

pip install -r requirements.txt

# Free API key from https://console.groq.com (no card required)
export GROQ_API_KEY=your_key_here
export LLM_PROVIDER=groq

python scripts/ingest.py
python scripts/train_classifier.py
uvicorn app.main:app --reload
```

Visit `http://localhost:8000/docs` for the interactive API.

## Production Deployment (AWS)

The full production path uses AWS Bedrock, SageMaker, and CDK:

```bash
export LLM_PROVIDER=bedrock
export USE_SAGEMAKER_ENDPOINT=true
export AWS_REGION=us-east-1

cd cdk
pip install -r requirements.txt
cdk deploy
```

See [`cdk/hr_assistant_stack.py`](./cdk/hr_assistant_stack.py) for the full
infrastructure definition (ECS Fargate, Application Load Balancer, IAM
roles, auto-scaling).

## What I'd Improve With More Time

- Add conversation memory for multi-turn follow-up questions
- Move from a keyword-based sensitive-query classifier to a fine-tuned model with a larger labeled dataset
- Add automated evaluation for RAG answer quality (e.g. RAGAS)
- Set up CI/CD (GitHub Actions) for automatic deployment on merge to `main`