# Smart HR Policy Assistant

RAG-based chatbot: **FastAPI + LangChain + AWS Bedrock (Claude) + Chroma Vector DB**

Employees HR policy se related sawaal poochte hain, chatbot company ke actual
HR documents padh kar accurate answer deta hai (hallucination minimize karke).

## Architecture

```
User Question
    │
    ▼
FastAPI (/ask endpoint)
    │
    ▼
STEP 1: SageMaker Query Router (Classifier)
    │
    ├── "sensitive" (harassment/legal/mental health)
    │       → Bot answer NAHI dega, direct human HR ko escalate
    │
    └── "normal" (leave/WFH/reimbursement policy)
            │
            ▼
        STEP 2: LangChain RAG Pipeline
            │
            ├── 1. Question ka embedding banao (Bedrock Titan Embeddings)
            ├── 2. Chroma vector DB se top-3 relevant chunks retrieve karo
            ├── 3. Chunks + Question => Prompt banao
            └── 4. Claude (via Bedrock) => Final answer generate
            │
            ▼
        Answer + Source documents (JSON response)
```

**Do AI components, do alag kaam ke liye:**
| Component | Kaam | Kyun |
|---|---|---|
| **SageMaker** | Chhota custom classifier (normal vs sensitive) | Company-specific logic, Bedrock ka general model ye nahi karega jaisa chahiye |
| **Bedrock (Claude)** | Actual answer generate karna | General-purpose, high-quality language understanding |

## Folder Structure

```
hr-assistant/
├── app/
│   ├── main.py               # FastAPI app + endpoints + routing logic
│   ├── rag_pipeline.py       # LangChain RAG logic (Bedrock)
│   └── sagemaker_router.py   # Query classifier (SageMaker)
├── scripts/
│   ├── ingest.py             # Documents -> chunks -> embeddings -> vector DB
│   └── train_classifier.py   # Sensitive-query classifier training (SageMaker)
├── cdk/
│   ├── app.py                 # CDK app entry point
│   ├── hr_assistant_stack.py  # Infrastructure definition (ECS, ALB, IAM, etc.)
│   ├── cdk.json                # CDK config
│   └── requirements.txt
├── data/
│   └── hr_policy.txt         # Sample HR document
├── model/
│   └── classifier.joblib     # Trained classifier (local testing ke liye)
├── requirements.txt
├── Dockerfile
└── README.md
```

## Local Setup — Free Demo (Groq, bina AWS/card ke)

```bash
pip install -r requirements.txt

# Groq API key set karo (console.groq.com se free milegi)
export GROQ_API_KEY=your_key_here
export LLM_PROVIDER=groq

# 1. Documents ko vector DB mein ingest karo (local HuggingFace embeddings, free)
python scripts/ingest.py

# 2. Query classifier train karo (local, sklearn se)
python scripts/train_classifier.py

# 3. App run karo
uvicorn app.main:app --reload
```

Test karo:
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Maternity leave kitne din ki milti hai?"}'
```

## Production Setup (AWS Bedrock ke saath — jab AWS account ho)

### 1. AWS credentials configure karo
```bash
aws configure
# Ya environment variables set karo:
export AWS_ACCESS_KEY_ID=xxx
export AWS_SECRET_ACCESS_KEY=xxx
export AWS_REGION=us-east-1
```

### 2. AWS Console mein Bedrock model access enable karo
- AWS Console → Bedrock → Model Access → Claude aur Titan Embeddings enable karo

### 3. Environment variable set karke ingest + run karo
```bash
export LLM_PROVIDER=bedrock

python scripts/ingest.py          # Ab Bedrock Titan Embeddings use hongi
uvicorn app.main:app --reload     # Ab Claude (Bedrock) use hoga
```

## AWS pe Deploy Karna

### Option -1: Bina Card ke — Hugging Face Spaces + Groq (Recommended agar AWS card nahi hai)

AWS account card maangta hai. Agar card available nahi hai, ye combo bilkul
free hai (no card, koi bhi step pe) aur ek professional public URL deta hai
jo CV mein daal sakte ho.

**1. Groq se free API key lo (30 second ka kaam, no card)**
- [console.groq.com](https://console.groq.com) pe jaake Google/GitHub se sign up karo
- "API Keys" → "Create API Key" → key copy kar lo

**2. Hugging Face account banao (free, no card)**
- [huggingface.co/join](https://huggingface.co/join) pe sign up karo

**3. Naya Space banao**
- Profile → "New Space"
- SDK: **Docker** select karo
- Space public rakho

**4. Files upload karo**
- Poora project folder upload karo Space mein (web UI se drag-drop, ya `git push`)
- `Dockerfile.hf` ko `Dockerfile` naam se rename karo (Hugging Face `Dockerfile` naam expect karta hai)
- `README_HF.md` ko `README.md` naam se rename karo (root wale ko overwrite kar dega, HF ko yही chahiye)

**5. Secret set karo**
- Space → Settings → "Repository secrets" → naya secret add karo:
  - Name: `GROQ_API_KEY`
  - Value: (apni Groq key paste karo)

**6. Deploy apne aap ho jaayega**
- Kuch minutes mein build ho kar live ho jaayega
- URL milega: `https://huggingface.co/spaces/<your-username>/<space-name>`
- Test karo: `<url>/docs` pe Swagger UI khulega

**Ye poora setup 100% free hai, koi card kahin nahi lagega.**

### Option 0: Free-Tier EC2 + Real AWS Bedrock (agar aage chal ke card ban jaaye)

Sabse kam cost wala tarika ek live public URL pane ka (Load Balancer ke bina):

1. AWS free-tier account banao ([aws.amazon.com/free](https://aws.amazon.com/free))
2. Billing → Budgets mein **$5 alert** set karo (safety ke liye)
3. Bedrock Console mein **Claude 3 Haiku** model access request karo
4. EC2 mein `t2.micro`/`t3.micro` (free tier) instance launch karo, Security Group mein port `8000` khol do
5. IAM Role attach karo instance ko (`AmazonBedrockFullAccess` policy ke saath) — ye zyada secure hai `aws configure` se
6. SSH se connect ho kar chalao:
   ```bash
   chmod +x deploy_ec2.sh
   ./deploy_ec2.sh
   ```
7. **Elastic IP** allocate karo aur instance se associate karo (taaki IP hamesha same rahe, restart pe change na ho)
8. Public URL: `http://<your-elastic-ip>:8000` — yehi CV mein daalo, aur `/docs` pe Swagger UI bhi milega demo dikhane ke liye

**Estimated cost:** EC2 free tier (12 months free), Bedrock ~$1-2 total for demo-level usage (Claude Haiku bahut sasta hai)

### Option 1: AWS CDK — Production Setup (Note: has ongoing cost ~$16-20/month due to Load Balancer — use this only when you have real users, not for interview demo)

`cdk/` folder mein poora infrastructure code hai jo automatically banata hai:
- ECS Fargate Cluster + Service
- Application Load Balancer
- IAM Role (Bedrock + SageMaker permissions ke saath)
- Auto Scaling (CPU 70% pe naye containers)
- CloudWatch Logs

```bash
cd cdk
pip install -r requirements.txt

# AWS credentials configure hone chahiye (aws configure)
cdk bootstrap        # sirf pehli baar, per account/region
cdk deploy
```

Deploy hone ke baad terminal mein public API URL milega:
```
Outputs:
HrAssistantStack.ApiUrl = http://hr-assistant-alb-xxxxx.us-east-1.elb.amazonaws.com
```

Test karo:
```bash
curl -X POST http://<your-alb-url>/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Maternity leave kitne din ki milti hai?"}'
```

Resources delete karne ke liye (billing rokne ke liye):
```bash
cdk destroy
```

### Option 2: Manual Docker (ECS/App Runner)
```bash
docker build -t hr-assistant .
docker tag hr-assistant:latest <your-ecr-repo-uri>:latest
docker push <your-ecr-repo-uri>:latest
# Phir ECS/App Runner service create karo is image se
```

### Option 3: AWS Lambda (Serverless)
- `Mangum` library add karo (`pip install mangum`) FastAPI ko Lambda handler mein wrap karne ke liye
- API Gateway se expose karo
- Note: LangChain + Chroma jaisi heavy libraries ke saath Lambda package size limit issue de sakta hai — is project ke liye CDK/ECS approach zyada practical hai

**IAM Permissions chahiye honge:**
- `bedrock:InvokeModel`
- `bedrock:InvokeModelWithResponseStream`
- `sagemaker:InvokeEndpoint` (agar SageMaker endpoint use kar rahe ho)

## SageMaker Endpoint Deploy Karna (Production)

Local testing mein classifier `joblib` file se chalta hai. Production mein
ise ek live SageMaker Endpoint banao (scale aur reliability ke liye):

```python
import sagemaker
from sagemaker.sklearn.estimator import SKLearn

# Training job start karo (S3 pe data hona chahiye)
estimator = SKLearn(
    entry_point="scripts/train_classifier.py",
    role="<your-sagemaker-execution-role-arn>",
    instance_type="ml.m5.large",
    framework_version="1.2-1",
)
estimator.fit({"train": "s3://your-bucket/hr-training-data/"})

# Real-time endpoint deploy karo
predictor = estimator.deploy(
    initial_instance_count=1,
    instance_type="ml.t2.medium",
    endpoint_name="hr-query-classifier",
)
```

Phir app mein set karo:
```bash
export USE_SAGEMAKER_ENDPOINT=true
export SAGEMAKER_ENDPOINT_NAME=hr-query-classifier
```

## Real Documents Add Karna

`data/` folder mein apne actual HR PDFs/text files daalo (PDF ke liye
`PyPDFLoader` use karo `ingest.py` mein), phir `python scripts/ingest.py`
dubara chalao.

## Tech Stack Summary

| Component | Technology |
|---|---|
| Backend API | FastAPI |
| Orchestration | LangChain |
| LLM | Claude (via AWS Bedrock) |
| Embeddings | Titan Embeddings (via AWS Bedrock) |
| Vector Store | Chroma |
| Document Storage | Local `/data` (S3 mein bhi migrate kar sakte ho) |
| Deployment | Docker → AWS ECS/App Runner/Lambda |
