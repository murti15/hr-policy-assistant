---
title: HR Policy Assistant
emoji: 🤖
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# Smart HR Policy Assistant (Live Demo)

RAG-based HR chatbot — **FastAPI + LangChain + Groq (Llama 3.3) + Chroma Vector DB**

> Production version designed for **AWS Bedrock (Claude)** + **AWS SageMaker**
> (custom sensitive-query classifier) + **AWS CDK** for infrastructure —
> see the full repo for the AWS-native implementation. This demo uses free
> alternatives (Groq API, local classifier) so it can run without AWS billing.

## Try it out
- Swagger UI: `<this-space-url>/docs`
- Example question: "Maternity leave kitne din ki milti hai?"

## Tech Stack
FastAPI · LangChain · RAG · Groq (Llama 3.3 70B) · Chroma · scikit-learn ·
Docker · (AWS Bedrock/SageMaker/CDK — see `cdk/` folder for production design)
