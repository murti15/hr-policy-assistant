"""
Query router that classifies an incoming HR question:
    "normal"    -> send it to the RAG pipeline for an answer
    "sensitive" -> skip the bot, escalate to a human HR rep

Supports two modes:
    USE_SAGEMAKER_ENDPOINT=false -> use a locally trained joblib model (testing)
    USE_SAGEMAKER_ENDPOINT=true  -> call a deployed AWS SageMaker Endpoint (production)
"""

import os
import json
import joblib

USE_SAGEMAKER_ENDPOINT = os.environ.get("USE_SAGEMAKER_ENDPOINT", "false").lower() == "true"
SAGEMAKER_ENDPOINT_NAME = os.environ.get("SAGEMAKER_ENDPOINT_NAME", "hr-query-classifier")
LOCAL_MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "model", "classifier.joblib")


class QueryRouter:
    def __init__(self):
        if USE_SAGEMAKER_ENDPOINT:
            import boto3
            self.runtime = boto3.client(
                "sagemaker-runtime",
                region_name=os.environ.get("AWS_REGION", "us-east-1"),
            )
        else:
            # For local testing -- model trained by scripts/train_classifier.py
            self.local_model = joblib.load(LOCAL_MODEL_PATH)

    def classify(self, question: str) -> str:
        """Returns 'normal' or 'sensitive'."""
        if USE_SAGEMAKER_ENDPOINT:
            return self._classify_via_sagemaker(question)
        else:
            return self.local_model.predict([question])[0]

    def _classify_via_sagemaker(self, question: str) -> str:
        """
        Production path: calls a live SageMaker Endpoint in real time.
        The endpoint is trained and deployed via scripts/train_classifier.py.
        """
        response = self.runtime.invoke_endpoint(
            EndpointName=SAGEMAKER_ENDPOINT_NAME,
            ContentType="application/json",
            Body=json.dumps({"text": question}),
        )
        result = json.loads(response["Body"].read().decode())
        return result["label"]  # "normal" or "sensitive"
