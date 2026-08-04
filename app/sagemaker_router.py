"""
SAGEMAKER QUERY ROUTER
========================
Ye module employee ke sawaal ko classify karta hai:
    "normal"    -> RAG pipeline se answer do (Bedrock + Chroma)
    "sensitive" -> Bot answer nahi dega, human HR ko escalate karo

Do modes support karta hai:
    LOCAL_MODEL=true   -> locally trained joblib model use karo (testing)
    LOCAL_MODEL=false  -> AWS SageMaker Endpoint call karo (production)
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
            # Local testing ke liye -- scripts/train_classifier.py se train kiya hua model
            self.local_model = joblib.load(LOCAL_MODEL_PATH)

    def classify(self, question: str) -> str:
        """Return karta hai: 'normal' ya 'sensitive'"""
        if USE_SAGEMAKER_ENDPOINT:
            return self._classify_via_sagemaker(question)
        else:
            return self.local_model.predict([question])[0]

    def _classify_via_sagemaker(self, question: str) -> str:
        """
        Production mein: deployed SageMaker Endpoint ko real-time call karta hai.
        Endpoint scripts/train_classifier.py se train + deploy hota hai.
        """
        response = self.runtime.invoke_endpoint(
            EndpointName=SAGEMAKER_ENDPOINT_NAME,
            ContentType="application/json",
            Body=json.dumps({"text": question}),
        )
        result = json.loads(response["Body"].read().decode())
        return result["label"]  # "normal" ya "sensitive"
