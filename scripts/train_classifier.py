"""
Training script for the sensitive-query classifier.

This trains a lightweight text classifier that flags whether an incoming
HR query is "sensitive" (harassment, legal, mental health) or "normal"
(leave, WFH, reimbursement policy). Sensitive queries are routed to a
human HR rep instead of being answered by the bot.

Run locally:
    python scripts/train_classifier.py

For production, this can also run as a SageMaker Training Job:

    from sagemaker.sklearn.estimator import SKLearn

    estimator = SKLearn(
        entry_point="train_classifier.py",
        role="<sagemaker-execution-role-arn>",
        instance_type="ml.m5.large",
        framework_version="1.2-1",
        py_version="py3",
    )
    estimator.fit({"train": "s3://your-bucket/hr-training-data/"})

    predictor = estimator.deploy(
        initial_instance_count=1,
        instance_type="ml.t2.medium",
    )
"""

import os
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# Small labeled sample for demo purposes. In production this would be
# built from historical HR tickets, labeled by the HR team.
TRAINING_DATA = [
    ("What is the maternity leave policy?", "normal"),
    ("What is the WFH policy?", "normal"),
    ("How do I claim travel reimbursement?", "normal"),
    ("What is the probation period?", "normal"),
    ("How many days is the notice period?", "normal"),
    ("What documents are needed for sick leave?", "normal"),
    ("My manager is harassing me at work", "sensitive"),
    ("I'm facing discrimination in the workplace", "sensitive"),
    ("I'm going through severe stress and can't perform", "sensitive"),
    ("A colleague made an inappropriate comment to me", "sensitive"),
    ("I want to take legal action against the company", "sensitive"),
    ("There's a fraudulent deduction in my salary", "sensitive"),
]


def train():
    texts = [t for t, _ in TRAINING_DATA]
    labels = [l for _, l in TRAINING_DATA]

    # TF-IDF converts text to numeric features; Logistic Regression
    # classifies based on those features. Simple, fast, and interpretable
    # -- good enough for a binary routing decision like this.
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", LogisticRegression()),
    ])

    pipeline.fit(texts, labels)

    # SageMaker convention: trained model is saved to /opt/ml/model/
    model_dir = os.environ.get("SM_MODEL_DIR", "./model")
    os.makedirs(model_dir, exist_ok=True)
    joblib.dump(pipeline, os.path.join(model_dir, "classifier.joblib"))
    print(f"Model trained and saved to: {model_dir}/classifier.joblib")


# Required by SageMaker when this model is deployed to an endpoint
def model_fn(model_dir):
    return joblib.load(os.path.join(model_dir, "classifier.joblib"))


if __name__ == "__main__":
    train()
