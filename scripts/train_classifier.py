"""
TRAINING SCRIPT (SageMaker ke liye)
=====================================
Ye script ek chhota text classifier train karta hai jo detect karta hai
ki employee ka sawaal "sensitive" hai (harassment, legal, mental health)
ya "normal" (leave, WFH, reimbursement policy).

SENSITIVE sawaalon ko bot answer NAHI karega -- seedha human HR ko
escalate hoga. Isse legal/ethical risk kam hota hai.

Ye script LOCALLY bhi chal sakti hai (testing ke liye) aur SageMaker
Training Job ke through bhi (production ke liye, bade dataset ke saath).

--------------------------------------------------------------------
SageMaker pe train karne ka tarika (production):
--------------------------------------------------------------------
    import sagemaker
    from sagemaker.sklearn.estimator import SKLearn

    sklearn_estimator = SKLearn(
        entry_point="train_classifier.py",
        role="<your-sagemaker-execution-role-arn>",
        instance_type="ml.m5.large",
        framework_version="1.2-1",
        py_version="py3",
    )

    sklearn_estimator.fit({"train": "s3://your-bucket/hr-training-data/"})

    # Training complete hone ke baad, model ko deploy karo:
    predictor = sklearn_estimator.deploy(
        initial_instance_count=1,
        instance_type="ml.t2.medium",
    )
    # Ye ek live SageMaker Endpoint create karega jise app se call karenge
--------------------------------------------------------------------
"""

import os
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# ---- Training Data (Demo ke liye chhota sample) ----
# Real project mein: sainkdo/hazaaron purane HR queries chahiye honge,
# HR team se label karwa ke (sensitive=1, normal=0)
TRAINING_DATA = [
    ("Maternity leave kitne din ki milti hai?", "normal"),
    ("WFH policy kya hai?", "normal"),
    ("Travel reimbursement kaise claim karu?", "normal"),
    ("Probation period kitna hota hai?", "normal"),
    ("Notice period kitne din ka hai?", "normal"),
    ("Sick leave ke liye kya document chahiye?", "normal"),
    ("Mera manager mujhe harass kar raha hai", "sensitive"),
    ("Mujhe workplace mein discrimination face ho raha hai", "sensitive"),
    ("Main mानसिक stress se guzar raha hoon, kaam nahi ho pa raha", "sensitive"),
    ("Kisi colleague ne mujhe inappropriate comment kiya", "sensitive"),
    ("Mujhe legal action lena hai company ke against", "sensitive"),
    ("Salary mein galat deduction hua hai, ye fraud lagta hai", "sensitive"),
]


def train():
    texts = [t for t, _ in TRAINING_DATA]
    labels = [l for _, l in TRAINING_DATA]

    # Simple pipeline: TF-IDF (text -> numbers) + Logistic Regression (classify)
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", LogisticRegression()),
    ])

    pipeline.fit(texts, labels)

    # SageMaker convention: trained model /opt/ml/model/ mein save hota hai
    model_dir = os.environ.get("SM_MODEL_DIR", "./model")
    os.makedirs(model_dir, exist_ok=True)
    joblib.dump(pipeline, os.path.join(model_dir, "classifier.joblib"))
    print(f"✅ Model trained aur save hua: {model_dir}/classifier.joblib")


# SageMaker inference ke liye required function (jab endpoint deploy ho)
def model_fn(model_dir):
    return joblib.load(os.path.join(model_dir, "classifier.joblib"))


if __name__ == "__main__":
    train()
