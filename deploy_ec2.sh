#!/bin/bash
# ============================================================
# EC2 SETUP SCRIPT - HR Assistant ko free-tier EC2 pe deploy karo
# ============================================================
# Chalane ka tarika (SSH se connect hone ke baad):
#   chmod +x deploy_ec2.sh
#   ./deploy_ec2.sh
# ============================================================

set -e

echo "📦 System update aur Python install kar rahe hain..."
sudo yum update -y || sudo apt update -y   # Amazon Linux ya Ubuntu dono ke liye
sudo yum install -y python3.11 python3.11-pip git || sudo apt install -y python3.11 python3-pip git

echo "📁 Project clone/copy kar rahe hain..."
# Agar GitHub pe push kiya hai project, toh:
# git clone https://github.com/<your-username>/hr-assistant.git
# Warna: scp se manually upload karo apne local machine se:
#   scp -i your-key.pem -r hr-assistant/ ec2-user@<EC2-IP>:~/

cd hr-assistant

echo "🐍 Virtual environment bana kar dependencies install kar rahe hain..."
python3.11 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

echo "🔑 AWS credentials configure kar rahe hain..."
# Option A: aws configure (agar AWS CLI installed hai)
# Option B: IAM Role EC2 instance ko attach karo (RECOMMENDED, zyada secure)
#   -> EC2 Console > Instance > Actions > Security > Modify IAM Role
#   -> Ek role attach karo jisme "AmazonBedrockFullAccess" policy ho

export USE_BEDROCK=true
export AWS_REGION=us-east-1
export USE_SAGEMAKER_ENDPOINT=false   # demo ke liye local classifier hi kaafi hai

echo "📚 Documents ko vector DB mein ingest kar rahe hain..."
python scripts/ingest.py

echo "🤖 Query classifier train kar rahe hain..."
python scripts/train_classifier.py

echo "🚀 App ko background mein (systemd service) start kar rahe hain..."
sudo tee /etc/systemd/system/hr-assistant.service > /dev/null <<EOF
[Unit]
Description=HR Assistant FastAPI App
After=network.target

[Service]
User=$(whoami)
WorkingDirectory=$(pwd)
Environment="USE_BEDROCK=true"
Environment="AWS_REGION=us-east-1"
Environment="USE_SAGEMAKER_ENDPOINT=false"
ExecStart=$(pwd)/venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000
Restart=always

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable hr-assistant
sudo systemctl start hr-assistant

echo "✅ Done! App chal raha hai."
echo "🌐 Public URL: http://<EC2-Public-IP>:8000"
echo "📄 API Docs: http://<EC2-Public-IP>:8000/docs"
echo ""
echo "Status check karne ke liye: sudo systemctl status hr-assistant"
echo "Logs dekhne ke liye: sudo journalctl -u hr-assistant -f"
