#!/bin/bash
# Start Semantic Engine API with GitHub App credentials

export GITHUB_APP_ID="2759143"
export GITHUB_WEBHOOK_SECRET="my_webhook_secret_2026_xyz444"
export GITHUB_APP_PRIVATE_KEY_PATH="/home/ubuntu/repos/semantic-engine/github-app-private-key.pem"
export GREPTILE_DATA_DIR="/home/ubuntu/repos/semantic-engine/chroma_data"

cd /home/ubuntu/repos/semantic-engine

# Use virtual environment
source .venv/bin/activate

echo "🚀 Starting Semantic Engine API..."
echo "   GitHub App ID: $GITHUB_APP_ID"
echo "   Webhook: http://0.0.0.0:8000/webhook"
echo ""

# Start server
.venv/bin/uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
