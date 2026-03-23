#!/bin/bash
# ────────────────────────────────────────────────────────────────
#  Student Dropout Prediction System — Setup & Run Script
#  Run this script once. It installs dependencies, trains models,
#  and starts the Flask server.
# ────────────────────────────────────────────────────────────────

set -e

echo ""
echo "╔══════════════════════════════════════════════════════╗"
echo "║   Student Dropout Prediction System — VIT ML         ║"
echo "╚══════════════════════════════════════════════════════╝"
echo ""

# 1. Install dependencies
echo "📦 Installing Python dependencies..."
pip install -r requirements.txt --quiet

# 2. Generate dataset + train models (if not already done)
if [ ! -f "models/logistic_regression.pkl" ]; then
  echo ""
  echo "🔄 Generating dataset & training models (this takes ~30 seconds)..."
  python train_models.py
else
  echo "✅ Models already trained — skipping."
fi

# 3. Start Flask server
echo ""
echo "🚀 Starting Flask server at http://127.0.0.1:5000"
echo "   Press Ctrl+C to stop."
echo ""
python backend/app.py
