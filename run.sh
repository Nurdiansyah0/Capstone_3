#!/bin/bash
# Quick Setup and Run Script for Saudi Used Cars Price Prediction

set -e  # Exit on error

echo "=========================================="
echo "Saudi Used Cars - Quick Setup & Run"
echo "=========================================="

# Step 1: Create virtual environment
echo ""
echo "[1/5] Creating virtual environment..."
if [ ! -d "venv" ]; then
    python3 -m venv venv
    echo "✓ Virtual environment created"
else
    echo "✓ Virtual environment already exists"
fi

# Step 2: Activate and install dependencies
echo ""
echo "[2/5] Installing dependencies..."
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
echo "✓ Dependencies installed"

# Step 3: Train the model
echo ""
echo "[3/5] Training the model..."
echo "This may take 5-10 minutes depending on your hardware..."
python scripts/train_pipeline.py
echo "✓ Model trained and saved"

# Step 4: Start API in background
echo ""
echo "[4/5] Starting FastAPI server..."
nohup uvicorn src.api.main:app --host 0.0.0.0 --port 8000 > logs/api.log 2>&1 &
API_PID=$!
echo "✓ API started (PID: $API_PID)"
echo "  API URL: http://localhost:8000"
echo "  API Docs: http://localhost:8000/docs"

# Wait for API to start
sleep 3

# Step 5: Start Streamlit
echo ""
echo "[5/5] Starting Streamlit dashboard..."
echo "✓ Streamlit will open in your browser"
echo "  Dashboard URL: http://localhost:8501"
echo ""
echo "=========================================="
echo "Setup Complete!"
echo "=========================================="
echo ""
echo "Services running:"
echo "  - API: http://localhost:8000/docs"
echo "  - Dashboard: http://localhost:8501"
echo ""
echo "To stop services:"
echo "  kill $API_PID  # Stop API"
echo "  Ctrl+C         # Stop Streamlit"
echo ""

streamlit run app/streamlit_app.py
