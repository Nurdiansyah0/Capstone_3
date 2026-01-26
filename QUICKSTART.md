# 🚀 Quick Start Guide

## Prerequisites
- Python 3.10+
- `pip`
- `venv` (optional but recommended)

## Option 1: Using Makefile (Recommended)

1. **Install Dependencies**:
   ```bash
   make install
   ```
   *Note: If you run into permission issues or externally managed environment errors, use a virtual environment:*
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   make install
   ```

2. **Train MOdel**:
   Run the full training pipeline (data validation, preprocessing, training, evaluation):
   ```bash
   make train
   ```
   *Note: If using venv, ensure it is activated.*

3. **Run API**:
   Start the FastAPI server:
   ```bash
   make run-api
   ```
   The API will be available at http://localhost:8000.
   - Docs: http://localhost:8000/docs
   - Health: http://localhost:8000/health

4. **Testing & Quality Assurance**:
   ```bash
   make test
   make lint
   make format
   ```

## Option 2: Manual Commands

### 1. Setup Environment
```bash
python3 -m venv venv
source venv/bin/activate
pip install -e .
pip install -r requirements.txt
```

### 2. Train Model
```bash
python scripts/train_pipeline.py
```

### 3. Run API
```bash
python -m src.api.main
# OR
uvicorn src.api.main:app --reload
```

## Docker (Mockup)

```bash
docker-compose up --build
```

## What You'll See

### API (http://localhost:8000/docs)
- **POST /predict**: Get price prediction for a single car.
- **POST /predict/batch**: Get predictions for multiple cars.
- **GET /models**: List available models.

### Training Output
The `make train` command will show:
- Validated row counts (using Pandera)
- Feature engineering steps
- Model performance metrics (R2, MAE, RMSE)
- Location of the saved model artifact
