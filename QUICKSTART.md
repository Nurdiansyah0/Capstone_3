# 🚀 Quick Start Guide

## Option 1: Automated Setup (Recommended)

Run the automated setup script:

```bash
cd /home/nurdiansyah/Data_Science/Capstone_3
./run.sh
```

This will:
1. Create virtual environment
2. Install all dependencies
3. Train the model
4. Start the API server
5. Launch the Streamlit dashboard

---

## Option 2: Manual Step-by-Step

### Step 1: Create Virtual Environment

```bash
cd /home/nurdiansyah/Data_Science/Capstone_3
python3 -m venv venv
source venv/bin/activate
```

### Step 2: Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

This will install:
- pandas, numpy, scipy (data processing)
- scikit-learn, xgboost, lightgbm, catboost (ML models)
- fastapi, uvicorn (API)
- streamlit (web app)
- optuna (hyperparameter tuning)
- And more...

**Estimated time**: 2-3 minutes

### Step 3: Train the Model

```bash
python scripts/train_pipeline.py
```

This will:
- Load and validate data (5,624 rows)
- Preprocess and clean data
- Engineer features
- Train 4 models: Random Forest, XGBoost, LightGBM, CatBoost
- Create ensemble model
- Save best model to `models/best_model.pkl`

**Estimated time**: 5-10 minutes (depending on hardware)

**Expected output**:
```
================================================================================
SAUDI USED CARS PRICE PREDICTION - TRAINING PIPELINE
================================================================================

[1/7] Loading data...
Loaded 5624 rows

[2/7] Validating data...
...

[7/7] Evaluating models...
Model Comparison:
                     MAE          RMSE        R²
lightgbm      17500.23  23800.45  0.462
catboost      17650.89  23950.12  0.458
xgboost       17800.34  24100.78  0.455
...

================================================================================
TRAINING COMPLETE!
================================================================================
Best Model: lightgbm
R² Score: 0.4620
MAE: 17,500.23 SAR
RMSE: 23,800.45 SAR
================================================================================
```

### Step 4: Run the API Server

Open a **new terminal** and run:

```bash
cd /home/nurdiansyah/Data_Science/Capstone_3
source venv/bin/activate
uvicorn src.api.main:app --reload
```

**API will be available at**:
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc
- Health check: http://localhost:8000/health

**Test the API**:
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "Type": "Corolla",
    "Region": "Riyadh",
    "Make": "Toyota",
    "Gear_Type": "Automatic",
    "Origin": "Saudi",
    "Options": "Full",
    "Year": 2018,
    "Engine_Size": 1.8,
    "Mileage": 50000,
    "Negotiable": false
  }'
```

### Step 5: Run the Streamlit Dashboard

Open **another new terminal** and run:

```bash
cd /home/nurdiansyah/Data_Science/Capstone_3
source venv/bin/activate
streamlit run app/streamlit_app.py
```

**Dashboard will open automatically at**: http://localhost:8501

---

## Option 3: Docker Deployment

If you have Docker installed:

```bash
cd /home/nurdiansyah/Data_Science/Capstone_3

# Build images
docker-compose build

# Start services
docker-compose up -d

# Check status
docker-compose ps

# View logs
docker-compose logs -f
```

**Services will be available at**:
- API: http://localhost:8000
- Dashboard: http://localhost:8501

**Stop services**:
```bash
docker-compose down
```

---

## Troubleshooting

### Issue: "ModuleNotFoundError"
**Solution**: Make sure virtual environment is activated
```bash
source venv/bin/activate
pip install -r requirements.txt
```

### Issue: "Model not found"
**Solution**: Train the model first
```bash
python scripts/train_pipeline.py
```

### Issue: "Port already in use"
**Solution**: Change port or kill existing process
```bash
# For API (port 8000)
lsof -ti:8000 | xargs kill -9

# For Streamlit (port 8501)
lsof -ti:8501 | xargs kill -9
```

### Issue: "Permission denied: ./run.sh"
**Solution**: Make script executable
```bash
chmod +x run.sh
```

---

## What You'll See

### 1. API (http://localhost:8000/docs)
- Interactive Swagger documentation
- Try out prediction endpoints
- See request/response schemas

### 2. Streamlit Dashboard (http://localhost:8501)
- **Home Page**: Project overview
- **Price Prediction**: Interactive form to predict car prices
- **About**: Technical details and model information

---

## Next Steps After Running

1. **Try predictions** in the Streamlit dashboard
2. **Explore the API** at http://localhost:8000/docs
3. **Check model performance** in `models/reports/`
4. **View training logs** in `logs/app.log`
5. **Customize configuration** in `configs/config.yaml`

---

## Quick Commands Reference

```bash
# Activate environment
source venv/bin/activate

# Train model
python scripts/train_pipeline.py

# Start API
uvicorn src.api.main:app --reload

# Start dashboard
streamlit run app/streamlit_app.py

# Run tests (when implemented)
pytest tests/ -v

# Format code
black src/ app/ scripts/

# Docker
docker-compose up -d
docker-compose down
```

---

**Need help?** Check the main [README.md](README.md) for more details!
