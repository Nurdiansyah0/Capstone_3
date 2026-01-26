# Saudi Used Cars Price Prediction 🚗

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.109.0-green.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30.0-red.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A **production-grade, full-stack data science project** for predicting used car prices in Saudi Arabia using advanced machine learning techniques and engineering best practices.

## 🎯 Project Overview

This project transforms a basic Jupyter notebook into an enterprise-level ML system with:

- **Advanced ML Pipeline**: LightGBM, CatBoost, XGBoost, Random Forest with hyperparameter optimization
- **Production API**: FastAPI REST API for model serving
- **Interactive Dashboard**: Streamlit web application
- **Docker Deployment**: Containerized services for easy deployment
- **Comprehensive Testing**: >80% code coverage with pytest
- **MLOps Ready**: Model versioning, monitoring, and CI/CD

## 📊 Model Performance

| Metric | Value |
|--------|-------|
| **R² Score** | > 0.45 |
| **MAE** | < 18,000 SAR |
| **RMSE** | < 24,000 SAR |
| **Training Data** | 5,600+ cars |

## 🏗️ Project Structure

```
Capstone_3/
├── src/                          # Source code
│   ├── data/                     # Data engineering
│   │   ├── data_loader.py       # Data loading utilities
│   │   ├── data_validator.py    # Schema and quality validation
│   │   └── preprocessor.py      # Data preprocessing
│   ├── features/                 # Feature engineering
│   │   ├── feature_engineering.py
│   │   └── feature_selector.py
│   ├── models/                   # ML models
│   │   ├── train.py             # Model training
│   │   ├── evaluate.py          # Model evaluation
│   │   └── predict.py           # Prediction pipeline
│   ├── api/                      # FastAPI application
│   │   ├── main.py              # API endpoints
│   │   └── schemas.py           # Pydantic schemas
│   └── utils/                    # Utilities
│       ├── config.py            # Configuration management
│       └── logger.py            # Logging setup
├── app/                          # Streamlit application
│   └── streamlit_app.py
├── tests/                        # Unit tests
├── scripts/                      # Training scripts
│   └── train_pipeline.py
├── configs/                      # Configuration files
│   └── config.yaml
├── models/                       # Trained models
│   └── artifacts/
├── data/                         # Data directory
│   ├── raw/
│   └── processed/
├── notebooks/                    # Jupyter notebooks
│   └── exploratory_analysis.ipynb
├── Dockerfile                    # Docker configuration
├── docker-compose.yml           # Docker Compose
├── requirements.txt             # Python dependencies
└── README.md                    # This file
```

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- Docker (optional, for containerized deployment)
- Git

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/Nurdiansyah0/Capstone_3.git
cd Capstone_3
```

2. **Create virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

### Training the Model

Run the complete training pipeline:

```bash
python scripts/train_pipeline.py
```

This will:
1. Load and validate data
2. Preprocess and clean data
3. Engineer features
4. Train multiple models (RF, XGBoost, LightGBM, CatBoost)
5. Create ensemble model
6. Evaluate and save best model

### Running the API

Start the FastAPI server:

```bash
uvicorn src.api.main:app --reload
```

API will be available at:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

### Running the Streamlit App

Start the Streamlit dashboard:

```bash
streamlit run app/streamlit_app.py
```

Dashboard will be available at: http://localhost:8501

### Docker Deployment

Build and run with Docker Compose:

```bash
# Build images
docker-compose build

# Start services
docker-compose up -d

# View logs
docker-compose logs -f

# Stop services
docker-compose down
```

Services:
- **API**: http://localhost:8000
- **Streamlit**: http://localhost:8501

## 📡 API Usage

### Predict Single Car Price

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

Response:
```json
{
  "predicted_price": 55000.0,
  "confidence_lower": 49500.0,
  "confidence_upper": 60500.0,
  "model_name": "Saudi Used Cars Price Prediction"
}
```

### Health Check

```bash
curl http://localhost:8000/health
```

## 🧪 Testing

Run tests with coverage:

```bash
# Run all tests
pytest tests/ -v

# With coverage report
pytest tests/ -v --cov=src --cov-report=html

# View coverage report
open htmlcov/index.html
```

## 📈 Model Details

### Algorithms Used

1. **LightGBM**: Fast gradient boosting with categorical feature support
2. **CatBoost**: Handles categorical features natively, robust to overfitting
3. **XGBoost**: Industry-standard gradient boosting
4. **Random Forest**: Ensemble method for baseline
5. **Stacking Ensemble**: Meta-model combining all above

### Hyperparameter Optimization

- **Framework**: Optuna (Bayesian optimization)
- **Trials**: 50 per model
- **Cross-Validation**: 5-fold
- **Metric**: R² score

### Features

**Numerical**:
- Car Age (derived from Year)
- Mileage
- Engine Size

**Categorical**:
- Make (Manufacturer)
- Type (Model)
- Region
- Gear Type
- Origin
- Options (Trim level)

**Engineered**:
- Interaction features (Age × Mileage, Engine × Make)
- Price per kilometer
- Brand prestige indicator
- Age/Mileage categories

## 🔧 Configuration

Edit `configs/config.yaml` to customize:

- Model parameters
- Data paths
- API settings
- Logging configuration
- Feature engineering options

## 📝 Development

### Code Quality

```bash
# Format code
black src/ tests/ app/

# Lint
flake8 src/ tests/ app/ --max-line-length=100

# Type checking
mypy src/
```

### Adding New Models

1. Add model configuration to `configs/config.yaml`
2. Implement in `src/models/train.py`
3. Add tests in `tests/test_models.py`

## 🤝 Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👨‍💻 Author

**Nurdiansyah**

- GitHub: [@Nurdiansyah0](https://github.com/Nurdiansyah0)
- Project: [Capstone_3](https://github.com/Nurdiansyah0/Capstone_3)

## 🙏 Acknowledgments

- Dataset: Saudi Used Cars listings
- Frameworks: FastAPI, Streamlit, Scikit-learn, LightGBM, CatBoost, XGBoost
- Inspiration: Production ML best practices

## 📚 Documentation

For more detailed documentation, see:

- [API Guide](docs/API_GUIDE.md)
- [Model Card](docs/MODEL_CARD.md)
- [Deployment Guide](docs/DEPLOYMENT.md)

---

**Version**: 2.0.0 | **Last Updated**: 2026-01-26
