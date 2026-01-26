"""FastAPI application for model serving."""

import sys
from pathlib import Path
from typing import List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.api.schemas import (
    CarInput,
    ErrorResponse,
    HealthResponse,
    PredictionResponse
)
from src.models.predict import ModelPredictor
from src.utils.config import get_config
from src.utils.logger import setup_logger

# Initialize
config = get_config()
logger = setup_logger(level=config.get('logging.level', 'INFO'))

# Create FastAPI app
app = FastAPI(
    title="Saudi Used Cars Price Prediction API",
    description="REST API for predicting used car prices in Saudi Arabia",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.get('api.cors_origins', ["*"]),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize predictor
predictor = ModelPredictor()

try:
    predictor.load_model()
    predictor.load_feature_engineer()
    logger.info("Model and transformers loaded successfully")
    MODEL_LOADED = True
except Exception as e:
    logger.error(f"Error loading model: {e}")
    MODEL_LOADED = False


@app.get("/", tags=["Root"])
async def root():
    """Root endpoint."""
    return {
        "message": "Saudi Used Cars Price Prediction API",
        "version": "2.0.0",
        "docs": "/docs"
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy" if MODEL_LOADED else "unhealthy",
        "model_loaded": MODEL_LOADED,
        "version": "2.0.0"
    }


@app.post(
    "/predict",
    response_model=PredictionResponse,
    responses={400: {"model": ErrorResponse}},
    tags=["Prediction"]
)
async def predict_price(car: CarInput):
    """
    Predict car price for a single car.
    
    Args:
        car: Car features
        
    Returns:
        Prediction with confidence interval
    """
    if not MODEL_LOADED:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please check server logs."
        )
    
    try:
        # Convert to dict
        car_dict = car.dict()
        
        # Make prediction
        result = predictor.predict_single(car_dict)
        
        # Add model name
        result['model_name'] = config.get('project.name', 'unknown')
        
        logger.info(f"Prediction: {result['predicted_price']:.2f} SAR")
        
        return result
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(
            status_code=400,
            detail=f"Prediction failed: {str(e)}"
        )


@app.post(
    "/predict/batch",
    response_model=List[PredictionResponse],
    responses={400: {"model": ErrorResponse}},
    tags=["Prediction"]
)
async def predict_batch(cars: List[CarInput]):
    """
    Predict car prices for multiple cars.
    
    Args:
        cars: List of car features
        
    Returns:
        List of predictions with confidence intervals
    """
    if not MODEL_LOADED:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please check server logs."
        )
    
    try:
        # Convert to list of dicts
        cars_data = [car.dict() for car in cars]
        
        # Make predictions
        results_df = predictor.predict_batch(cars_data)
        
        # Convert to response format
        results = []
        for _, row in results_df.iterrows():
            results.append({
                'predicted_price': float(row['predicted_price']),
                'confidence_lower': float(row['confidence_lower']),
                'confidence_upper': float(row['confidence_upper']),
                'model_name': config.get('project.name', 'unknown')
            })
        
        logger.info(f"Batch prediction: {len(results)} cars")
        
        return results
        
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(
            status_code=400,
            detail=f"Batch prediction failed: {str(e)}"
        )


@app.get("/models", tags=["Models"])
async def list_models():
    """List available models."""
    return {
        "current_model": "best_model",
        "model_path": config.get('model_registry.best_model_path'),
        "available_algorithms": [
            "random_forest",
            "xgboost",
            "lightgbm",
            "catboost",
            "ensemble"
        ]
    }


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "main:app",
        host=config.get('api.host', '0.0.0.0'),
        port=config.get('api.port', 8000),
        reload=config.get('api.reload', True)
    )
