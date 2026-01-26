"""Model prediction pipeline for production use."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import joblib
import numpy as np
import pandas as pd

from ..features.feature_engineering import FeatureEngineer
from ..utils.config import get_config
from ..utils.logger import get_logger

logger = get_logger(__name__)


from ..data.preprocessor import DataPreprocessor

class ModelPredictor:
    """Make predictions using trained models."""
    
    def __init__(self, config_path: Optional[str] = None):
        """Initialize ModelPredictor."""
        self.config = get_config(config_path)
        self.logger = logger
        
        self.model = None
        self.feature_engineer = None
        self.preprocessor = DataPreprocessor(config_path)
        
    def load_model(self, model_path: Optional[str] = None) -> Any:
        """
        Load trained model.
        
        Args:
            model_path: Path to model file
            
        Returns:
            Loaded model
        """
        if model_path is None:
            model_path = self.config.get('model_registry.best_model_path')
        
        model_path = Path(model_path)
        
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        self.model = joblib.load(model_path)
        self.logger.info(f"Loaded model from {model_path}")
        
        return self.model
    
    def load_feature_engineer(self, artifacts_dir: Optional[str] = None):
        """
        Load feature engineering transformers.
        
        Args:
            artifacts_dir: Directory containing transformers
        """
        if artifacts_dir is None:
            artifacts_dir = self.config.model_artifacts_path
        
        self.feature_engineer = FeatureEngineer(self.config)
        self.feature_engineer.load_transformers(artifacts_dir)
        
        self.logger.info("Loaded feature engineering transformers")
    
    def preprocess_input(
        self,
        data: Union[Dict, pd.DataFrame]
    ) -> pd.DataFrame:
        """
        Preprocess input data for prediction.
        
        Args:
            data: Input data (dict or DataFrame)
            
        Returns:
            Preprocessed features
        """
        if isinstance(data, dict):
            df = pd.DataFrame([data])
        else:
            df = data.copy()
        
        # Apply data preprocessing (create Car_Age, etc.)
        # We only enable create_features=True for inference
        df = self.preprocessor.preprocess_pipeline(
            df,
            handle_missing=False,  # No price to impute
            remove_dupes=False,    # Keep input rows
            handle_outliers_flag=False, # Make prediction for all input
            create_features=True
        )
        
        # Apply feature engineering
        if self.feature_engineer is None:
            self.load_feature_engineer()
        
        X, _ = self.feature_engineer.prepare_features(
            df,
            target_col='Price' if 'Price' in df.columns else None,
            fit=False
        )
        
        return X
    
    def predict(
        self,
        data: Union[Dict, pd.DataFrame],
        return_confidence: bool = False
    ) -> Union[np.ndarray, Dict[str, Any]]:
        """
        Make predictions.
        
        Args:
            data: Input data
            return_confidence: Whether to return confidence intervals
            
        Returns:
            Predictions or dict with predictions and confidence
        """
        if self.model is None:
            self.load_model()
        
        X = self.preprocess_input(data)
        predictions = self.model.predict(X)
        
        if return_confidence:
            # Simple confidence interval (±10% for now)
            # In production, use quantile regression or prediction intervals
            confidence_lower = predictions * 0.9
            confidence_upper = predictions * 1.1
            
            return {
                'predictions': predictions,
                'confidence_lower': confidence_lower,
                'confidence_upper': confidence_upper
            }
        
        return predictions
    
    def predict_single(
        self,
        car_data: Dict[str, Any]
    ) -> Dict[str, float]:
        """
        Predict price for a single car.
        
        Args:
            car_data: Dictionary with car features
            
        Returns:
            Dictionary with prediction and confidence interval
        """
        result = self.predict(car_data, return_confidence=True)
        
        return {
            'predicted_price': float(result['predictions'][0]),
            'confidence_lower': float(result['confidence_lower'][0]),
            'confidence_upper': float(result['confidence_upper'][0])
        }
    
    def predict_batch(
        self,
        cars_data: List[Dict[str, Any]]
    ) -> pd.DataFrame:
        """
        Predict prices for multiple cars.
        
        Args:
            cars_data: List of car feature dictionaries
            
        Returns:
            DataFrame with predictions
        """
        df = pd.DataFrame(cars_data)
        result = self.predict(df, return_confidence=True)
        
        df['predicted_price'] = result['predictions']
        df['confidence_lower'] = result['confidence_lower']
        df['confidence_upper'] = result['confidence_upper']
        
        return df
