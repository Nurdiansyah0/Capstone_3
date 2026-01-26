"""Model training with multiple algorithms and hyperparameter optimization."""

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor, StackingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score
from xgboost import XGBRegressor

try:
    import optuna
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False

from ..utils.config import get_config
from ..utils.logger import get_logger

logger = get_logger(__name__)


class ModelTrainer:
    """Train and optimize machine learning models."""
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize ModelTrainer.
        
        Args:
            config_path: Path to configuration file
        """
        self.config = get_config(config_path)
        self.logger = logger
        self.random_seed = self.config.random_seed
        
        self.models = {}
        self.best_model = None
        self.best_model_name = None
        self.training_history = {}
        
    def get_model(self, model_name: str) -> Any:
        """
        Get model instance with default parameters.
        
        Args:
            model_name: Name of the model
            
        Returns:
            Model instance
        """
        model_configs = {
            'random_forest': RandomForestRegressor(
                **self.config.get('models.random_forest', {})
            ),
            'xgboost': XGBRegressor(
                **self.config.get('models.xgboost', {})
            ),
            'lightgbm': LGBMRegressor(
                **self.config.get('models.lightgbm', {})
            ),
            'catboost': CatBoostRegressor(
                **self.config.get('models.catboost', {})
            ),
            'linear_regression': LinearRegression()
        }
        
        if model_name not in model_configs:
            raise ValueError(f"Unknown model: {model_name}")
        
        return model_configs[model_name]
    
    def train_model(
        self,
        model_name: str,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None
    ) -> Tuple[Any, Dict[str, float]]:
        """
        Train a single model.
        
        Args:
            model_name: Name of the model to train
            X_train: Training features
            y_train: Training target
            X_val: Validation features (optional)
            y_val: Validation target (optional)
            
        Returns:
            Tuple of (trained_model, metrics)
        """
        self.logger.info(f"Training {model_name}...")
        
        start_time = time.time()
        
        model = self.get_model(model_name)
        
        # Train model
        if model_name in ['xgboost', 'lightgbm', 'catboost'] and X_val is not None:
            # Use early stopping for gradient boosting models
            if model_name == 'catboost':
                model.fit(
                    X_train, y_train,
                    eval_set=(X_val, y_val),
                    verbose=False
                )
            else:
                model.fit(
                    X_train, y_train,
                    eval_set=[(X_val, y_val)],
                    verbose=False
                )
        else:
            model.fit(X_train, y_train)
        
        training_time = time.time() - start_time
        
        # Calculate metrics
        train_score = model.score(X_train, y_train)
        metrics = {
            'train_r2': train_score,
            'training_time': training_time
        }
        
        if X_val is not None:
            val_score = model.score(X_val, y_val)
            metrics['val_r2'] = val_score
        
        self.logger.info(
            f"{model_name} trained in {training_time:.2f}s - "
            f"Train R²: {train_score:.4f}"
        )
        
        self.models[model_name] = model
        self.training_history[model_name] = metrics
        
        return model, metrics
    
    def train_all_models(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
        models_to_train: Optional[list] = None
    ) -> Dict[str, Any]:
        """
        Train multiple models.
        
        Args:
            X_train: Training features
            y_train: Training target
            X_val: Validation features (optional)
            y_val: Validation target (optional)
            models_to_train: List of model names to train
            
        Returns:
            Dictionary of trained models
        """
        if models_to_train is None:
            models_to_train = ['random_forest', 'xgboost', 'lightgbm', 'catboost']
        
        self.logger.info(f"Training {len(models_to_train)} models...")
        
        for model_name in models_to_train:
            try:
                self.train_model(model_name, X_train, y_train, X_val, y_val)
            except Exception as e:
                self.logger.error(f"Error training {model_name}: {e}")
        
        # Select best model based on validation R²
        if X_val is not None:
            best_name = max(
                self.training_history.items(),
                key=lambda x: x[1].get('val_r2', 0)
            )[0]
        else:
            best_name = max(
                self.training_history.items(),
                key=lambda x: x[1].get('train_r2', 0)
            )[0]
        
        self.best_model = self.models[best_name]
        self.best_model_name = best_name
        
        self.logger.info(f"Best model: {best_name}")
        
        return self.models
    
    def create_ensemble(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        models_to_use: Optional[list] = None
    ) -> Any:
        """
        Create stacking ensemble model.
        
        Args:
            X_train: Training features
            y_train: Training target
            models_to_use: List of model names to include in ensemble
            
        Returns:
            Trained ensemble model
        """
        self.logger.info("Creating stacking ensemble...")
        
        if models_to_use is None:
            models_to_use = self.config.get(
                'models.ensemble.use_models',
                ['lightgbm', 'catboost', 'xgboost']
            )
        
        # Create base estimators
        estimators = [
            (name, self.get_model(name))
            for name in models_to_use
        ]
        
        # Create stacking ensemble
        ensemble = StackingRegressor(
            estimators=estimators,
            final_estimator=LinearRegression(),
            cv=5,
            n_jobs=-1
        )
        
        self.logger.info(f"Training ensemble with {len(estimators)} base models...")
        ensemble.fit(X_train, y_train)
        
        self.models['ensemble'] = ensemble
        
        return ensemble
    
    def optimize_hyperparameters(
        self,
        model_name: str,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        n_trials: int = 50
    ) -> Dict[str, Any]:
        """
        Optimize hyperparameters using Optuna.
        
        Args:
            model_name: Name of model to optimize
            X_train: Training features
            y_train: Training target
            n_trials: Number of optimization trials
            
        Returns:
            Best hyperparameters
        """
        if not OPTUNA_AVAILABLE:
            self.logger.warning("Optuna not available, skipping optimization")
            return {}
        
        self.logger.info(f"Optimizing {model_name} hyperparameters...")
        
        def objective(trial):
            if model_name == 'lightgbm':
                params = {
                    'n_estimators': trial.suggest_int('n_estimators', 100, 500),
                    'max_depth': trial.suggest_int('max_depth', 3, 15),
                    'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
                    'num_leaves': trial.suggest_int('num_leaves', 20, 100),
                    'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                    'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                    'random_state': self.random_seed,
                    'n_jobs': -1,
                    'verbose': -1
                }
                model = LGBMRegressor(**params)
            
            elif model_name == 'xgboost':
                params = {
                    'n_estimators': trial.suggest_int('n_estimators', 100, 500),
                    'max_depth': trial.suggest_int('max_depth', 3, 15),
                    'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
                    'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                    'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                    'random_state': self.random_seed,
                    'n_jobs': -1
                }
                model = XGBRegressor(**params)
            
            elif model_name == 'catboost':
                params = {
                    'iterations': trial.suggest_int('iterations', 100, 500),
                    'depth': trial.suggest_int('depth', 3, 10),
                    'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
                    'random_state': self.random_seed,
                    'verbose': False
                }
                model = CatBoostRegressor(**params)
            
            else:
                raise ValueError(f"Optimization not supported for {model_name}")
            
            # Cross-validation score
            scores = cross_val_score(
                model, X_train, y_train,
                cv=5, scoring='r2', n_jobs=-1
            )
            
            return scores.mean()
        
        study = optuna.create_study(direction='maximize')
        study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
        
        self.logger.info(f"Best R² score: {study.best_value:.4f}")
        self.logger.info(f"Best parameters: {study.best_params}")
        
        return study.best_params
    
    def save_model(
        self,
        model: Any,
        model_name: str,
        output_dir: Optional[str] = None
    ) -> str:
        """
        Save trained model to disk.
        
        Args:
            model: Trained model
            model_name: Name of the model
            output_dir: Output directory
            
        Returns:
            Path to saved model
        """
        if output_dir is None:
            output_dir = self.config.model_artifacts_path
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_path = output_dir / f"{model_name}_{timestamp}.pkl"
        
        joblib.dump(model, model_path)
        
        self.logger.info(f"Saved model to {model_path}")
        
        # Also save as best_model.pkl
        best_path = output_dir.parent / "best_model.pkl"
        joblib.dump(model, best_path)
        
        # Save metadata
        metadata = {
            'model_name': model_name,
            'timestamp': timestamp,
            'metrics': self.training_history.get(model_name, {}),
            'config': self.config.get_all()
        }
        
        metadata_path = output_dir.parent / "model_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2, default=str)
        
        return str(model_path)
    
    def load_model(self, model_path: str) -> Any:
        """
        Load trained model from disk.
        
        Args:
            model_path: Path to model file
            
        Returns:
            Loaded model
        """
        model_path = Path(model_path)
        
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        model = joblib.load(model_path)
        
        self.logger.info(f"Loaded model from {model_path}")
        
        return model
