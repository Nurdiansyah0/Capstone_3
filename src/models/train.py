from typing import Any, Dict, List, Optional
import pandas as pd
import joblib 
from pathlib import Path
from datetime import datetime
import json

from src.models.base_model import ModelStrategy
from src.models.model_factory import ModelFactory
from src.utils.config import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)

class ModelTrainer:
    """Orchestrates model training using Strategy Pattern."""
    
    def __init__(self):
        self.logger = logger
        self.best_model: Any = None
        self.best_model_name: str = ""
        self.training_history: Dict[str, Any] = {}

    def train_model(
        self, 
        model_name: str, 
        X_train: pd.DataFrame, 
        y_train: pd.Series,
        optimize: bool = False,
        n_trials: int = 20
    ) -> Any:
        
        strategy = ModelFactory.get_strategy(model_name)
        self.logger.info(f"Initialized strategy: {strategy.name}")

        params = {}
        if optimize:
            self.logger.info(f"Optimizing hyperparameters for {model_name}...")
            params = strategy.optimize_hyperparameters(X_train, y_train, n_trials=n_trials)
            self.logger.info(f"Best params for {model_name}: {params}")

        self.logger.info(f"Training {model_name}...")
        model = strategy.train(X_train, y_train, **params)
        
        # Simple evaluation on train set for history
        score = model.score(X_train, y_train)
        self.training_history[model_name] = {"train_r2": score, "params": params}
        self.logger.info(f"{model_name} Train R2: {score:.4f}")

        return model

    def train_multiple_models(
        self,
        model_names: List[str],
        X_train: pd.DataFrame,
        y_train: pd.Series,
        optimize: bool = False
    ) -> Dict[str, Any]:
        
        trained_models = {}
        for name in model_names:
            try:
                model = self.train_model(name, X_train, y_train, optimize=optimize)
                trained_models[name] = model
            except Exception as e:
                self.logger.error(f"Failed to train {name}: {e}")
        
        # Select best based on train score (naive, ideally use validation set)
        if trained_models:
            self.best_model_name = max(self.training_history, key=lambda k: self.training_history[k]['train_r2'])
            self.best_model = trained_models[self.best_model_name]
            self.logger.info(f"Best model selected: {self.best_model_name}")

        return trained_models

    def save_best_model(self, output_dir: str = "models/artifacts") -> str:
        if not self.best_model:
            raise ValueError("No model trained yet.")
        
        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{self.best_model_name}_{timestamp}.pkl"
        full_path = path / filename
        
        joblib.dump(self.best_model, full_path)
        
        # Also save metadata
        meta_path = path / "model_metadata.json"
        with open(meta_path, 'w') as f:
            json.dump({
                "model_name": self.best_model_name,
                "timestamp": timestamp,
                "metrics": self.training_history.get(self.best_model_name),
            }, f, indent=2)
            
        self.logger.info(f"Saved best model to {full_path}")
        return str(full_path)
