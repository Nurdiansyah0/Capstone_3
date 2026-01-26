from typing import Any, Dict
import pandas as pd
from catboost import CatBoostRegressor, Pool
from sklearn.model_selection import cross_val_score
import optuna

from src.models.base_model import ModelStrategy
from src.utils.config import settings

class CatBoostStrategy(ModelStrategy):
    @property
    def name(self) -> str:
        return "catboost"

    def train(self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any) -> Any:
        params = {
            "iterations": settings.model_config_params.catboost_iterations, # Using specific setting
            "depth": settings.model_config_params.max_depth,
            "learning_rate": settings.model_config_params.learning_rate,
            "random_state": settings.model_config_params.random_state,
            "verbose": False,
            "allow_writing_files": False,
            **kwargs 
        }
        # In this architecture, categorical features are handled by FeatureEngineer before training
        # But if raw categories were passed, we would specify cat_features here.
        model = CatBoostRegressor(**params)
        model.fit(X_train, y_train)
        return model

    def predict(self, model: Any, X: pd.DataFrame) -> Any:
        return model.predict(X)

    def optimize_hyperparameters(self, X_train: pd.DataFrame, y_train: pd.Series, n_trials: int) -> Dict[str, Any]:
        def objective(trial: optuna.Trial) -> float:
            params = {
                "iterations": trial.suggest_int("iterations", 100, 500),
                "depth": trial.suggest_int("depth", 3, 10),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3),
                "random_state": settings.model_config_params.random_state,
                "verbose": False,
                "allow_writing_files": False
            }
            model = CatBoostRegressor(**params)
            score = cross_val_score(model, X_train, y_train, cv=3, scoring="r2", n_jobs=-1).mean()
            return float(score)

        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=n_trials)
        return study.best_params
