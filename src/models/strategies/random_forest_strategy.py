from typing import Any, Dict
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score
import optuna

from src.models.base_model import ModelStrategy
from src.utils.config import settings

class RandomForestStrategy(ModelStrategy):
    @property
    def name(self) -> str:
        return "random_forest"

    def train(self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any) -> Any:
        params = {
            "n_estimators": settings.model_config_params.n_estimators,
            "max_depth": settings.model_config_params.max_depth,
            "random_state": settings.model_config_params.random_state,
            "n_jobs": settings.model_config_params.n_jobs,
            **kwargs 
        }
        model = RandomForestRegressor(**params)
        model.fit(X_train, y_train)
        return model

    def predict(self, model: Any, X: pd.DataFrame) -> Any:
        return model.predict(X)

    def optimize_hyperparameters(self, X_train: pd.DataFrame, y_train: pd.Series, n_trials: int) -> Dict[str, Any]:
        def objective(trial: optuna.Trial) -> float:
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 500),
                "max_depth": trial.suggest_int("max_depth", 3, 20),
                "min_samples_split": trial.suggest_int("min_samples_split", 2, 10),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 5),
                "random_state": settings.model_config_params.random_state,
                "n_jobs": settings.model_config_params.n_jobs
            }
            model = RandomForestRegressor(**params)
            score = cross_val_score(model, X_train, y_train, cv=3, scoring="r2", n_jobs=-1).mean()
            return float(score)

        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=n_trials)
        return study.best_params
