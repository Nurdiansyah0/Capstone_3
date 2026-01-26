from typing import Any, Dict
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.model_selection import cross_val_score
import optuna

from src.models.base_model import ModelStrategy
from src.utils.config import settings

class LightGBMStrategy(ModelStrategy):
    @property
    def name(self) -> str:
        return "lightgbm"

    def train(self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any) -> Any:
        params = {
            "n_estimators": settings.model_config_params.n_estimators,
            "max_depth": settings.model_config_params.max_depth,
            "learning_rate": settings.model_config_params.learning_rate,
            "random_state": settings.model_config_params.random_state,
            "n_jobs": settings.model_config_params.n_jobs,
            "verbose": -1,
            **kwargs 
        }
        model = LGBMRegressor(**params)
        model.fit(X_train, y_train)
        return model

    def predict(self, model: Any, X: pd.DataFrame) -> Any:
        return model.predict(X)

    def optimize_hyperparameters(self, X_train: pd.DataFrame, y_train: pd.Series, n_trials: int) -> Dict[str, Any]:
        def objective(trial: optuna.Trial) -> float:
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 500),
                "max_depth": trial.suggest_int("max_depth", 3, 15),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3),
                "num_leaves": trial.suggest_int("num_leaves", 20, 100),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "random_state": settings.model_config_params.random_state,
                "n_jobs": settings.model_config_params.n_jobs,
                "verbose": -1
            }
            model = LGBMRegressor(**params)
            # Use negative MSE or R2 depending on objective, here we maximize R2
            score = cross_val_score(model, X_train, y_train, cv=3, scoring="r2", n_jobs=-1).mean()
            return float(score)

        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=n_trials)
        return study.best_params
