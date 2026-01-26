from typing import Type
from src.models.base_model import ModelStrategy
from src.models.strategies.xgboost_strategy import XGBoostStrategy
from src.models.strategies.lightgbm_strategy import LightGBMStrategy
from src.models.strategies.catboost_strategy import CatBoostStrategy
from src.models.strategies.random_forest_strategy import RandomForestStrategy

class ModelFactory:
    """Factory to create model strategies based on name."""
    
    _strategies = {
        "xgboost": XGBoostStrategy,
        "lightgbm": LightGBMStrategy,
        "catboost": CatBoostStrategy,
        "random_forest": RandomForestStrategy
    }

    @classmethod
    def get_strategy(cls, model_name: str) -> ModelStrategy:
        strategy_class = cls._strategies.get(model_name)
        if not strategy_class:
            raise ValueError(f"Unknown model strategy: {model_name}. Available: {list(cls._strategies.keys())}")
        return strategy_class()
