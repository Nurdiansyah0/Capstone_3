from typing import Any, Dict, Protocol, Tuple, runtime_checkable
import pandas as pd

@runtime_checkable
class ModelStrategy(Protocol):
    """Protocol defining the interface for all model training strategies."""
    
    def train(self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any) -> Any:
        ...

    def predict(self, model: Any, X: pd.DataFrame) -> Any:
        ...
        
    def optimize_hyperparameters(self, X_train: pd.DataFrame, y_train: pd.Series, n_trials: int) -> Dict[str, Any]:
        ...

    @property
    def name(self) -> str:
        ...
