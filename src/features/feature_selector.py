"""Feature selection for identifying most important features."""

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import RFE
from sklearn.linear_model import LinearRegression

from ..utils.config import get_config
from ..utils.logger import get_logger

logger = get_logger(__name__)


class FeatureSelector:
    """Select most important features for model training."""
    
    def __init__(self, config_path: Optional[str] = None):
        """Initialize FeatureSelector."""
        self.config = get_config(config_path)
        self.logger = logger
        self.feature_importance = None
        
    def get_feature_importance(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        method: str = 'random_forest'
    ) -> pd.DataFrame:
        """
        Calculate feature importance.
        
        Args:
            X: Feature matrix
            y: Target vector
            method: Method for calculating importance
            
        Returns:
            DataFrame with feature importance scores
        """
        self.logger.info(f"Calculating feature importance using {method}...")
        
        if method == 'random_forest':
            model = RandomForestRegressor(
                n_estimators=100,
                random_state=self.config.random_seed,
                n_jobs=-1
            )
            model.fit(X, y)
            importance = model.feature_importances_
        else:
            raise ValueError(f"Unknown method: {method}")
        
        # Create DataFrame with importance scores
        importance_df = pd.DataFrame({
            'Feature': X.columns,
            'Importance': importance
        }).sort_values('Importance', ascending=False)
        
        self.feature_importance = importance_df
        
        self.logger.info(f"Top 5 features: {list(importance_df['Feature'].head())}")
        
        return importance_df
    
    def select_top_features(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        n_features: int = 10
    ) -> List[str]:
        """
        Select top N most important features.
        
        Args:
            X: Feature matrix
            y: Target vector
            n_features: Number of features to select
            
        Returns:
            List of selected feature names
        """
        if self.feature_importance is None:
            self.get_feature_importance(X, y)
        
        selected = list(self.feature_importance['Feature'].head(n_features))
        
        self.logger.info(f"Selected top {n_features} features")
        
        return selected
    
    def rfe_selection(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        n_features: int = 10
    ) -> List[str]:
        """
        Select features using Recursive Feature Elimination.
        
        Args:
            X: Feature matrix
            y: Target vector
            n_features: Number of features to select
            
        Returns:
            List of selected feature names
        """
        self.logger.info(f"Running RFE to select {n_features} features...")
        
        estimator = LinearRegression()
        rfe = RFE(estimator=estimator, n_features_to_select=n_features)
        rfe.fit(X, y)
        
        selected = list(X.columns[rfe.support_])
        
        self.logger.info(f"RFE selected features: {selected}")
        
        return selected
