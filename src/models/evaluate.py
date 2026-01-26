"""Model evaluation with comprehensive metrics and visualizations."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

from ..utils.config import get_config
from ..utils.logger import get_logger

logger = get_logger(__name__)


class ModelEvaluator:
    """Evaluate model performance with comprehensive metrics."""
    
    def __init__(self, config_path: Optional[str] = None):
        """Initialize ModelEvaluator."""
        self.config = get_config(config_path)
        self.logger = logger
        
    def calculate_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> Dict[str, float]:
        """
        Calculate regression metrics.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            
        Returns:
            Dictionary of metrics
        """
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        r2 = r2_score(y_true, y_pred)
        
        # MAPE (Mean Absolute Percentage Error)
        mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1))) * 100
        
        metrics = {
            'MAE': float(mae),
            'RMSE': float(rmse),
            'R2': float(r2),
            'MAPE': float(mape)
        }
        
        return metrics
    
    def evaluate_model(
        self,
        model: Any,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        model_name: str = "Model"
    ) -> Dict[str, float]:
        """
        Evaluate model on test data.
        
        Args:
            model: Trained model
            X_test: Test features
            y_test: Test target
            model_name: Name of the model
            
        Returns:
            Dictionary of metrics
        """
        self.logger.info(f"Evaluating {model_name}...")
        
        y_pred = model.predict(X_test)
        metrics = self.calculate_metrics(y_test.values, y_pred)
        
        self.logger.info(
            f"{model_name} - MAE: {metrics['MAE']:.2f}, "
            f"RMSE: {metrics['RMSE']:.2f}, R²: {metrics['R2']:.4f}"
        )
        
        return metrics
    
    def compare_models(
        self,
        models: Dict[str, Any],
        X_test: pd.DataFrame,
        y_test: pd.Series
    ) -> pd.DataFrame:
        """
        Compare multiple models.
        
        Args:
            models: Dictionary of models
            X_test: Test features
            y_test: Test target
            
        Returns:
            DataFrame with comparison results
        """
        self.logger.info(f"Comparing {len(models)} models...")
        
        results = {}
        
        for name, model in models.items():
            metrics = self.evaluate_model(model, X_test, y_test, name)
            results[name] = metrics
        
        comparison_df = pd.DataFrame(results).T
        comparison_df = comparison_df.sort_values('R2', ascending=False)
        
        return comparison_df
    
    def plot_predictions(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        title: str = "Predictions vs Actual",
        save_path: Optional[str] = None
    ):
        """
        Plot predictions vs actual values.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            title: Plot title
            save_path: Path to save plot
        """
        plt.figure(figsize=(10, 6))
        
        plt.scatter(y_true, y_pred, alpha=0.5)
        plt.plot([y_true.min(), y_true.max()], 
                [y_true.min(), y_true.max()], 
                'r--', lw=2)
        
        plt.xlabel('Actual Price (SAR)')
        plt.ylabel('Predicted Price (SAR)')
        plt.title(title)
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"Saved plot to {save_path}")
        
        plt.close()
    
    def plot_residuals(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        save_path: Optional[str] = None
    ):
        """
        Plot residuals analysis.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            save_path: Path to save plot
        """
        residuals = y_true - y_pred
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Residuals vs Predicted
        axes[0].scatter(y_pred, residuals, alpha=0.5)
        axes[0].axhline(y=0, color='r', linestyle='--')
        axes[0].set_xlabel('Predicted Price (SAR)')
        axes[0].set_ylabel('Residuals')
        axes[0].set_title('Residual Plot')
        axes[0].grid(True, alpha=0.3)
        
        # Residuals distribution
        axes[1].hist(residuals, bins=50, edgecolor='black')
        axes[1].set_xlabel('Residuals')
        axes[1].set_ylabel('Frequency')
        axes[1].set_title('Residuals Distribution')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"Saved residuals plot to {save_path}")
        
        plt.close()
    
    def generate_evaluation_report(
        self,
        model: Any,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        model_name: str,
        output_dir: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Generate comprehensive evaluation report.
        
        Args:
            model: Trained model
            X_test: Test features
            y_test: Test target
            model_name: Name of the model
            output_dir: Directory to save report
            
        Returns:
            Evaluation report dictionary
        """
        self.logger.info(f"Generating evaluation report for {model_name}...")
        
        # Predictions
        y_pred = model.predict(X_test)
        
        # Metrics
        metrics = self.calculate_metrics(y_test.values, y_pred)
        
        # Create output directory
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            
            # Save plots
            self.plot_predictions(
                y_test.values, y_pred,
                f"{model_name} - Predictions vs Actual",
                output_dir / f"{model_name}_predictions.png"
            )
            
            self.plot_residuals(
                y_test.values, y_pred,
                output_dir / f"{model_name}_residuals.png"
            )
        
        report = {
            'model_name': model_name,
            'metrics': metrics,
            'predictions_sample': {
                'actual': y_test.head(10).tolist(),
                'predicted': y_pred[:10].tolist()
            }
        }
        
        # Save report
        if output_dir:
            report_path = output_dir / f"{model_name}_report.json"
            with open(report_path, 'w') as f:
                json.dump(report, f, indent=2)
            self.logger.info(f"Saved report to {report_path}")
        
        return report
