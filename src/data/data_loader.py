"""Data loading utilities with error handling and validation."""

from pathlib import Path
from typing import Optional, Tuple

import pandas as pd

from ..utils.config import get_config
from ..utils.logger import get_logger

logger = get_logger(__name__)


class DataLoader:
    """Load and manage data for the Saudi Used Cars project."""
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize DataLoader.
        
        Args:
            config_path: Path to configuration file
        """
        self.config = get_config(config_path)
        self.logger = logger
        
    def load_raw_data(self, file_path: Optional[str] = None) -> pd.DataFrame:
        """
        Load raw data from CSV file.
        
        Args:
            file_path: Path to CSV file. If None, uses path from config.
            
        Returns:
            DataFrame with raw data
            
        Raises:
            FileNotFoundError: If data file doesn't exist
            ValueError: If data file is empty or invalid
        """
        if file_path is None:
            file_path = self.config.raw_data_path
            
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"Data file not found: {file_path}")
        
        self.logger.info(f"Loading raw data from: {file_path}")
        
        try:
            df = pd.read_csv(file_path)
        except Exception as e:
            raise ValueError(f"Error loading CSV file: {e}")
        
        if df.empty:
            raise ValueError("Loaded DataFrame is empty")
        
        self.logger.info(f"Loaded {len(df)} rows and {len(df.columns)} columns")
        self.logger.info(f"Columns: {list(df.columns)}")
        
        return df
    
    def save_processed_data(
        self,
        df: pd.DataFrame,
        file_name: str,
        output_dir: Optional[str] = None
    ) -> str:
        """
        Save processed data to CSV file.
        
        Args:
            df: DataFrame to save
            file_name: Name of output file
            output_dir: Output directory. If None, uses config path.
            
        Returns:
            Path to saved file
        """
        if output_dir is None:
            output_dir = self.config.processed_data_path
            
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        output_path = output_dir / file_name
        
        self.logger.info(f"Saving processed data to: {output_path}")
        df.to_csv(output_path, index=False)
        
        self.logger.info(f"Saved {len(df)} rows to {output_path}")
        
        return str(output_path)
    
    def load_train_test_data(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Load train and test data.
        
        Returns:
            Tuple of (train_df, test_df)
        """
        train_path = self.config.get('data.train_data_path')
        test_path = self.config.get('data.test_data_path')
        
        if train_path and Path(train_path).exists():
            self.logger.info(f"Loading train data from: {train_path}")
            train_df = pd.read_csv(train_path)
        else:
            raise FileNotFoundError(f"Train data not found: {train_path}")
        
        if test_path and Path(test_path).exists():
            self.logger.info(f"Loading test data from: {test_path}")
            test_df = pd.read_csv(test_path)
        else:
            raise FileNotFoundError(f"Test data not found: {test_path}")
        
        self.logger.info(f"Train: {len(train_df)} rows, Test: {len(test_df)} rows")
        
        return train_df, test_df
    
    def get_data_info(self, df: pd.DataFrame) -> dict:
        """
        Get information about the DataFrame.
        
        Args:
            df: DataFrame to analyze
            
        Returns:
            Dictionary with data information
        """
        info = {
            'n_rows': len(df),
            'n_columns': len(df.columns),
            'columns': list(df.columns),
            'dtypes': df.dtypes.to_dict(),
            'missing_values': df.isnull().sum().to_dict(),
            'memory_usage_mb': df.memory_usage(deep=True).sum() / 1024**2
        }
        
        return info
