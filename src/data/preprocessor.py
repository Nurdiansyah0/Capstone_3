"""Data preprocessing pipeline for cleaning and transforming data."""

import datetime
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

from ..utils.config import get_config
from ..utils.logger import get_logger

logger = get_logger(__name__)


class DataPreprocessor:
    """Preprocess data for model training."""
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize DataPreprocessor.
        
        Args:
            config_path: Path to configuration file
        """
        self.config = get_config(config_path)
        self.logger = logger
        self.random_seed = self.config.random_seed
        
    def handle_missing_prices(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Handle missing prices (Price = 0) by imputing with median by Make and Year.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with imputed prices
        """
        self.logger.info("Handling missing prices...")
        
        df = df.copy()
        df['Price'] = pd.to_numeric(df['Price'], errors='coerce')
        
        zero_prices = (df['Price'] == 0).sum()
        self.logger.info(f"Found {zero_prices} rows with Price = 0")
        
        if zero_prices > 0:
            # Calculate median price by Make and Year
            df_nonzero = df[df['Price'] > 0]
            price_medians = df_nonzero.groupby(['Make', 'Year'])['Price'].median()
            
            # Impute zero prices
            def impute_price(row):
                if row['Price'] == 0:
                    key = (row['Make'], row['Year'])
                    if key in price_medians.index:
                        return price_medians[key]
                    else:
                        return df_nonzero['Price'].median()
                return row['Price']
            
            df['Price'] = df.apply(impute_price, axis=1)
            
            self.logger.info(f"Imputed {zero_prices} missing prices")
        
        return df
    
    def remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Remove duplicate rows.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame without duplicates
        """
        self.logger.info("Removing duplicates...")
        
        initial_rows = len(df)
        df = df.drop_duplicates()
        removed = initial_rows - len(df)
        
        self.logger.info(f"Removed {removed} duplicate rows")
        
        return df
    
    def handle_outliers(
        self,
        df: pd.DataFrame,
        method: str = 'zscore_iqr',
        threshold: float = 3.0
    ) -> pd.DataFrame:
        """
        Handle outliers in Price column.
        
        Args:
            df: Input DataFrame
            method: Outlier detection method ('zscore', 'iqr', 'zscore_iqr')
            threshold: Z-score threshold for outlier detection
            
        Returns:
            DataFrame with outliers removed
        """
        self.logger.info(f"Handling outliers using method: {method}")
        
        df = df.copy()
        initial_rows = len(df)
        
        if method in ['zscore', 'zscore_iqr']:
            # Z-score method
            z_scores = np.abs(stats.zscore(df['Price']))
            df = df[z_scores < threshold]
            self.logger.info(f"Z-score filtering: removed {initial_rows - len(df)} rows")
        
        if method in ['iqr', 'zscore_iqr']:
            # IQR method
            Q1 = df['Price'].quantile(0.25)
            Q3 = df['Price'].quantile(0.75)
            IQR = Q3 - Q1
            
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            before_iqr = len(df)
            df = df[(df['Price'] >= lower_bound) & (df['Price'] <= upper_bound)]
            self.logger.info(f"IQR filtering: removed {before_iqr - len(df)} rows")
        
        total_removed = initial_rows - len(df)
        self.logger.info(f"Total outliers removed: {total_removed}")
        
        return df
    
    def create_car_age_feature(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create Car_Age feature from Year.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with Car_Age feature
        """
        self.logger.info("Creating Car_Age feature...")
        
        df = df.copy()
        current_year = datetime.datetime.now().year
        df['Car_Age'] = current_year - df['Year']
        
        self.logger.info(f"Created Car_Age feature (current year: {current_year})")
        
        return df
    
    def split_data(
        self,
        df: pd.DataFrame,
        test_size: float = 0.2,
        validation_size: float = 0.0,
        stratify_column: Optional[str] = None
    ) -> Tuple[pd.DataFrame, ...]:
        """
        Split data into train, validation (optional), and test sets.
        
        Args:
            df: Input DataFrame
            test_size: Proportion of data for test set
            validation_size: Proportion of data for validation set (from train)
            stratify_column: Column to use for stratification
            
        Returns:
            Tuple of (train_df, test_df) or (train_df, val_df, test_df)
        """
        self.logger.info(
            f"Splitting data: test_size={test_size}, "
            f"validation_size={validation_size}"
        )
        
        stratify = df[stratify_column] if stratify_column else None
        
        # Split into train and test
        train_df, test_df = train_test_split(
            df,
            test_size=test_size,
            random_state=self.random_seed,
            stratify=stratify
        )
        
        self.logger.info(f"Train: {len(train_df)} rows, Test: {len(test_df)} rows")
        
        # Optionally split train into train and validation
        if validation_size > 0:
            val_size = validation_size / (1 - test_size)
            train_df, val_df = train_test_split(
                train_df,
                test_size=val_size,
                random_state=self.random_seed
            )
            
            self.logger.info(
                f"Final split - Train: {len(train_df)}, "
                f"Val: {len(val_df)}, Test: {len(test_df)}"
            )
            
            return train_df, val_df, test_df
        
        return train_df, test_df
    
    def preprocess_pipeline(
        self,
        df: pd.DataFrame,
        handle_missing: bool = True,
        remove_dupes: bool = True,
        handle_outliers_flag: bool = True,
        create_features: bool = True
    ) -> pd.DataFrame:
        """
        Run complete preprocessing pipeline.
        
        Args:
            df: Input DataFrame
            handle_missing: Whether to handle missing prices
            remove_dupes: Whether to remove duplicates
            handle_outliers_flag: Whether to handle outliers
            create_features: Whether to create new features
            
        Returns:
            Preprocessed DataFrame
        """
        self.logger.info("Running preprocessing pipeline...")
        
        df = df.copy()
        initial_rows = len(df)
        
        if handle_missing:
            df = self.handle_missing_prices(df)
        
        if remove_dupes:
            df = self.remove_duplicates(df)
        
        if handle_outliers_flag:
            outlier_method = self.config.get(
                'preprocessing.outlier_method',
                'zscore_iqr'
            )
            outlier_threshold = self.config.get(
                'preprocessing.outlier_threshold',
                3.0
            )
            df = self.handle_outliers(df, outlier_method, outlier_threshold)
        
        if create_features:
            df = self.create_car_age_feature(df)
        
        final_rows = len(df)
        self.logger.info(
            f"Preprocessing complete: {initial_rows} -> {final_rows} rows "
            f"({initial_rows - final_rows} removed)"
        )
        
        return df
