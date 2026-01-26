"""Feature engineering for creating new features and transforming data."""

import joblib
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler, RobustScaler

from ..utils.config import get_config
from ..utils.logger import get_logger

logger = get_logger(__name__)


class FeatureEngineer:
    """Create and transform features for model training."""
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize FeatureEngineer.
        
        Args:
            config_path: Path to configuration file
        """
        self.config = get_config(config_path)
        self.logger = logger
        
        self.encoder = None
        self.scaler = None
        self.feature_names = None
        
    def create_interaction_features(
        self,
        df: pd.DataFrame,
        interactions: Optional[List[Tuple[str, str]]] = None
    ) -> pd.DataFrame:
        """
        Create interaction features.
        
        Args:
            df: Input DataFrame
            interactions: List of feature pairs to interact
            
        Returns:
            DataFrame with interaction features
        """
        self.logger.info("Creating interaction features...")
        
        df = df.copy()
        
        if interactions is None:
            interactions = self.config.get(
                'features.interaction_features',
                [['Car_Age', 'Mileage'], ['Engine_Size', 'Car_Age']]
            )
        
        for feat1, feat2 in interactions:
            if feat1 in df.columns and feat2 in df.columns:
                # Only create interaction if both features are numerical
                if pd.api.types.is_numeric_dtype(df[feat1]) and pd.api.types.is_numeric_dtype(df[feat2]):
                    interaction_name = f"{feat1}_x_{feat2}"
                    df[interaction_name] = df[feat1] * df[feat2]
                    self.logger.info(f"Created interaction: {interaction_name}")
                else:
                    self.logger.warning(
                        f"Skipping interaction {feat1} x {feat2}: "
                        f"one or both features are not numerical"
                    )
        
        return df
    
    def create_derived_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create derived features based on domain knowledge.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with derived features
        """
        self.logger.info("Creating derived features...")
        
        df = df.copy()
        
        # Price per kilometer (if car has mileage)
        if 'Mileage' in df.columns and 'Price' in df.columns:
            df['Price_per_km'] = df['Price'] / (df['Mileage'] + 1)  # +1 to avoid division by zero
        
        # Engine size category - convert to string immediately
        if 'Engine_Size' in df.columns:
            df['Engine_Category'] = pd.cut(
                df['Engine_Size'],
                bins=[0, 1.5, 2.5, 4.0, 10.0],
                labels=['Small', 'Medium', 'Large', 'Very_Large']
            ).astype(str)
        
        # Age category - convert to string immediately
        if 'Car_Age' in df.columns:
            df['Age_Category'] = pd.cut(
                df['Car_Age'],
                bins=[-1, 2, 5, 10, 100],
                labels=['New', 'Recent', 'Mid_Age', 'Old']
            ).astype(str)
        
        # Mileage category - convert to string immediately
        if 'Mileage' in df.columns:
            df['Mileage_Category'] = pd.cut(
                df['Mileage'],
                bins=[-1, 50000, 100000, 200000, float('inf')],
                labels=['Low', 'Medium', 'High', 'Very_High']
            ).astype(str)
        
        # Brand prestige (based on common luxury brands)
        if 'Make' in df.columns:
            luxury_brands = [
                'Mercedes', 'BMW', 'Audi', 'Lexus', 'Porsche',
                'Land Rover', 'Jaguar', 'Cadillac', 'Infiniti'
            ]
            df['Is_Luxury'] = df['Make'].isin(luxury_brands).astype(int)
        
        self.logger.info(f"Created derived features, total columns: {len(df.columns)}")
        
        return df
    
    def encode_categorical_features(
        self,
        df: pd.DataFrame,
        categorical_features: Optional[List[str]] = None,
        method: str = 'onehot',
        fit: bool = True
    ) -> pd.DataFrame:
        """
        Encode categorical features.
        
        Args:
            df: Input DataFrame
            categorical_features: List of categorical columns
            method: Encoding method ('onehot', 'label')
            fit: Whether to fit encoder (True for train, False for test)
            
        Returns:
            DataFrame with encoded features
        """
        self.logger.info(f"Encoding categorical features using {method}...")
        
        df = df.copy()
        
        if categorical_features is None:
            categorical_features = self.config.get(
                'features.categorical_features',
                ['Make', 'Type', 'Gear_Type', 'Origin', 'Options', 'Region']
            )
            # Add derived categorical features if they exist
            derived_cats = ['Engine_Category', 'Age_Category', 'Mileage_Category']
            for cat in derived_cats:
                if cat in df.columns and cat not in categorical_features:
                    categorical_features.append(cat)
        
        # Filter to existing columns
        categorical_features = [f for f in categorical_features if f in df.columns]
        
        if method == 'onehot':
            if fit:
                self.encoder = OneHotEncoder(
                    drop='first',
                    sparse_output=False,
                    handle_unknown='ignore'
                )
                encoded = self.encoder.fit_transform(df[categorical_features])
                feature_names = self.encoder.get_feature_names_out(categorical_features)
            else:
                if self.encoder is None:
                    raise ValueError("Encoder not fitted. Call with fit=True first.")
                encoded = self.encoder.transform(df[categorical_features])
                feature_names = self.encoder.get_feature_names_out(categorical_features)
            
            # Create DataFrame with encoded features
            encoded_df = pd.DataFrame(
                encoded,
                columns=feature_names,
                index=df.index
            )
            
            # Drop original categorical columns and add encoded ones
            df = df.drop(columns=categorical_features)
            df = pd.concat([df, encoded_df], axis=1)
            
            self.logger.info(f"Encoded {len(categorical_features)} categorical features into {len(feature_names)} columns")
        
        return df
    
    def scale_numerical_features(
        self,
        df: pd.DataFrame,
        numerical_features: Optional[List[str]] = None,
        method: str = 'standard',
        fit: bool = True
    ) -> pd.DataFrame:
        """
        Scale numerical features.
        
        Args:
            df: Input DataFrame
            numerical_features: List of numerical columns
            method: Scaling method ('standard', 'robust')
            fit: Whether to fit scaler (True for train, False for test)
            
        Returns:
            DataFrame with scaled features
        """
        self.logger.info(f"Scaling numerical features using {method}...")
        
        df = df.copy()
        
        if numerical_features is None:
            numerical_features = self.config.get(
                'features.numerical_features',
                ['Car_Age', 'Mileage', 'Engine_Size']
            )
        
        # Filter to existing columns
        numerical_features = [f for f in numerical_features if f in df.columns]
        
        if method == 'standard':
            scaler_class = StandardScaler
        elif method == 'robust':
            scaler_class = RobustScaler
        else:
            raise ValueError(f"Unknown scaling method: {method}")
        
        if fit:
            self.scaler = scaler_class()
            scaled = self.scaler.fit_transform(df[numerical_features])
        else:
            if self.scaler is None:
                raise ValueError("Scaler not fitted. Call with fit=True first.")
            scaled = self.scaler.transform(df[numerical_features])
        
        # Replace original columns with scaled values
        df[numerical_features] = scaled
        
        self.logger.info(f"Scaled {len(numerical_features)} numerical features")
        
        return df
    
    def prepare_features(
        self,
        df: pd.DataFrame,
        target_col: str = 'Price',
        fit: bool = True,
        create_interactions: bool = True,
        create_derived: bool = True
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Complete feature preparation pipeline.
        
        Args:
            df: Input DataFrame
            target_col: Name of target column
            fit: Whether to fit transformers (True for train, False for test)
            create_interactions: Whether to create interaction features
            create_derived: Whether to create derived features
            
        Returns:
            Tuple of (X, y) where X is features and y is target
        """
        self.logger.info("Running feature preparation pipeline...")
        
        df = df.copy()
        
        # Separate target
        if target_col in df.columns:
            y = df[target_col].copy()
            df = df.drop(columns=[target_col])
        else:
            y = None
        
        # Create new features
        if create_interactions:
            df = self.create_interaction_features(df)
        
        if create_derived:
            df = self.create_derived_features(df)
        
        # Encode categorical features
        df = self.encode_categorical_features(df, fit=fit)
        
        # Scale numerical features
        df = self.scale_numerical_features(df, fit=fit)
        
        if fit:
            self.feature_names = list(df.columns)
            self.logger.info(f"Feature preparation complete: {len(self.feature_names)} features")
        
        return df, y
    
    def save_transformers(self, output_dir: str):
        """
        Save fitted transformers to disk.
        
        Args:
            output_dir: Directory to save transformers
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        if self.encoder is not None:
            encoder_path = output_dir / 'encoder.pkl'
            joblib.dump(self.encoder, encoder_path)
            self.logger.info(f"Saved encoder to {encoder_path}")
        
        if self.scaler is not None:
            scaler_path = output_dir / 'scaler.pkl'
            joblib.dump(self.scaler, scaler_path)
            self.logger.info(f"Saved scaler to {scaler_path}")
        
        if self.feature_names is not None:
            features_path = output_dir / 'feature_names.pkl'
            joblib.dump(self.feature_names, features_path)
            self.logger.info(f"Saved feature names to {features_path}")
    
    def load_transformers(self, input_dir: str):
        """
        Load fitted transformers from disk.
        
        Args:
            input_dir: Directory containing transformers
        """
        input_dir = Path(input_dir)
        
        encoder_path = input_dir / 'encoder.pkl'
        if encoder_path.exists():
            self.encoder = joblib.load(encoder_path)
            self.logger.info(f"Loaded encoder from {encoder_path}")
        
        scaler_path = input_dir / 'scaler.pkl'
        if scaler_path.exists():
            self.scaler = joblib.load(scaler_path)
            self.logger.info(f"Loaded scaler from {scaler_path}")
        
        features_path = input_dir / 'feature_names.pkl'
        if features_path.exists():
            self.feature_names = joblib.load(features_path)
            self.logger.info(f"Loaded feature names from {features_path}")
