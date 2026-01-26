"""Data validation using schema checks and quality rules."""

from typing import Dict, List, Optional

import pandas as pd
from pydantic import BaseModel, Field, validator

from ..utils.logger import get_logger

logger = get_logger(__name__)


class CarDataSchema(BaseModel):
    """Schema for validating car data."""
    
    Type: str = Field(..., description="Car model type")
    Region: str = Field(..., description="Region in Saudi Arabia")
    Make: str = Field(..., description="Car manufacturer")
    Gear_Type: str = Field(..., description="Transmission type")
    Origin: str = Field(..., description="Market origin")
    Options: str = Field(..., description="Trim level")
    Year: int = Field(..., ge=1980, le=2030, description="Manufacturing year")
    Engine_Size: float = Field(..., gt=0, le=10, description="Engine capacity in liters")
    Mileage: int = Field(..., ge=0, description="Distance driven in km")
    Negotiable: bool = Field(..., description="Price negotiable flag")
    Price: int = Field(..., ge=0, description="Selling price in SAR")
    
    @validator('Gear_Type')
    def validate_gear_type(cls, v):
        """Validate gear type values."""
        valid_types = ['Manual', 'Automatic']
        if v not in valid_types:
            raise ValueError(f"Gear_Type must be one of {valid_types}")
        return v
    
    @validator('Origin')
    def validate_origin(cls, v):
        """Validate origin values."""
        valid_origins = ['Saudi', 'Gulf Arabic', 'Other', 'American Specs', 'European Specs']
        if v not in valid_origins:
            logger.warning(f"Unusual Origin value: {v}")
        return v
    
    class Config:
        """Pydantic config."""
        extra = 'forbid'


class DataValidator:
    """Validate data quality and schema compliance."""
    
    def __init__(self):
        """Initialize DataValidator."""
        self.logger = logger
        self.validation_results = {}
        
    def validate_schema(self, df: pd.DataFrame) -> Dict[str, any]:
        """
        Validate DataFrame against schema.
        
        Args:
            df: DataFrame to validate
            
        Returns:
            Dictionary with validation results
        """
        self.logger.info("Validating data schema...")
        
        results = {
            'valid_rows': 0,
            'invalid_rows': 0,
            'errors': [],
            'warnings': []
        }
        
        # Check required columns
        required_columns = [
            'Type', 'Region', 'Make', 'Gear_Type', 'Origin', 'Options',
            'Year', 'Engine_Size', 'Mileage', 'Negotiable', 'Price'
        ]
        
        missing_columns = set(required_columns) - set(df.columns)
        if missing_columns:
            results['errors'].append(f"Missing required columns: {missing_columns}")
            return results
        
        # Validate each row
        for idx, row in df.iterrows():
            try:
                CarDataSchema(**row.to_dict())
                results['valid_rows'] += 1
            except Exception as e:
                results['invalid_rows'] += 1
                if len(results['errors']) < 10:  # Limit error messages
                    results['errors'].append(f"Row {idx}: {str(e)}")
        
        self.logger.info(
            f"Schema validation: {results['valid_rows']} valid, "
            f"{results['invalid_rows']} invalid rows"
        )
        
        self.validation_results['schema'] = results
        return results
    
    def validate_data_quality(self, df: pd.DataFrame) -> Dict[str, any]:
        """
        Validate data quality (missing values, duplicates, outliers).
        
        Args:
            df: DataFrame to validate
            
        Returns:
            Dictionary with quality metrics
        """
        self.logger.info("Validating data quality...")
        
        results = {
            'total_rows': len(df),
            'missing_values': {},
            'duplicates': 0,
            'outliers': {},
            'warnings': []
        }
        
        # Check missing values
        missing = df.isnull().sum()
        results['missing_values'] = missing[missing > 0].to_dict()
        
        if results['missing_values']:
            results['warnings'].append(
                f"Missing values found in columns: {list(results['missing_values'].keys())}"
            )
        
        # Check duplicates
        duplicates = df.duplicated().sum()
        results['duplicates'] = int(duplicates)
        
        if duplicates > 0:
            results['warnings'].append(f"Found {duplicates} duplicate rows")
        
        # Check for zero prices (likely missing)
        zero_prices = (df['Price'] == 0).sum()
        if zero_prices > 0:
            results['warnings'].append(f"Found {zero_prices} rows with Price = 0")
        
        # Check for unrealistic values
        if 'Year' in df.columns:
            current_year = 2026
            future_years = (df['Year'] > current_year).sum()
            if future_years > 0:
                results['warnings'].append(f"Found {future_years} cars with future years")
        
        if 'Mileage' in df.columns:
            high_mileage = (df['Mileage'] > 1000000).sum()
            if high_mileage > 0:
                results['warnings'].append(
                    f"Found {high_mileage} cars with mileage > 1M km"
                )
        
        self.logger.info(f"Quality validation: {len(results['warnings'])} warnings")
        
        self.validation_results['quality'] = results
        return results
    
    def validate_statistical_properties(self, df: pd.DataFrame) -> Dict[str, any]:
        """
        Validate statistical properties of numerical columns.
        
        Args:
            df: DataFrame to validate
            
        Returns:
            Dictionary with statistical validation results
        """
        self.logger.info("Validating statistical properties...")
        
        numerical_cols = ['Year', 'Engine_Size', 'Mileage', 'Price']
        results = {}
        
        for col in numerical_cols:
            if col in df.columns:
                results[col] = {
                    'mean': float(df[col].mean()),
                    'median': float(df[col].median()),
                    'std': float(df[col].std()),
                    'min': float(df[col].min()),
                    'max': float(df[col].max()),
                    'q25': float(df[col].quantile(0.25)),
                    'q75': float(df[col].quantile(0.75))
                }
        
        self.validation_results['statistics'] = results
        return results
    
    def get_validation_report(self) -> Dict[str, any]:
        """
        Get complete validation report.
        
        Returns:
            Dictionary with all validation results
        """
        return self.validation_results
    
    def validate_all(self, df: pd.DataFrame) -> Dict[str, any]:
        """
        Run all validation checks.
        
        Args:
            df: DataFrame to validate
            
        Returns:
            Complete validation results
        """
        self.validate_schema(df)
        self.validate_data_quality(df)
        self.validate_statistical_properties(df)
        
        return self.get_validation_report()
