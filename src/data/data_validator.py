"""Data validation using pandera."""

from typing import Dict, List, Optional
import pandas as pd
import pandera as pa
from pandera.typing import DataFrame, Series

from src.utils.logger import get_logger

logger = get_logger(__name__)

class CarDataSchema(pa.DataFrameModel):
    """Pandera schema for validating car data."""
    
    Type: Series[str] = pa.Field(description="Car model type")
    Region: Series[str] = pa.Field(description="Region in Saudi Arabia")
    Make: Series[str] = pa.Field(description="Car manufacturer")
    Gear_Type: Series[str] = pa.Field(isin=["Manual", "Automatic"], description="Transmission type")
    Origin: Series[str] = pa.Field(description="Market origin")
    Options: Series[str] = pa.Field(description="Trim level")
    Year: Series[int] = pa.Field(ge=1980, le=2030, description="Manufacturing year")
    Engine_Size: Series[float] = pa.Field(gt=0, le=10, description="Engine capacity in liters")
    Mileage: Series[int] = pa.Field(ge=0, description="Distance driven in km")
    Negotiable: Series[bool] = pa.Field(description="Price negotiable flag")
    Price: Series[int] = pa.Field(ge=0, description="Selling price in SAR")

    @pa.check("Origin", name="validate_origin_warning")
    def validate_origin(cls, series: Series[str]) -> Series[bool]:
        """Warn if origin is unusual."""
        valid_origins = ['Saudi', 'Gulf Arabic', 'Other', 'American Specs', 'European Specs']
        return series.isin(valid_origins)

    class Config:
        strict = 'filter' # Drop columns not in schema
        coerce = True # Attempt to coerce types

class DataValidator:
    """Validate data quality and schema compliance using pandera."""
    
    def __init__(self):
        """Initialize DataValidator."""
        self.logger = logger
        self.validation_results = {}
        
    def validate_all(self, df: pd.DataFrame) -> Dict[str, any]:
        """
        Run all validation checks.
        
        Args:
            df: DataFrame to validate
            
        Returns:
            Complete validation results
        """
        self.logger.info("Validating data schema with pandera...")
        
        results = {
            'valid_rows': 0,
            'invalid_rows': 0,
            'errors': [],
            'warnings': [],
            'quality': {
                'total_rows': len(df),
                'missing_values': {},
                'duplicates': 0,
                'outliers': {}
            },
            'statistics': {}
        }
        
        try:
            # Validate Schema
            validated_df = CarDataSchema.validate(df, lazy=True)
            results['valid_rows'] = len(validated_df)
            self.logger.info(f"Schema validation passed for {len(validated_df)} rows")
            
            # Basic Quality Checks (manual for now, can be extended)
            # Check duplicates
            duplicates = df.duplicated().sum()
            results['quality']['duplicates'] = int(duplicates)
            if duplicates > 0:
                results['warnings'].append(f"Found {duplicates} duplicate rows")

            # Check for zero prices
            zero_prices = (df['Price'] == 0).sum()
            if zero_prices > 0:
                results['warnings'].append(f"Found {zero_prices} rows with Price = 0")

            # Statistical Summary
            numerical_cols = ['Year', 'Engine_Size', 'Mileage', 'Price']
            for col in numerical_cols:
                if col in df.columns:
                    results['statistics'][col] = {
                        'mean': float(df[col].mean()),
                        'median': float(df[col].median()),
                        'min': float(df[col].min()),
                        'max': float(df[col].max())
                    }

        except pa.errors.SchemaErrors as err:
            results['invalid_rows'] = len(err.failure_cases)
            results['errors'].append(str(err.failure_cases.head(10).to_dict()))
            self.logger.error(f"Schema validation failed: {err}")
        except Exception as e:
            results['errors'].append(f"Validation error: {str(e)}")
            self.logger.error(f"Validation error: {e}")
            
        self.validation_results = results
        return results

    def get_validation_report(self) -> Dict[str, any]:
        return self.validation_results
