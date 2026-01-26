"""Pydantic schemas for API request/response validation."""

from typing import Optional

from pydantic import BaseModel, Field


class CarInput(BaseModel):
    """Input schema for car price prediction."""
    
    Type: str = Field(..., description="Car model type", example="Corolla")
    Region: str = Field(..., description="Region in Saudi Arabia", example="Riyadh")
    Make: str = Field(..., description="Car manufacturer", example="Toyota")
    Gear_Type: str = Field(..., description="Transmission type", example="Automatic")
    Origin: str = Field(..., description="Market origin", example="Saudi")
    Options: str = Field(..., description="Trim level", example="Full")
    Year: int = Field(..., ge=1980, le=2030, description="Manufacturing year", example=2018)
    Engine_Size: float = Field(..., gt=0, le=10, description="Engine capacity in liters", example=1.8)
    Mileage: int = Field(..., ge=0, description="Distance driven in km", example=50000)
    Negotiable: bool = Field(default=False, description="Price negotiable flag")
    
    class Config:
        """Pydantic config."""
        schema_extra = {
            "example": {
                "Type": "Corolla",
                "Region": "Riyadh",
                "Make": "Toyota",
                "Gear_Type": "Automatic",
                "Origin": "Saudi",
                "Options": "Full",
                "Year": 2018,
                "Engine_Size": 1.8,
                "Mileage": 50000,
                "Negotiable": False
            }
        }


class PredictionResponse(BaseModel):
    """Response schema for price prediction."""
    
    predicted_price: float = Field(..., description="Predicted price in SAR")
    confidence_lower: float = Field(..., description="Lower bound of confidence interval")
    confidence_upper: float = Field(..., description="Upper bound of confidence interval")
    model_name: Optional[str] = Field(None, description="Name of the model used")
    
    class Config:
        """Pydantic config."""
        schema_extra = {
            "example": {
                "predicted_price": 55000.0,
                "confidence_lower": 49500.0,
                "confidence_upper": 60500.0,
                "model_name": "lightgbm"
            }
        }


class HealthResponse(BaseModel):
    """Health check response."""
    
    status: str = Field(..., description="Service status")
    model_loaded: bool = Field(..., description="Whether model is loaded")
    version: str = Field(..., description="API version")


class ErrorResponse(BaseModel):
    """Error response schema."""
    
    error: str = Field(..., description="Error message")
    detail: Optional[str] = Field(None, description="Detailed error information")
