from typing import Any, Dict, List, Optional, Union
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings

class ProjectSettings(BaseSettings):
    name: str = "saudi-used-cars"
    version: str = "2.1.0"
    random_seed: int = 42

class LoggingSettings(BaseSettings):
    level: str = "INFO"
    log_file: Optional[str] = "logs/app.log"

class ApiSettings(BaseSettings):
    host: str = "0.0.0.0"
    port: int = 8000
    reload: bool = True
    cors_origins: List[str] = ["*"]

class DataSettings(BaseSettings):
    raw_data_path: str = "data/raw/data_saudi_used_cars.csv"
    processed_data_path: str = "data/processed/"
    train_data_path: str = "data/processed/train.csv"
    test_data_path: str = "data/processed/test.csv"

class FeatureSettings(BaseSettings):
    numerical_features: List[str] = ["Car_Age", "Mileage", "Engine_Size"]
    categorical_features: List[str] = ["Make", "Type", "Gear_Type", "Origin", "Options", "Region"]
    target: str = "Price"
    create_interactions: bool = True
    # Tuple[str, str] support via list of lists/tuples in pydantic can vary, simple list of list is safer for settings
    interaction_features: List[List[str]] = [["Car_Age", "Mileage"], ["Engine_Size", "Car_Age"]]

class ModelParams(BaseSettings):
    # Base parameters applicable generally, specific model logic handles subset usage
    n_estimators: int = 200
    max_depth: int = 10
    learning_rate: float = 0.05
    random_state: int = 42
    n_jobs: int = -1
    
    # Model specific overrides
    catboost_iterations: int = 500
    lightgbm_num_leaves: int = 31

class Settings(BaseSettings):
    project: ProjectSettings = ProjectSettings()
    logging: LoggingSettings = LoggingSettings()
    api: ApiSettings = ApiSettings()
    data: DataSettings = DataSettings()
    features: FeatureSettings = FeatureSettings()
    model_config_params: ModelParams = ModelParams()
    
    # MLflow / MLOps settings
    mlflow_tracking_uri: str = "sqlite:///mlflow.db"
    experiment_name: str = "saudi_cars_price_prediction"
    
    artifacts_path: str = "models/"

    class Config:
        protected_namespaces = ('settings_',)
        env_file = ".env"
        env_nested_delimiter = "__"

settings = Settings()

def get_config() -> Settings:
    return settings
