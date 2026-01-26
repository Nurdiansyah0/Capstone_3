"""Configuration management for the project."""

import os
from pathlib import Path
from typing import Any, Dict

import yaml


class Config:
    """Configuration manager for loading and accessing config values."""
    
    def __init__(self, config_path: str = None):
        """
        Initialize configuration.
        
        Args:
            config_path: Path to config YAML file. If None, uses default path.
        """
        if config_path is None:
            # Get project root directory
            self.project_root = Path(__file__).parent.parent.parent
            config_path = self.project_root / "configs" / "config.yaml"
        else:
            config_path = Path(config_path)
            self.project_root = config_path.parent.parent
            
        self.config_path = config_path
        self._config = self._load_config()
        
    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        if not self.config_path.exists():
            raise FileNotFoundError(f"Config file not found: {self.config_path}")
            
        with open(self.config_path, 'r') as f:
            config = yaml.safe_load(f)
            
        # Resolve relative paths
        config = self._resolve_paths(config)
        return config
    
    def _resolve_paths(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """Resolve relative paths in config to absolute paths."""
        if 'data' in config:
            for key, value in config['data'].items():
                if isinstance(value, str) and not os.path.isabs(value):
                    config['data'][key] = str(self.project_root / value)
                    
        if 'model_registry' in config:
            for key, value in config['model_registry'].items():
                if isinstance(value, str) and not os.path.isabs(value):
                    config['model_registry'][key] = str(self.project_root / value)
                    
        if 'logging' in config and 'log_file' in config['logging']:
            log_file = config['logging']['log_file']
            if not os.path.isabs(log_file):
                config['logging']['log_file'] = str(self.project_root / log_file)
                
        return config
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value by key using dot notation.
        
        Args:
            key: Configuration key (e.g., 'data.raw_data_path')
            default: Default value if key not found
            
        Returns:
            Configuration value
        """
        keys = key.split('.')
        value = self._config
        
        for k in keys:
            if isinstance(value, dict):
                value = value.get(k)
                if value is None:
                    return default
            else:
                return default
                
        return value
    
    def get_all(self) -> Dict[str, Any]:
        """Get all configuration values."""
        return self._config.copy()
    
    @property
    def project_name(self) -> str:
        """Get project name."""
        return self.get('project.name', 'Saudi Used Cars Price Prediction')
    
    @property
    def random_seed(self) -> int:
        """Get random seed."""
        return self.get('project.random_seed', 42)
    
    @property
    def raw_data_path(self) -> str:
        """Get raw data path."""
        return self.get('data.raw_data_path')
    
    @property
    def processed_data_path(self) -> str:
        """Get processed data path."""
        return self.get('data.processed_data_path')
    
    @property
    def model_artifacts_path(self) -> str:
        """Get model artifacts path."""
        return self.get('model_registry.artifacts_path')


# Global config instance
_config_instance = None


def get_config(config_path: str = None) -> Config:
    """
    Get global configuration instance.
    
    Args:
        config_path: Path to config file. Only used on first call.
        
    Returns:
        Config instance
    """
    global _config_instance
    
    if _config_instance is None:
        _config_instance = Config(config_path)
        
    return _config_instance
