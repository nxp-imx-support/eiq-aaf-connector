import sys
import json
from pathlib import Path
from typing import Optional
from .LoggerConfig import get_logger
from ..models.models import ServerConfig, LlmConfig
from pydantic import ValidationError

logger = get_logger(__name__)

SERVER_CONFIG_PATH = "config/server_config.json"

class ConfigManager:
    """Centralized configuration manager"""
    
    _instance = None
    _config: Optional[ServerConfig] = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        if self._config is None:
            self._load_config()
    
    def _load_config(self):
        """Load configuration from server_config.json"""
        config_path = Path(SERVER_CONFIG_PATH)
        
        try:
            with open(config_path, 'r') as config_file:
                json_data = config_file.read()
                self._config = ServerConfig.model_validate_json(json_data)
        except FileNotFoundError:
            print(f"ERROR: File not found at {config_path}")
        except ValidationError as e:
            print(e)
    
    def get_server_config(self) -> ServerConfig:
        if self._config is None:
            raise RuntimeError("Configuration not loaded")
        return self._config

def get_config_manager() -> ConfigManager:
    """Get configuration manager instance"""
    try:
        return ConfigManager()
    except Exception as e:
        logger.critical(f"Failed to initialize configuration: {e}")
        logger.critical("Server cannot start without valid configuration. Exiting.")
        sys.exit(1)

# Global configuration instance
config_manager = get_config_manager()