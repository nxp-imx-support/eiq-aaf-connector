# Copyright 2025 NXP
#
# NXP Confidential and Proprietary. This software is owned or controlled by NXP
# and may only be used strictly in accordance with the applicable license terms.
# By expressly accepting such terms or by downloading, installing, activating
# and/or otherwise using the software, you are agreeing that you have read, and
# that you agree to comply with and are bound by, such license terms.
# If you do not agree to be bound by the applicable license terms, then you may
# not retain, install, activate or otherwise use the software.
#

import sys
import json
from pathlib import Path
from typing import Optional
from .LoggerConfig import get_logger
from ..models.models import ServerConfig, LlmConfig
from pydantic import ValidationError

logger = get_logger(__name__)

SERVER_CONFIG_PATH = "config/server_config.json"

if not Path(SERVER_CONFIG_PATH).exists():
    SERVER_CONFIG_PATH = "/usr/share/eiq/aaf_connector/server_config.json"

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
