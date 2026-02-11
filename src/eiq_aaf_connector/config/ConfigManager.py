# Copyright 2025-2026 NXP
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
from pathlib import Path
from typing import Optional

from pydantic import ValidationError

from ..models.models import ServerConfig
from .LoggerConfig import get_logger

logger = get_logger(__name__)

custom_config_path: str | None = None

def _get_default_config_path() -> str:
    """Get the default configuration path with fallback logic"""
    default_path = "config/server_config.json"
    if Path(default_path).exists():
        return default_path
    return "/usr/share/eiq/aaf_connector/server_config.json"


class ConfigManager:
    """Centralized configuration manager"""

    _instance = None
    _config: Optional[ServerConfig] = None
    _config_path: Optional[str] = None

    def __new__(cls, config_path: Optional[str] = None):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, config_path: Optional[str] = None):
        # Only load config if not already loaded or if a different config path is provided
        if self._config is None or (config_path is not None and config_path != self._config_path):
            self._load_config(config_path)

    def _load_config(self, config_path: Optional[str] = None):
        """Load configuration from server_config.json or custom path"""
        if config_path:
            final_config_path = Path(config_path)
            self._config_path = config_path
        else:
            final_config_path = Path(_get_default_config_path())
            self._config_path = str(final_config_path)

        try:
            with open(final_config_path, 'r') as config_file:
                json_data = config_file.read()
                self._config = ServerConfig.model_validate_json(json_data)

        except FileNotFoundError:
            print(f"ERROR: File not found at {final_config_path}")
        except ValidationError as e:
            print(e)

    def get_server_config(self) -> ServerConfig:
        if self._config is None:
            raise RuntimeError("Configuration not loaded")
        return self._config

def get_config_manager() -> ConfigManager:
    """Get configuration manager instance"""
    try:
        return ConfigManager(custom_config_path)
    except Exception as e:
        logger.critical(f"Failed to initialize configuration: {e}")
        logger.critical("Server cannot start without valid configuration. Exiting.")
        sys.exit(1)

def set_config_path(config_path: str | None):
    """Set the custom config path before initializing the app"""
    global custom_config_path
    custom_config_path = config_path
