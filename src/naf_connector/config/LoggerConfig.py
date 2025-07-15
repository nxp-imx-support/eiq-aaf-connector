import logging
import json
from pathlib import Path

class LoggerConfig:
    """Logging configuration"""
    
    _initialized = False
    
    @classmethod
    def initialize(cls):
        """Initialize logging from server config"""
        if cls._initialized:
            return
            
        # Initialize with INFO level. The main app will override with the
        # value from the server config file. This avoids circular imports.
        log_level = "INFO"
        
        # Simple console logging setup
        logging.basicConfig(
            level=getattr(logging, log_level.upper()),
            format='[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        
        cls._initialized = True
        logging.getLogger(__name__).info(f"Logging initialized with level: {log_level}")
    
    
    @classmethod
    def set_level(cls, level: str):
        """Set log level at runtime"""
        logging.getLogger().setLevel(getattr(logging, level.upper()))
        logging.info(f"Log level changed to: {level}")

# Convenience function
def get_logger(name: str = ""):
    """Get a logger instance"""
    LoggerConfig.initialize()
    return logging.getLogger(name)