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

from abc import ABC, abstractmethod
from typing import Optional, Dict, Any

class CachePolicy(ABC):
    """Abstract base class for cache policies."""
    
    @abstractmethod
    def get(self, prompt: str, model_name: str) -> Optional[Dict[str, Any]]:
        """
        Try to get a cached response for the given prompt.
        
        Args:
            prompt: The input prompt.
            model_name: The model name to filter cache entries.
            
        Returns:
            Cached response dictionary if found, None otherwise.
        """
        pass
    
    @abstractmethod
    def put(self, prompt: str, response: Dict[str, Any], model_name: str) -> int:
        """
        Store a prompt-response pair in the cache.
        
        Args:
            prompt: The input prompt.
            response: The model's response dictionary.
            model_name: The model name.
            
        Returns:
            The embedding ID of the cached entry.
        """
        pass
