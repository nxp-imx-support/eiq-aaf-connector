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

import logging
from typing import Any, Dict, Optional

from ..cache import Cache
from .base_cache_policy import CachePolicy

logger = logging.getLogger(__name__)

class StaticThresholdCachePolicy(CachePolicy):
    """Cache policy that uses a static similarity threshold to determine cache hits."""
    
    def __init__(self, cache: Cache, threshold: float = 0.85):
        """
        Initialize static threshold cache policy.
        
        Args:
            cache: The cache instance to use.
            threshold: The similarity threshold for cache hits (0.0-1.0).
        """
        self.cache = cache
        self.threshold = threshold
    
    def get(self, prompt: str, model_name: str) -> Optional[Dict[str, Any]]:
        """
        Try to get a cached response for the given prompt.
        
        Args:
            prompt: The input prompt.
            model_name: The model name to filter cache entries.
            
        Returns:
            Cached response dictionary if found, None otherwise.
        """
        knn = self.cache.get_knn(prompt=prompt, k=1, model_name=model_name)
        
        if not knn:
            logger.debug(f"Cache miss: No entries found for model {model_name}")
            return None
        
        similarity_score, embedding_id, response_dict = knn[0]
        
        if similarity_score >= self.threshold:
            logger.info(
                f"Cache hit: similarity={similarity_score:.4f}, "
                f"threshold={self.threshold}"
            )
            return response_dict
        
        logger.debug(
            f"Cache miss: similarity={similarity_score:.4f} < "
            f"threshold={self.threshold}"
        )
        return None
    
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
        return self.cache.add(prompt=prompt, response=response, model_name=model_name)
