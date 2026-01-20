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
from typing import TYPE_CHECKING, List
import logging

if TYPE_CHECKING:
    from ..cache import Cache

logger = logging.getLogger(__name__)

class EvictionPolicy(ABC):
    """Abstract base class for cache eviction policies."""
    
    def __init__(self, max_size: int, max_size_percentage_trigger: float = 0.95, eviction_percentage: float = 0.1):
        """
        Initialize the eviction policy.
        
        Args:
            max_size: The absolute maximum number of items the cache can hold.
            max_size_percentage_trigger: The percentage of max_size that triggers eviction.
            eviction_percentage: The percentage of max_size to evict.
        """
        if not (0 < max_size_percentage_trigger <= 1.0):
            max_size_percentage_trigger = 0.95
            logger.warning("max_size_percentage_trigger must be in (0,1]. Setting to 0.95.")
        if not (0 < eviction_percentage <= 1.0):
            eviction_percentage = 0.1
            logger.warning("Eviction percentage must be in (0,1]. Setting to 0.1.")
        
        self.max_size = max_size
        self.max_size_percentage_trigger = max_size_percentage_trigger
        self.eviction_percentage = eviction_percentage
    
    def ready_to_evict(self, cache: "Cache") -> bool:
        """
        Determine if the cache has breached its max_size_percentage_trigger.
        
        Args:
            cache: The cache instance to check.
            
        Returns:
            True if eviction should be triggered, False otherwise.
        """
        current_size = cache.size()
        max_size_percentage_trigger_threshold = int(self.max_size * self.max_size_percentage_trigger)
        return current_size >= max_size_percentage_trigger_threshold
    
    @abstractmethod
    def select_eviction_targets(self, cache: "Cache") -> List[int]:
        """
        Select which items to evict from the cache.
        
        Args:
            cache: The cache instance.
            
        Returns:
            A list of embedding_ids to be evicted.
        """
        pass
    
    def evict(self, cache: "Cache") -> int:
        """
        Perform eviction on the cache.
        
        Args:
            cache: The cache instance to perform eviction on.
            
        Returns:
            The number of items evicted.
        """
        if not self.ready_to_evict(cache):
            return 0
        
        targets = self.select_eviction_targets(cache)
        
        for target_id in targets:
            cache.remove(target_id)
        
        logger.info(f"Evicted {len(targets)} items from cache. {cache.size()} items remaining.")
        return len(targets)

