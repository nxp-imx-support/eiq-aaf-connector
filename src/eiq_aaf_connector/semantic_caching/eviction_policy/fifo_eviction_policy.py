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
from typing import TYPE_CHECKING, List

from .base_eviction_policy import EvictionPolicy

if TYPE_CHECKING:
    from ..cache import Cache

logger = logging.getLogger(__name__)

class FIFOEvictionPolicy(EvictionPolicy):
    """First-In-First-Out eviction policy."""
    
    def select_eviction_targets(self, cache: "Cache") -> List[int]:
        """Select oldest items for eviction."""
        num_to_evict = int(self.max_size * self.eviction_percentage)
        if num_to_evict == 0:
            return []
        
        # Get all embedding IDs (they're sequential, so lower IDs are older)
        all_ids = []
        for entry in cache.vector_db.entries:
            all_ids.append(entry.embedding_id)
        
        all_ids.sort()
        return all_ids[:num_to_evict]
