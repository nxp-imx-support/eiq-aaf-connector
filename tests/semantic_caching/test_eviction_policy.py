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

from unittest.mock import Mock

import numpy as np

from src.eiq_aaf_connector.semantic_caching.embedding_store.base_embedding_store import CacheEntry
from src.eiq_aaf_connector.semantic_caching.eviction_policy.fifo_eviction_policy import (
    FIFOEvictionPolicy,
)


class TestFIFOEvictionPolicy:
    """Test FIFO eviction policy"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.policy = FIFOEvictionPolicy(
            max_size=10,
            max_size_percentage_trigger=0.8,  # Trigger at 8 entries
            eviction_percentage=0.3  # Evict 3 entries
        )
    
    def test_ready_to_evict_below_threshold(self):
        """Test that eviction is not triggered below threshold"""
        mock_cache = Mock()
        mock_cache.size.return_value = 7  # Below 80% of 10
        
        assert not self.policy.ready_to_evict(mock_cache)
    
    def test_ready_to_evict_at_threshold(self):
        """Test that eviction is triggered at threshold"""
        mock_cache = Mock()
        mock_cache.size.return_value = 8  # At 80% of 10
        
        assert self.policy.ready_to_evict(mock_cache)
    
    def test_select_eviction_targets_fifo_order(self):
        """Test that oldest entries (lowest IDs) are selected for eviction"""
        mock_cache = Mock()
        
        # Create mock entries with IDs: 0, 2, 5, 7, 10, 15, 20, 25
        entries = [
            CacheEntry(0, np.array([0.1]), "p0", {}, "m"),
            CacheEntry(2, np.array([0.2]), "p2", {}, "m"),
            CacheEntry(5, np.array([0.3]), "p5", {}, "m"),
            CacheEntry(7, np.array([0.4]), "p7", {}, "m"),
            CacheEntry(10, np.array([0.5]), "p10", {}, "m"),
            CacheEntry(15, np.array([0.6]), "p15", {}, "m"),
            CacheEntry(20, np.array([0.7]), "p20", {}, "m"),
            CacheEntry(25, np.array([0.8]), "p25", {}, "m"),
        ]
        mock_cache.vector_db.entries = entries
        
        targets = self.policy.select_eviction_targets(mock_cache)
        
        # Should evict 3 oldest entries (30% of 10)
        assert len(targets) == 3
        assert targets == [0, 2, 5]  # Oldest IDs first
    
    def test_evict_removes_selected_entries(self):
        """Test that evict removes the correct entries"""
        mock_cache = Mock()
        mock_cache.size.return_value = 8  # Trigger eviction
        
        entries = [
            CacheEntry(0, np.array([0.1]), "p0", {}, "m"),
            CacheEntry(1, np.array([0.2]), "p1", {}, "m"),
            CacheEntry(2, np.array([0.3]), "p2", {}, "m"),
        ]
        mock_cache.vector_db.entries = entries
        
        num_evicted = self.policy.evict(mock_cache)
        
        assert num_evicted == 3  # 30% of 10
        assert mock_cache.remove.call_count == 3
        # Verify oldest entries were removed
        mock_cache.remove.assert_any_call(0)
        mock_cache.remove.assert_any_call(1)
        mock_cache.remove.assert_any_call(2)
    
    def test_evict_does_nothing_below_threshold(self):
        """Test that evict does nothing when below threshold"""
        mock_cache = Mock()
        mock_cache.size.return_value = 5  # Below threshold
        
        num_evicted = self.policy.evict(mock_cache)
        
        assert num_evicted == 0
        mock_cache.remove.assert_not_called()
