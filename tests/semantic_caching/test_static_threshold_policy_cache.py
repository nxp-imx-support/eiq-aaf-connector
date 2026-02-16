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


from src.eiq_aaf_connector.semantic_caching.cache_policy.static_threshold_cache_policy import (
    StaticThresholdCachePolicy,
)


class TestStaticThresholdCachePolicy:
    """Test StaticThresholdCachePolicy"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.mock_cache = Mock()
        self.policy = StaticThresholdCachePolicy(
            cache=self.mock_cache,
            threshold=0.85
        )
    
    def test_initialization_default_threshold(self):
        """Test initialization with default threshold"""
        policy = StaticThresholdCachePolicy(cache=self.mock_cache)
        
        assert policy.cache == self.mock_cache
        assert policy.threshold == 0.85
    
    def test_initialization_custom_threshold(self):
        """Test initialization with custom threshold"""
        policy = StaticThresholdCachePolicy(cache=self.mock_cache, threshold=0.95)
        
        assert policy.threshold == 0.95
    
    def test_get_cache_hit_above_threshold(self):
        """Test get returns cached response when similarity is above threshold"""
        self.mock_cache.get_knn.return_value = [
            (0.92, 1, "cached response")
        ]
        
        result = self.policy.get("test prompt", "test_model")
        
        self.mock_cache.get_knn.assert_called_once_with(
            prompt="test prompt",
            k=1,
            model_name="test_model"
        )
        assert result == "cached response"
    
    def test_get_cache_hit_at_threshold(self):
        """Test get returns cached response when similarity equals threshold"""
        self.mock_cache.get_knn.return_value = [
            (0.85, 2, "exact threshold response")
        ]
        
        result = self.policy.get("prompt", "model")
        
        assert result == "exact threshold response"
    
    def test_get_cache_miss_below_threshold(self):
        """Test get returns None when similarity is below threshold"""
        self.mock_cache.get_knn.return_value = [
            (0.75, 3, "low similarity response")
        ]
        
        result = self.policy.get("prompt", "model")
        
        assert result is None
    
    def test_get_cache_miss_no_entries(self):
        """Test get returns None when no cache entries found"""
        self.mock_cache.get_knn.return_value = []
        
        result = self.policy.get("prompt", "model")
        
        assert result is None
    
    def test_get_with_high_threshold(self):
        """Test get with very high threshold"""
        policy = StaticThresholdCachePolicy(cache=self.mock_cache, threshold=0.99)
        self.mock_cache.get_knn.return_value = [(0.95, 1, "response")]
        
        result = policy.get("prompt", "model")
        
        assert result is None  # 0.95 < 0.99
    
    def test_get_with_low_threshold(self):
        """Test get with very low threshold"""
        policy = StaticThresholdCachePolicy(cache=self.mock_cache, threshold=0.5)
        self.mock_cache.get_knn.return_value = [(0.6, 1, "response")]
        
        result = policy.get("prompt", "model")
        
        assert result == "response"  # 0.6 >= 0.5
    
    def test_put_empty_strings(self):
        """Test putting entry with empty strings"""
        self.mock_cache.add.return_value = 1
        
        result = self.policy.put("", {}, "")
        
        self.mock_cache.add.assert_called_once_with(
            prompt="",
            response={},
            model_name=""
        )
        assert result == 1
    
    def test_get_multiple_similar_entries(self):
        """Test get when multiple entries exist (should use first/best)"""
        # get_knn with k=1 should only return the best match
        self.mock_cache.get_knn.return_value = [
            (0.95, 1, "best response")
        ]
        
        result = self.policy.get("prompt", "model")
        
        assert result == "best response"
        # Verify k=1 was used
        call_args = self.mock_cache.get_knn.call_args
        assert call_args.kwargs['k'] == 1
