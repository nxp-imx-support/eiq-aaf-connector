from unittest.mock import Mock

from src.eiq_aaf_connector.semantic_caching.cache import Cache


class TestCache:
    """Test Cache class"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.mock_vector_db = Mock()
        self.mock_embedding_engine = Mock()
        self.mock_eviction_policy = Mock()
        
        self.cache = Cache(
            vector_db=self.mock_vector_db,
            embedding_engine=self.mock_embedding_engine,
            eviction_policy=self.mock_eviction_policy
        )
    
    def test_initialization(self):
        """Test cache initialization"""
        assert self.cache.vector_db == self.mock_vector_db
        assert self.cache.embedding_engine == self.mock_embedding_engine
        assert self.cache.eviction_policy == self.mock_eviction_policy
    
    def test_add_without_eviction(self):
        """Test adding entry when eviction is not needed"""
        self.mock_eviction_policy.ready_to_evict.return_value = False
        self.mock_embedding_engine.get_embedding.return_value = [0.1, 0.2, 0.3]
        self.mock_vector_db.add.return_value = 42
        
        result = self.cache.add("test prompt", "test response", "test_model")
        
        self.mock_eviction_policy.ready_to_evict.assert_called_once_with(self.cache)
        self.mock_eviction_policy.evict.assert_not_called()
        self.mock_embedding_engine.get_embedding.assert_called_once_with("test prompt")
        self.mock_vector_db.add.assert_called_once_with(
            [0.1, 0.2, 0.3], "test prompt", "test response", "test_model"
        )
        assert result == 42
    
    def test_add_with_eviction(self):
        """Test adding entry when eviction is needed"""
        self.mock_eviction_policy.ready_to_evict.return_value = True
        self.mock_embedding_engine.get_embedding.return_value = [0.5, 0.6]
        self.mock_vector_db.add.return_value = 100
        
        result = self.cache.add("prompt", "response", "model")
        
        self.mock_eviction_policy.ready_to_evict.assert_called_once_with(self.cache)
        self.mock_eviction_policy.evict.assert_called_once_with(self.cache)
        self.mock_embedding_engine.get_embedding.assert_called_once_with("prompt")
        self.mock_vector_db.add.assert_called_once_with(
            [0.5, 0.6], "prompt", "response", "model"
        )
        assert result == 100

    def test_get_entry(self):
        """Test getting a specific cache entry by ID"""
        expected_entry = {
            "id": 42,
            "prompt": "test prompt",
            "response": {"content": "test response"},
            "model_name": "test_model"
        }
        self.mock_vector_db.get_entry.return_value = expected_entry
        
        result = self.cache.get_entry(42, with_embedding=False)
        
        self.mock_vector_db.get_entry.assert_called_once_with(42, False)
        assert result == expected_entry

    def test_get_entry_with_embedding(self):
        """Test getting entry with embedding vector"""
        expected_entry = {
            "id": 42,
            "prompt": "test prompt",
            "response": {"content": "test response"},
            "model_name": "test_model",
            "embedding": [0.1, 0.2, 0.3]
        }
        self.mock_vector_db.get_entry.return_value = expected_entry
        
        result = self.cache.get_entry(42, with_embedding=True)
        
        self.mock_vector_db.get_entry.assert_called_once_with(42, True)
        assert result == expected_entry
        assert "embedding" in result

    def test_list_entries_with_pagination(self):
        """Test listing entries with offset and limit"""
        expected_entries = [
            {"id": 0, "prompt": "p1", "response": {}, "model_name": "m"},
            {"id": 1, "prompt": "p2", "response": {}, "model_name": "m"}
        ]
        self.mock_vector_db.list_entries.return_value = expected_entries
        
        result = self.cache.list_entries(offset=10, max_entries=20, model_name="test_model")
        
        self.mock_vector_db.list_entries.assert_called_once_with(10, 20, "test_model", False)
        assert result == expected_entries
    
    def test_list_entries_with_model_filter(self):
        """Test listing entries filtered by model name"""
        expected_entries = [
            {"id": 0, "prompt": "p1", "response": {}, "model_name": "model_a"}
        ]
        self.mock_vector_db.list_entries.return_value = expected_entries
        
        result = self.cache.list_entries(offset=0, max_entries=100, model_name="model_a", with_embedding=True)
        
        self.mock_vector_db.list_entries.assert_called_once_with(0, 100, "model_a", True)
        assert result == expected_entries
    
    def test_add_empty_prompt(self):
        """Test adding entry with empty prompt"""
        self.mock_eviction_policy.ready_to_evict.return_value = False
        self.mock_embedding_engine.get_embedding.return_value = [0.0]
        self.mock_vector_db.add.return_value = 1
        
        result = self.cache.add("", "response", "model")
        
        self.mock_embedding_engine.get_embedding.assert_called_once_with("")
        assert result == 1
    
    def test_remove(self):
        """Test removing entry from cache"""
        self.mock_vector_db.remove.return_value = 42
        
        result = self.cache.remove(42)
        
        self.mock_vector_db.remove.assert_called_once_with(42)
        assert result == 42
    
    def test_remove_nonexistent(self):
        """Test removing nonexistent entry"""
        self.mock_vector_db.remove.return_value = None
        
        result = self.cache.remove(999)
        
        self.mock_vector_db.remove.assert_called_once_with(999)
        assert result is None
    
    def test_flush(self):
        """Test flushing all cache entries"""
        self.cache.flush()
        
        self.mock_vector_db.reset.assert_called_once()
    
    def test_is_empty_true(self):
        """Test is_empty when cache is empty"""
        self.mock_vector_db.is_empty.return_value = True
        
        result = self.cache.is_empty()
        
        self.mock_vector_db.is_empty.assert_called_once()
        assert result is True
    
    def test_is_empty_false(self):
        """Test is_empty when cache has entries"""
        self.mock_vector_db.is_empty.return_value = False
        
        result = self.cache.is_empty()
        
        self.mock_vector_db.is_empty.assert_called_once()
        assert result is False
    
    def test_size(self):
        """Test getting cache size"""
        self.mock_vector_db.size.return_value = 42
        
        result = self.cache.size()
        
        self.mock_vector_db.size.assert_called_once()
        assert result == 42
    
    def test_size_empty(self):
        """Test getting size of empty cache"""
        self.mock_vector_db.size.return_value = 0
        
        result = self.cache.size()
        
        assert result == 0
