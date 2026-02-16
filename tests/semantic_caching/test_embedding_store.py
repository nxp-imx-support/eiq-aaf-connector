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

import json

import numpy as np
import pytest

from src.eiq_aaf_connector.semantic_caching.embedding_store.in_memory_embedding_store import (
    InMemoryVectorDB,
)


class TestInMemoryVectorDB:
    """Test InMemoryVectorDB"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.db = InMemoryVectorDB(similarity_metric="cosine")
    
    def test_add_and_get_entry(self):
        """Test adding entry and retrieving it by ID"""
        embedding = [0.1, 0.2, 0.3]
        response = {"role": "assistant", "content": "Test response"}
        
        entry_id = self.db.add(embedding, "test prompt", response, "test_model")
        
        assert entry_id == 0
        entry = self.db.get_entry(entry_id)
        assert entry is not None
        assert entry["id"] == 0
        assert entry["prompt"] == "test prompt"
        assert entry["response"] == response
        assert entry["model_name"] == "test_model"
        assert "embedding" not in entry  # Default: no embedding
    
    def test_get_entry_with_embedding(self):
        """Test retrieving entry with embedding vector (normalized for cosine similarity)"""
        embedding = [0.5, 0.6, 0.7]
        entry_id = self.db.add(embedding, "prompt", {"content": "response"}, "model")
        
        entry = self.db.get_entry(entry_id, with_embedding=True)
        
        assert entry
        assert "embedding" in entry
        assert len(entry["embedding"]) == 3
        
        # Calculate expected normalized embedding
        original = np.array([0.5, 0.6, 0.7])
        norm = np.linalg.norm(original)
        expected_normalized = original / norm
        
        np.testing.assert_array_almost_equal(
            entry["embedding"], 
            expected_normalized, 
            decimal=5
        )
        
        # Verify it's normalized (length should be 1.0)
        actual_norm = np.linalg.norm(entry["embedding"])
        assert abs(actual_norm - 1.0) < 1e-6
    
    def test_list_entries_with_pagination(self):
        """Test listing entries with offset and limit"""
        # Add 5 entries
        for i in range(5):
            self.db.add([0.1 * i], f"prompt {i}", {"content": f"response {i}"}, "model")
        
        # Get first 2 entries
        entries = self.db.list_entries(offset=0, max_entries=2)
        assert len(entries) == 2
        assert entries[0]["id"] == 0
        assert entries[1]["id"] == 1
        
        # Get next 2 entries
        entries = self.db.list_entries(offset=2, max_entries=2)
        assert len(entries) == 2
        assert entries[0]["id"] == 2
        assert entries[1]["id"] == 3
    
    def test_remove_entry_creates_id_gaps(self):
        """Test that removing entries creates ID gaps (IDs don't reindex)"""
        # Add 5 entries (IDs: 0, 1, 2, 3, 4)
        for i in range(5):
            self.db.add([0.1 * i], f"prompt {i}", {"content": f"response {i}"}, "model")
        
        # Remove entries 1 and 3
        self.db.remove(1)
        self.db.remove(3)
        
        # List all remaining entries
        entries = self.db.list_entries(offset=0, max_entries=10)
        
        assert len(entries) == 3
        assert entries[0]["id"] == 0
        assert entries[1]["id"] == 2
        assert entries[2]["id"] == 4 
        
        # Verify removed entries don't exist
        assert self.db.get_entry(1) is None
        assert self.db.get_entry(3) is None
    
    def test_list_entries_filter_by_model(self):
        """Test filtering entries by model name"""
        self.db.add([0.1], "prompt 1", {"content": "response 1"}, "model_a")
        self.db.add([0.2], "prompt 2", {"content": "response 2"}, "model_b")
        self.db.add([0.3], "prompt 3", {"content": "response 3"}, "model_a")
        
        # Filter by model_a
        entries = self.db.list_entries(offset=0, max_entries=10, model_name="model_a")
        
        assert len(entries) == 2
        assert all(e["model_name"] == "model_a" for e in entries)
    
    def test_get_knn_with_cosine_similarity(self):
        """Test k-nearest neighbors with cosine similarity"""
        # Add normalized embeddings
        self.db.add([1.0, 0.0], "prompt 1", {"content": "response 1"}, "model")
        self.db.add([0.0, 1.0], "prompt 2", {"content": "response 2"}, "model")
        self.db.add([0.7, 0.7], "prompt 3", {"content": "response 3"}, "model")
        
        # Query with embedding similar to first entry
        results = self.db.get_knn([0.9, 0.1], k=2, model_name="model")
        
        assert len(results) == 2
        # First result should be most similar (highest cosine similarity)
        assert results[0][1] == 0  # ID of first entry
        assert results[0][0] > results[1][0]  # Higher similarity score

    def test_save_to_json(self, tmp_path):
        """Test saving database to JSON file"""
        # Add some entries
        self.db.add([0.1, 0.2, 0.3], "prompt 1", {"content": "response 1"}, "model_a")
        self.db.add([0.4, 0.5, 0.6], "prompt 2", {"content": "response 2"}, "model_b")
        
        # Save to file
        filepath = tmp_path / "test_cache.json"
        self.db.save_to_json(str(filepath))
        
        # Verify file exists
        assert filepath.exists()
        
        # Load and verify JSON structure
        import json
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        assert data["db_type"] == "in_memory"
        assert data["version"] == "1.0"
        assert data["similarity_metric"] == "cosine"
        assert data["n_entries"] == 2
        assert data["next_id"] == 2
        assert len(data["entries"]) == 2
        
        # Verify first entry
        entry1 = data["entries"][0]
        assert entry1["embedding_id"] == 0
        assert entry1["prompt"] == "prompt 1"
        assert entry1["response"] == {"content": "response 1"}
        assert entry1["model_name"] == "model_a"
        assert isinstance(entry1["embedding"], list)
        assert len(entry1["embedding"]) == 3

    def test_load_from_json_success(self, tmp_path):
        """Test loading database from valid JSON file"""
        # Create a valid JSON file
        filepath = tmp_path / "test_cache.json"
        data = {
            "db_type": "in_memory",
            "version": "1.0",
            "similarity_metric": "cosine",
            "next_id": 2,
            "n_entries": 2,
            "entries": [
                {
                    "embedding_id": 0,
                    "embedding": [0.1, 0.2, 0.3],
                    "prompt": "test prompt 1",
                    "response": {"role": "assistant", "content": "response 1"},
                    "model_name": "model_a"
                },
                {
                    "embedding_id": 1,
                    "embedding": [0.4, 0.5, 0.6],
                    "prompt": "test prompt 2",
                    "response": {"role": "assistant", "content": "response 2"},
                    "model_name": "model_b"
                }
            ]
        }
        
        import json
        with open(filepath, 'w') as f:
            json.dump(data, f)

        # Verify db is initially empty
        assert self.db.size() == 0
        
        # Load from file
        stats = self.db.load_from_json(str(filepath), max_allowed_size=1000)
        
        # Verify stats
        assert stats["loaded_entries"] == 2
        assert stats["previous_entries"] == 0
        assert stats["similarity_metric"] == "cosine"
        assert stats["db_type"] == "in_memory"
        
        # Verify database state
        assert self.db.size() == 2
        assert self.db.next_id == 2
        
        # Verify entries
        entry0 = self.db.get_entry(0)
        assert entry0
        assert entry0["prompt"] == "test prompt 1"
        assert entry0["model_name"] == "model_a"
        
        entry1 = self.db.get_entry(1)
        assert entry1
        assert entry1["prompt"] == "test prompt 2"
        assert entry1["model_name"] == "model_b"

    def test_load_from_json_file_not_found(self):
        """Test loading from non-existent file raises FileNotFoundError"""
        with pytest.raises(FileNotFoundError, match="Cache file not found"):
            self.db.load_from_json("/nonexistent/path/cache.json", max_allowed_size=1000)

    def test_load_from_json_invalid_json(self, tmp_path):
        """Test loading from invalid JSON file raises ValueError"""
        filepath = tmp_path / "invalid.json"
        with open(filepath, 'w') as f:
            f.write("not valid json{")
        
        with pytest.raises(ValueError, match="Invalid JSON format"):
            self.db.load_from_json(str(filepath), max_allowed_size=1000)

    def test_load_from_json_missing_required_keys(self, tmp_path):
        """Test loading from JSON with missing keys raises ValueError"""
        filepath = tmp_path / "incomplete.json"
        data = {
            "version": "1.0",
            "entries": []
            # Missing: db_type, similarity_metric, next_id, n_entries
        }
        
        import json
        with open(filepath, 'w') as f:
            json.dump(data, f)
        
        with pytest.raises(ValueError, match="missing keys"):
            self.db.load_from_json(str(filepath), max_allowed_size=1000)

    def test_load_from_json_db_type_mismatch(self, tmp_path):
        """Test loading from different database type raises ValueError"""
        filepath = tmp_path / "chromadb_cache.json"
        data = {
            "db_type": "chromadb",  # Different from in_memory
            "version": "1.0",
            "similarity_metric": "cosine",
            "next_id": 0,
            "n_entries": 0,
            "entries": []
        }
        
        import json
        with open(filepath, 'w') as f:
            json.dump(data, f)
        
        with pytest.raises(ValueError, match="Database type mismatch"):
            self.db.load_from_json(str(filepath), max_allowed_size=1000)

    def test_load_from_json_similarity_metric_mismatch(self, tmp_path):
        """Test loading with different similarity metric raises ValueError"""
        filepath = tmp_path / "euclidean_cache.json"
        data = {
            "db_type": "in_memory",
            "version": "1.0",
            "similarity_metric": "euclidean",  # Different from cosine
            "next_id": 0,
            "n_entries": 0,
            "entries": []
        }
        
        import json
        with open(filepath, 'w') as f:
            json.dump(data, f)
        
        with pytest.raises(ValueError, match="Similarity metric mismatch"):
            self.db.load_from_json(str(filepath), max_allowed_size=1000)

    def test_load_from_json_exceeds_max_size(self, tmp_path):
        """Test loading file with too many entries raises ValueError"""
        filepath = tmp_path / "large_cache.json"
        
        # Create file with 100 entries
        entries = []
        for i in range(100):
            entries.append({
                "embedding_id": i,
                "embedding": [0.1 * i, 0.2 * i, 0.3 * i],
                "prompt": f"prompt {i}",
                "response": {"content": f"response {i}"},
                "model_name": "model"
            })
        
        data = {
            "db_type": "in_memory",
            "version": "1.0",
            "similarity_metric": "cosine",
            "next_id": 100,
            "n_entries": 100,
            "entries": entries
        }
        
        import json
        with open(filepath, 'w') as f:
            json.dump(data, f)
        
        # Try to load with max_allowed_size=50
        with pytest.raises(ValueError, match="exceeds the current max_cache_size"):
            self.db.load_from_json(str(filepath), max_allowed_size=50)
