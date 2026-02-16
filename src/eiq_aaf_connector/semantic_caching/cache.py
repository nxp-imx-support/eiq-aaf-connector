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
from typing import Any, Dict, List, Optional, Tuple

from .embedding_engine import EmbeddingEngine
from .embedding_store import VectorDB
from .eviction_policy import EvictionPolicy

logger = logging.getLogger(__name__)

class Cache:
    """Cache class that manages embeddings and their associated responses."""
    
    def __init__(
        self,
        vector_db: VectorDB,
        embedding_engine: EmbeddingEngine,
        eviction_policy: EvictionPolicy
    ):
        """
        Initialize cache with vector database, embedding engine, and eviction policy.
        
        Args:
            vector_db: Vector database for storing embeddings and responses.
            embedding_engine: Engine for generating embeddings from text.
            eviction_policy: Policy for removing items when cache is full.
        """
        self.vector_db = vector_db
        self.embedding_engine = embedding_engine
        self.eviction_policy = eviction_policy
    
    def add(self, prompt: str, response: Dict[str, Any], model_name: str) -> int:
        """
        Compute and add an embedding to the cache.
        
        Args:
            prompt: The prompt to add to the cache.
            response: The response dictionary to associate with the prompt.
            model_name: The model name.
            
        Returns:
            The ID of the newly added embedding.
        """
        # Check if eviction is needed
        if self.eviction_policy.ready_to_evict(self):
            self.eviction_policy.evict(self)
        
        embedding = self.embedding_engine.get_embedding(prompt)
        return self.vector_db.add(embedding, prompt, response, model_name)
    
    def remove(self, embedding_id: int) -> int:
        """
        Remove an embedding from the cache.
        
        Args:
            embedding_id: The ID of the embedding to remove.
            
        Returns:
            The ID of the removed embedding.
        """
        return self.vector_db.remove(embedding_id)
    
    def get_knn(self, prompt: str, k: int, model_name: Optional[str] = None) -> List[Tuple[float, int, Dict[str, Any]]]:
        """
        Get k-nearest neighbors for a given prompt.
        
        Args:
            prompt: The prompt to get the k-nearest neighbors for.
            k: The number of nearest neighbors to retrieve.
            model_name: Optional model name to filter results.
            
        Returns:
            List of tuples containing (similarity_score, embedding_id, response_dict).
        """
        embedding = self.embedding_engine.get_embedding(prompt)
        return self.vector_db.get_knn(embedding, k, model_name)
    
    def flush(self) -> None:
        """Remove all data from the cache."""
        self.vector_db.reset()
    
    def is_empty(self) -> bool:
        """Check if the cache is empty."""
        return self.vector_db.is_empty()
    
    def size(self) -> int:
        """Get the number of embeddings in the cache."""
        return self.vector_db.size()
    
    def size_bytes(self) -> int:
        """Get the approximate size of the cache in bytes."""
        return self.vector_db.size_bytes()

    def get_entry(self, embedding_id: int, with_embedding: bool = False) -> Optional[Dict[str, Any]]:
        """
        Get a specific cache entry by ID.
        
        Args:
            embedding_id: The ID of the entry to retrieve
            with_embedding: If True, include the embedding vector in the response
            
        Returns:
            Dictionary with entry details, or None if not found
        """
        return self.vector_db.get_entry(embedding_id, with_embedding)
    
    def list_entries(
        self, 
        offset: int = 0, 
        max_entries: int = 100, 
        model_name: Optional[str] = None,
        with_embedding: bool = False
    ) -> List[Dict[str, Any]]:
        """
        List cache entries with pagination.
        
        Args:
            offset: Number of entries to skip
            max_entries: Maximum number of entries to return
            model_name: Optional filter by model name
            with_embedding: If True, include embedding vectors in the response
            
        Returns:
            List of entry dictionaries
        """
        return self.vector_db.list_entries(offset, max_entries, model_name, with_embedding)
    
    def save_to_file(self, filepath: str) -> None:
        """
        Save the cache to a JSON file.
        
        Args:
            filepath: Path where the cache will be saved
        """
        self.vector_db.save_to_json(filepath)

    def load_from_file(self, filepath: str, max_allowed_size: int) -> Dict[str, Any]:
        """
        Load the cache from a JSON file with validation.
        
        Args:
            filepath: Path to the cache file
            max_allowed_size: Maximum allowed number of entries
            
        Returns:
            Dictionary with load statistics
        """
        return self.vector_db.load_from_json(filepath, max_allowed_size)
