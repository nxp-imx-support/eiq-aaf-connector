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
from typing import List, Tuple, Dict, Any, Optional
import numpy as np
from dataclasses import dataclass

@dataclass
class CacheEntry:
    """Represents a cached entry with embedding and response."""
    embedding_id: int
    embedding: np.ndarray
    prompt: str
    response: Dict[str, Any]
    model_name: str

class VectorDB(ABC):
    """Abstract base class for vector databases."""
    
    @abstractmethod
    def add(self, embedding: List[float], prompt: str, response: Dict[str, Any], model_name: str) -> int:
        """Add an embedding with its associated data to the database."""
        pass
    
    @abstractmethod
    def remove(self, embedding_id: int) -> int:
        """Remove an embedding from the database."""
        pass
    
    @abstractmethod
    def get_knn(self, embedding: List[float], k: int, model_name: str = None) -> List[Tuple[float, int, Dict[str, Any]]]:
        """Get k-nearest neighbors, returning (similarity, id, response)."""
        pass
    
    @abstractmethod
    def reset(self) -> None:
        """Reset the database to an empty state."""
        pass
    
    @abstractmethod
    def is_empty(self) -> bool:
        """Check if the database is empty."""
        pass
    
    @abstractmethod
    def size(self) -> int:
        """Get the number of embeddings in the database."""
        pass

    @abstractmethod
    def size_bytes(self) -> int:
        """Get the approximate size of the database in bytes."""
        pass

    @abstractmethod
    def get_entry(
        self, 
        embedding_id: int,
        with_embedding: bool = False
        ) -> Optional[Dict[str, Any]]:
        """
        Get a specific cache entry by ID.
        
        Args:
            embedding_id: The ID of the entry to retrieve
            with_embedding: If True, include the embedding vector in the response
            
        Returns:
            Dictionary with entry details, or None if not found
        """
        pass

    @abstractmethod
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
        pass

    @abstractmethod
    def export_to_dict(self) -> Dict[str, Any]:
        """
        Export the database to a dictionary format.
        
        This provides a framework-agnostic representation that can be
        serialized to JSON or other formats.
        
        Returns:
            Dictionary containing all database data and metadata
        """
        pass

    @abstractmethod
    def import_from_dict(self, data: Dict[str, Any], max_allowed_size: int) -> Dict[str, Any]:
        """
        Import database from a dictionary format.
        
        Args:
            data: Dictionary containing database data
            max_allowed_size: Maximum allowed number of entries
            
        Returns:
            Dictionary with import statistics
            
        Raises:
            ValueError: If validation fails
        """
        pass

    @abstractmethod
    def get_db_type(self) -> str:
        """
        Get the type identifier for this database implementation.
        
        Returns:
            String type of the database
        """
        pass
