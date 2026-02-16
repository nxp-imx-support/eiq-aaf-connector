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

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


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
    
    entries: List[CacheEntry]

    @abstractmethod
    def add(self, embedding: List[float], prompt: str, response: Dict[str, Any], model_name: str) -> int:
        """Add an embedding with its associated data to the database."""
    
    @abstractmethod
    def remove(self, embedding_id: int) -> int:
        """Remove an embedding from the database."""
    
    @abstractmethod
    def get_knn(self, embedding: List[float], k: int, model_name: Optional[str] = None) -> List[Tuple[float, int, Dict[str, Any]]]:
        """Get k-nearest neighbors, returning (similarity, id, response)."""
    
    @abstractmethod
    def reset(self) -> None:
        """Reset the database to an empty state."""
    
    @abstractmethod
    def is_empty(self) -> bool:
        """Check if the database is empty."""
    
    @abstractmethod
    def size(self) -> int:
        """Get the number of embeddings in the database."""

    @abstractmethod
    def size_bytes(self) -> int:
        """Get the approximate size of the database in bytes."""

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

    @abstractmethod
    def export_to_dict(self) -> Dict[str, Any]:
        """
        Export the database to a dictionary format.
        
        This provides a framework-agnostic representation that can be
        serialized to JSON or other formats.
        
        Returns:
            Dictionary containing all database data and metadata
        """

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

    @abstractmethod
    def get_db_type(self) -> str:
        """
        Get the type identifier for this database implementation.
        
        Returns:
            String type of the database
        """
    
    @abstractmethod
    def save_to_json(self, filepath: str) -> None:
        """
        Save the vector database to a JSON file.
        
        Args:
            filepath: Path where the JSON file will be saved
            
        Raises:
            Exception: If saving fails
        """
    
    @abstractmethod
    def load_from_json(self, filepath: str, max_allowed_size: int) -> Dict[str, Any]:
        """
        Load the vector database from a JSON file.
        
        Args:
            filepath: Path to the JSON file
            max_allowed_size: Maximum allowed number of entries
            
        Returns:
            Dictionary with load statistics
            
        Raises:
            FileNotFoundError: If file doesn't exist
            ValueError: If validation fails
            Exception: If loading fails
        """
