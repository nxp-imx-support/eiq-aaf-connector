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
import logging
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .base_embedding_store import CacheEntry, VectorDB

logger = logging.getLogger(__name__)

class InMemoryVectorDB(VectorDB):
    """Simple in-memory vector database with cosine similarity."""
    
    def __init__(self, similarity_metric: str = "cosine"):
        """
        Initialize in-memory vector database.
        
        Args:
            similarity_metric: The similarity metric to use (cosine, euclidean, dot_product).
        """
        self.similarity_metric = similarity_metric
        self.entries: List[CacheEntry] = []
        self.next_id: int = 0
        self._lock = threading.Lock()
    
    def add(self, embedding: List[float], prompt: str, response: Dict[str, Any], model_name: str) -> int:
        """
        Add an embedding with its associated data to the database.
        
        Args:
            embedding: The embedding vector to add.
            prompt: The original prompt.
            response: The cached response as dictionary.
            model_name: The model name associated with this entry.
            
        Returns:
            The ID of the added embedding.
        """
        with self._lock:
            embedding_array = np.array(embedding, dtype=np.float32)
            
            # Normalize for cosine similarity
            if self.similarity_metric == "cosine":
                norm = np.linalg.norm(embedding_array)
                if norm > 0:
                    embedding_array = embedding_array / norm
            
            entry = CacheEntry(
                embedding_id=self.next_id,
                embedding=embedding_array,
                prompt=prompt,
                response=response,
                model_name=model_name
            )
            self.entries.append(entry)
            embedding_id = self.next_id
            self.next_id += 1
            return embedding_id
    
    def remove(self, embedding_id: int) -> int:
        """
        Remove an embedding from the database.
        
        Args:
            embedding_id: The ID of the embedding to remove.
            
        Returns:
            The ID of the removed embedding.
        """
        with self._lock:
            self.entries = [e for e in self.entries if e.embedding_id != embedding_id]
            return embedding_id
    
    def get_knn(self, embedding: List[float], k: int, model_name: Optional[str] = None) -> List[Tuple[float, int, Dict[str, Any]]]:
        """
        Get k-nearest neighbors for the given embedding.
        
        Args:
            embedding: The query embedding.
            k: The number of neighbors to return.
            model_name: Optional model name to filter results.
            
        Returns:
            List of tuples containing (similarity_score, embedding_id, response_dict).
        """
        with self._lock:
            if not self.entries:
                return []
            
            # Filter by model if specified
            filtered_entries = [
                e for e in self.entries
                if model_name is None or e.model_name == model_name
            ]
            
            if not filtered_entries:
                return []
            
            query_array = np.array(embedding, dtype=np.float32)
            
            # Normalize for cosine similarity
            if self.similarity_metric == "cosine":
                norm = np.linalg.norm(query_array)
                if norm > 0:
                    query_array = query_array / norm
            
            # Calculate similarities
            similarities = []
            for entry in filtered_entries:
                if self.similarity_metric == "cosine":
                    similarity = float(np.dot(query_array, entry.embedding))
                elif self.similarity_metric == "euclidean":
                    similarity = -float(np.linalg.norm(query_array - entry.embedding))
                elif self.similarity_metric == "dot_product":
                    similarity = float(np.dot(query_array, entry.embedding))
                else:
                    similarity = float(np.dot(query_array, entry.embedding))
                
                similarities.append((similarity, entry.embedding_id, entry.response))
            
            # Sort by similarity (descending)
            similarities.sort(reverse=True, key=lambda x: x[0])
            return similarities[:k]
    
    def reset(self) -> None:
        """Reset the database to an empty state."""
        with self._lock:
            self.entries.clear()
            self.next_id = 0
    
    def is_empty(self) -> bool:
        """Check if the database is empty."""
        with self._lock:
            return len(self.entries) == 0
    
    def size(self) -> int:
        """Get the number of embeddings in the database."""
        with self._lock:
            return len(self.entries)
        
    def size_bytes(self) -> int:
        """
        Get the approximate size of the database in bytes.
        
        Calculates the memory footprint of all stored data including:
        - Embedding vectors (numpy arrays)
        - Prompts (strings)
        - Responses (dictionaries)
        - Model names (strings)
        
        Returns:
            Approximate size in bytes
        """
        with self._lock:
            total_bytes = 0
            
            for entry in self.entries:
                # Size of embedding (numpy array)
                total_bytes += entry.embedding.nbytes
                
                # Size of prompt string
                total_bytes += sys.getsizeof(entry.prompt)
                
                # Size of response dict (approximate using JSON serialization)
                total_bytes += sys.getsizeof(json.dumps(entry.response))
                
                # Size of model_name string
                total_bytes += sys.getsizeof(entry.model_name)
                
                # Size of embedding_id (int)
                total_bytes += sys.getsizeof(entry.embedding_id)
            
            return total_bytes
        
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
        with self._lock:
            for entry in self.entries:
                if entry.embedding_id == embedding_id:
                    result = {
                        "id": entry.embedding_id,
                        "model_name": entry.model_name,
                        "prompt": entry.prompt,
                        "response": entry.response
                    }
                    
                    if with_embedding:
                        result["embedding"] = entry.embedding.tolist()
                    
                    return result
            return None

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
        with self._lock:
            # Filter by model if specified
            filtered_entries = [
                e for e in self.entries
                if model_name is None or e.model_name == model_name
            ]
            
            # Apply pagination
            paginated_entries = filtered_entries[offset:offset + max_entries]
            
            # Convert to dict format
            results = []
            for entry in paginated_entries:
                result = {
                    "id": entry.embedding_id,
                    "model_name": entry.model_name,
                    "prompt": entry.prompt,
                    "response": entry.response
                }
                
                if with_embedding:
                    result["embedding"] = entry.embedding.tolist()
                
                results.append(result)
            
            return results
        
    def _entry_to_dict(self, entry: CacheEntry) -> Dict[str, Any]:
        """
        Convert a CacheEntry to a JSON-serializable dictionary.
        
        Args:
            entry: The cache entry to convert
            
        Returns:
            Dictionary representation of the entry
        """
        return {
            "embedding_id": entry.embedding_id,
            "embedding": entry.embedding.tolist(),  # Convert numpy array to list
            "prompt": entry.prompt,
            "response": entry.response,
            "model_name": entry.model_name
        }
    
    def _dict_to_entry(self, data: Dict[str, Any]) -> CacheEntry:
        """
        Convert a dictionary to a CacheEntry object.
        
        Args:
            data: Dictionary representation of an entry
            
        Returns:
            CacheEntry object
            
        Raises:
            ValueError: If data is invalid
        """
        try:
            embedding_array = np.array(data["embedding"], dtype=np.float32)
            
            # Normalize for cosine similarity if needed
            if self.similarity_metric == "cosine":
                norm = np.linalg.norm(embedding_array)
                if norm > 0:
                    embedding_array = embedding_array / norm
            
            return CacheEntry(
                embedding_id=data["embedding_id"],
                embedding=embedding_array,
                prompt=data["prompt"],
                response=data["response"],
                model_name=data["model_name"]
            )
        except KeyError as e:
            raise ValueError(f"Missing required field: {e}")
        except Exception as e:
            raise ValueError(f"Invalid entry data: {e}")
        
    def export_to_dict(self) -> Dict[str, Any]:
        """
        Export the database to a dictionary format.
        
        Returns:
            Dictionary containing all database data and metadata
        """
        with self._lock:
            return {
                "db_type": self.get_db_type(),
                "version": "1.0",
                "similarity_metric": self.similarity_metric,
                "next_id": self.next_id,
                "n_entries": len(self.entries),
                "entries": [self._entry_to_dict(entry) for entry in self.entries]
            }
        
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
        with self._lock:
            # Validate data structure
            if not isinstance(data, dict):
                raise ValueError("Invalid cache file format: expected JSON object")
            
            required_keys = ["db_type", "version", "similarity_metric", "entries", "next_id", "n_entries"]
            missing_keys = [key for key in required_keys if key not in data]
            if missing_keys:
                raise ValueError(f"Invalid cache file: missing keys {missing_keys}")
            
            # Validate database type
            if data["db_type"] != self.get_db_type():
                raise ValueError(
                    f"Database type mismatch: file is for '{data['db_type']}', "
                    f"but current database is '{self.get_db_type()}'. "
                    f"Cannot load cache from a different database type."
                )
            
            # Validate version (for future compatibility)
            if data["version"] != "1.0":
                raise ValueError(f"Unsupported cache file version: {data['version']}")
            
            # Validate similarity metric matches current config
            if data["similarity_metric"] != self.similarity_metric:
                raise ValueError(
                    f"Similarity metric mismatch: file has '{data['similarity_metric']}', "
                    f"current config has '{self.similarity_metric}'"
                )
            
            # Validate entries is a list
            if not isinstance(data["entries"], list):
                raise ValueError("Invalid cache file: entries must be a list")
            
            # Validate number of entries
            n_entries = len(data["entries"])
            if n_entries != data["n_entries"]:
                raise ValueError(
                    f"Entry count mismatch: file claims {data['n_entries']} entries "
                    f"but contains {n_entries}"
                )
            
            # Check against max allowed size
            if n_entries > max_allowed_size:
                raise ValueError(
                    f"Cache file contains {n_entries} entries, which exceeds "
                    f"the current max_cache_size of {max_allowed_size}. "
                    f"Please update your cache configuration to allow at least "
                    f"{n_entries} entries before loading this file."
                )
            
            # Validate and convert each entry
            loaded_entries = []
            for i, entry_data in enumerate(data["entries"]):
                if not isinstance(entry_data, dict):
                    raise ValueError(f"Invalid entry at index {i}: not a JSON object")
                
                # Validate required fields exist
                entry_required_keys = ["embedding_id", "embedding", "prompt", "response", "model_name"]
                entry_missing_keys = [key for key in entry_required_keys if key not in entry_data]
                if entry_missing_keys:
                    raise ValueError(f"Invalid entry at index {i}: missing keys {entry_missing_keys}")
                
                # Validate field types
                if not isinstance(entry_data["embedding_id"], int):
                    raise ValueError(f"Invalid entry at index {i}: embedding_id must be an integer")
                if not isinstance(entry_data["embedding"], list):
                    raise ValueError(f"Invalid entry at index {i}: embedding must be a list")
                if not isinstance(entry_data["prompt"], str):
                    raise ValueError(f"Invalid entry at index {i}: prompt must be a string")
                if not isinstance(entry_data["response"], dict):
                    raise ValueError(f"Invalid entry at index {i}: response must be an object")
                if not isinstance(entry_data["model_name"], str):
                    raise ValueError(f"Invalid entry at index {i}: model_name must be a string")
                
                # Validate embedding is a list of numbers
                if not all(isinstance(x, (int, float)) for x in entry_data["embedding"]):
                    raise ValueError(f"Invalid entry at index {i}: embedding must contain only numbers")
                
                # Convert to CacheEntry
                try:
                    entry = self._dict_to_entry(entry_data)
                    loaded_entries.append(entry)
                except ValueError as e:
                    raise ValueError(f"Invalid entry at index {i}: {e}")
            
            # Validate next_id
            if not isinstance(data["next_id"], int):
                raise ValueError("Invalid cache file: next_id must be an integer")
            
            # All validations passed - load the data
            old_size = len(self.entries)
            self.entries = loaded_entries
            self.next_id = data["next_id"]
            
            logger.info(
                f"Loaded {n_entries} cache entries from {data['db_type']} export "
                f"(previous cache had {old_size} entries)"
            )
            
            return {
                "loaded_entries": n_entries,
                "previous_entries": old_size,
                "similarity_metric": data["similarity_metric"],
                "db_type": data["db_type"]
            }
        
    def save_to_json(self, filepath: str) -> None:
        """
        Save the vector database to a JSON file.
        
        Args:
            filepath: Path where the JSON file will be saved
            
        Raises:
            Exception: If saving fails
        """
        try:
            data = self.export_to_dict()
            
            # Ensure directory exists
            Path(filepath).parent.mkdir(parents=True, exist_ok=True)
            
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            
            logger.info(f"Saved {data['n_entries']} cache entries to {filepath}")
            
        except Exception as e:
            logger.error(f"Failed to save cache to {filepath}: {e}")
            raise Exception(f"Failed to save cache: {e}")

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
        try:
            # Check file exists
            if not Path(filepath).exists():
                raise FileNotFoundError(f"Cache file not found: {filepath}")
            
            # Load JSON file
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            return self.import_from_dict(data, max_allowed_size)

        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON format: {e}")    
        except FileNotFoundError:
            raise
        except ValueError:
            raise
        except Exception as e:
            logger.error(f"Failed to load cache from {filepath}: {e}")
            raise Exception(f"Failed to load cache: {e}")

    def get_db_type(self) -> str:
        """Get the database type identifier."""
        return "in_memory"
