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
import time
import uuid
from typing import Any, Dict, List, Optional

from ..models.models import ChatMessage, ChatResponse, Choice, SemanticCacheConfig, Usage
from ..semantic_caching.utils import contains_tool_response, extract_prompt_from_messages
from .cache import Cache
from .cache_policy.static_threshold_cache_policy import StaticThresholdCachePolicy
from .embedding_engine.sentence_transformer_embedding_engine import (
    SentenceTransformerEmbeddingEngine,
)
from .embedding_store.in_memory_embedding_store import InMemoryVectorDB
from .eviction_policy.fifo_eviction_policy import FIFOEvictionPolicy

logger = logging.getLogger(__name__)

class SemanticCacheOrchestrator:
    """
    Orchestrates semantic cache initialization and lifecycle.
    """
    
    _instance = None
    _cache_policy: Optional[StaticThresholdCachePolicy] = None
    _config: Optional[SemanticCacheConfig] = None
    
    def __new__(cls):
        """Ensure only one instance of SemanticCacheOrchestrator exists."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def initialize(self, config: SemanticCacheConfig) -> None:
        """
        Initialize the semantic cache with the given configuration.
        
        Args:
            config: Semantic cache configuration
            
        Raises:
            Exception: If cache initialization fails
        """
        self._config = config
        
        if not config.enabled:
            logger.info("Semantic cache is disabled")
            self._cache_policy = None
            return
        
        try:
            logger.info("Initializing semantic cache...")
            
            # Initialize embedding engine
            embedding_engine = SentenceTransformerEmbeddingEngine(
                model_name=config.embedding_model
            )
            
            # Initialize vector database
            vector_db = InMemoryVectorDB(
                similarity_metric=config.similarity_metric
            )
            
            # Initialize eviction policy
            eviction_policy = FIFOEvictionPolicy(
                max_size=config.max_cache_size,
                max_size_percentage_trigger=config.max_size_percentage_trigger,
                eviction_percentage=config.eviction_percentage
            )
            
            # Create cache instance
            cache = Cache(
                vector_db=vector_db,
                embedding_engine=embedding_engine,
                eviction_policy=eviction_policy
            )
            
            # Create cache policy
            self._cache_policy = StaticThresholdCachePolicy(
                cache=cache,
                threshold=config.similarity_threshold
            )
            
            logger.info(
                f"Semantic cache initialized successfully: "
                f"similarity_threshold={config.similarity_threshold}, "
                f"max_cache_size={config.max_cache_size}, "
                f"similarity_metric={config.similarity_metric}, "
                f"embedding_model={config.embedding_model}"
            )
            
        except Exception as e:
            logger.error(f"Failed to initialize semantic cache: {e}")
            self._cache_policy = None
            raise
    
    def update_config(self, config: SemanticCacheConfig) -> None:
        """
        Update cache configuration at runtime.
        
        This will reinitialize the cache with the new configuration.
        All existing cache entries will be lost.
        
        Args:
            config: New semantic cache configuration
            
        Raises:
            Exception: If cache reinitialization fails
        """
        logger.info("Updating semantic cache configuration...")
        
        # Clear existing cache if it exists
        if self._cache_policy:
            try:
                self._cache_policy.cache.flush()
                logger.info("Cleared existing cache before reconfiguration")
            except Exception as e:
                logger.warning(f"Failed to clear cache during reconfiguration: {e}")
        
        # Reinitialize with new config
        self.initialize(config)
    
    @property
    def cache_policy(self) -> Optional[StaticThresholdCachePolicy]:
        """
        Get the current cache policy instance.
        
        Returns:
            The cache policy instance, or None if cache is disabled
        """
        return self._cache_policy
    
    @property
    def config(self) -> Optional[SemanticCacheConfig]:
        """
        Get the current cache configuration.
        
        Returns:
            The cache configuration, or None if not initialized
        """
        return self._config
    
    @property
    def is_enabled(self) -> bool:
        """
        Check if cache is enabled and ready to use.
        
        Returns:
            True if cache is enabled and initialized, False otherwise
        """
        return self._cache_policy is not None
    
    def clear(self) -> None:
        """
        Clear all cache entries.
        
        This removes all cached prompt-response pairs but keeps the cache enabled.
        """
        if self._cache_policy:
            self._cache_policy.cache.flush()
            logger.info("Cache cleared successfully")
        else:
            logger.warning("Attempted to clear cache, but cache is not enabled")
    
    def get_stats(self) -> dict:
        """
        Get cache statistics and configuration.
        
        Returns:
            Dictionary containing cache statistics including:
            - enabled: Whether cache is enabled
            - n_entries: Current number of cached entries
            - size_mb: Approximate memory size in megabytes
        """
        if not self._cache_policy or not self._config:
            return {"enabled": False}
        

        size_bytes = self._cache_policy.cache.size_bytes()
        size_mb = round(size_bytes / (1024 * 1024), 4) # Convert to MB with 4 decimal points
        
        return {
            "enabled": True,
            "n_entries": self._cache_policy.cache.size(),
            "size_mb": size_mb
        }
    
    def try_get_cached_response(
        self, 
        messages: List[ChatMessage], 
        model_name: str, 
        is_streaming: bool
        ) -> Optional[ChatResponse]:
        """
        Try to get a cached response for the given messages.
        
        Args:
            messages: The chat messages from the request
            model_name: The model name
            is_streaming: Whether this is a streaming request
            
        Returns:
            ChatResponse if cache hit, None if cache miss or caching not applicable
        """
        # Skip cache if streaming requests
        if is_streaming or not self.is_enabled:
            return None
        
        if not self.cache_policy:
            return None
        
        # Skip cache if messages contain tool role (tool execution response)
        # This indicates we're in a multi-step tool execution flow
        if contains_tool_response(messages):
            logger.debug(
                "[SKIP CACHE LOOKUP] Messages contain tool response - "
                "skipping cache for multi-step tool execution"
            )
            return None
        
        start_time = time.time()
        cache_key = extract_prompt_from_messages(messages)
        
        # Try to get cached response
        cached_response = self.cache_policy.get(cache_key, model_name)
        
        if cached_response:
            cache_latency = (time.time() - start_time) * 1000
            logger.info(f"[CACHE HIT] Model: {model_name}, Latency: {cache_latency:.2f}ms")

            # Extract message and usage from cached response
            cached_message_data = cached_response.get("message", cached_response)
            cached_usage = cached_response.get("usage")
            
            cached_message = ChatMessage(**cached_message_data)

            usage = None
            if cached_usage:
                usage = Usage(
                    prompt_tokens=0,
                    completion_tokens=cached_usage.get("completion_tokens", 0),
                    total_tokens=cached_usage.get("completion_tokens", 0)
                )
            
            return ChatResponse(
                id=f"chatcmpl-{uuid.uuid4()}-cached",
                choices=[Choice(index=0, message=cached_message)],
                created=int(time.time()),
                model=model_name,
                usage=usage
            )
        
        return None
    
    def cache_response_if_enabled(
        self, 
        messages: List[ChatMessage],
        response: ChatResponse,
        inference_time_ms: float,
        total_latency_ms: float
        ) -> None:
        """
        Cache the response if caching is enabled and applicable.
        
        Args:
            messages: The original chat messages
            response: The ChatResponse to cache
            inference_time_ms: Time taken for inference
            total_latency_ms: Total request latency
        """
        if not self.is_enabled:
            logger.debug(
                f"[NO CACHE] Model: {response.model}, "
                f"Inference: {inference_time_ms:.2f}ms, "
                f"Total: {total_latency_ms:.2f}ms"
            )
            return

        # Extract the message from the response
        if not response.choices or len(response.choices) == 0:
            logger.debug("[NO CACHE] Empty response choices")
            return
        
        response_message = response.choices[0].message

        # Skip caching if the message has neither content nor tool_calls
        if not response_message.content and not response_message.tool_calls:
            logger.debug(
                f"[NO CACHE] Empty response - Model: {response.model}, "
                f"Inference: {inference_time_ms:.2f}ms"
            )
            return

        # Skip cache if messages contain tool role (tool execution response)
        # This indicates we're in a multi-step tool execution flow
        if contains_tool_response(messages):
            logger.debug(
                "[SKIP CACHING] Messages contain tool response - "
                "skipping cache for multi-step tool execution"
            )
            return
        
        cache_key = extract_prompt_from_messages(messages)

        # Store both message and usage information
        cache_data = {
            "message": response_message.model_dump(exclude_none=True)
        }
        
        # Include usage stats if available
        if response.usage:
            cache_data["usage"] = {
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens
            }
        
        cache_start = time.time()
        if self.cache_policy:
            self.cache_policy.put(cache_key, cache_data, response.model)
        cache_time = (time.time() - cache_start) * 1000
        
        logger.info(
            f"[CACHE MISS] Model: {response.model}, "
            f"Inference: {inference_time_ms:.2f}ms, "
            f"Caching: {cache_time:.2f}ms, "
            f"Total: {total_latency_ms:.2f}ms"
        )

    def get_cache_entry(self, entry_id: int, with_embedding: bool = False) -> Optional[Dict[str, Any]]:
        """
        Get a specific cache entry by ID.
        
        Args:
            entry_id: The ID of the entry to retrieve
            with_embedding: If True, include the embedding vector in the response
            
        Returns:
            Dictionary with entry details, or None if not found
        """
        if not self._cache_policy:
            return None
        
        return self._cache_policy.cache.get_entry(entry_id, with_embedding)

    def list_cache_entries(
        self, 
        offset: int = 0, 
        max_entries: int = 100, 
        model_name: Optional[str] = None,
        with_embedding: bool = False
    ) -> Dict[str, Any]:
        """
        List cache entries with pagination.
        
        Args:
            offset: Number of entries to skip
            max_entries: Maximum number of entries to return
            model_name: Optional filter by model name
            with_embedding: If True, include embedding vectors in the response
            
        Returns:
            Dictionary containing entries list and pagination info
        """
        # Validate offset
        if offset < 0:
            raise ValueError("Offset must be non-negative")
        
        # Validate and cap limit
        if max_entries < 1:
            raise ValueError("Limit must be at least 1")
        
        # Cap limit
        if max_entries > 1000:
            logger.warning(
                f"Max entries set to {max_entries} - Capping max entries to 1000 to avoid excessive memory usage."
                )
            max_entries = min(max_entries, 1000)

        if not self._cache_policy:
            return {
                "entries": [],
                "total": 0,
                "offset": offset,
                "max_entries": max_entries
            }
        
        entries = self._cache_policy.cache.list_entries(offset, max_entries, model_name, with_embedding)
        total = self._cache_policy.cache.size()
        
        return {
            "entries": entries,
            "total": total,
            "offset": offset,
            "max_entries": max_entries,
        }
    
    def delete_cache_entry(self, entry_id: int) -> bool:
        """
        Delete a specific cache entry by ID.
        
        Args:
            entry_id: The ID of the entry to delete
            
        Returns:
            True if deleted successfully, False otherwise
        """
        if not self._cache_policy:
            return False

        # First check if the entry exists
        entry = self._cache_policy.cache.get_entry(entry_id)
        if entry is None:
            logger.warning(f"Attempted to delete non-existent entry ID {entry_id}")
            return False
        
        try:
            self._cache_policy.cache.remove(entry_id)
            logger.info(f"Deleted cache entry with ID {entry_id}")
            return True
        except ValueError:
            logger.warning(f"Failed to delete cache entry {entry_id}")
            return False
        
    def save_cache(self, filepath: str) -> Dict[str, Any]:
        """
        Save the current cache to a JSON file.
        
        Args:
            filepath: Path where the cache will be saved
            
        Returns:
            Dictionary with save statistics
            
        Raises:
            RuntimeError: If cache is not enabled
            Exception: If save fails
        """
        if not self.is_enabled or not self._cache_policy:
            raise RuntimeError("Cache is not enabled")
        
        n_entries = self._cache_policy.cache.size()
        size_bytes = self._cache_policy.cache.size_bytes()
        
        self._cache_policy.cache.save_to_file(filepath)
        
        logger.info(f"Cache saved to {filepath}: {n_entries} entries, {size_bytes} bytes")
        
        return {
            "saved_entries": n_entries,
            "size_mb": round(size_bytes / (1024 * 1024), 4),
            "filepath": filepath
        }

    def load_cache(self, filepath: str) -> Dict[str, Any]:
        """
        Load cache from a JSON file, replacing current cache contents.
        
        This will flush the current cache and load entries from the file.
        The file must be compatible with the current cache configuration.
        
        Args:
            filepath: Path to the cache file
            
        Returns:
            Dictionary with load statistics
            
        Raises:
            RuntimeError: If cache is not enabled
            ValueError: If validation fails
            Exception: If load fails
        """
        if not self.is_enabled or not self._cache_policy:
            raise RuntimeError("Cache is not enabled")
        
        if not self._config:
            raise ValueError("Cache configuration is not loaded")

        # Get current config for validation
        max_allowed_size = self._config.max_cache_size
        
        # Load with validation
        stats = self._cache_policy.cache.load_from_file(filepath, max_allowed_size)
        
        logger.warning(
            f"Cache loaded from {filepath}. Previous cache state with "
            f"{stats['previous_entries']} entries has been flushed."
        )
        
        return {
            "loaded_entries": stats["loaded_entries"],
            "previous_entries": stats["previous_entries"],
            "similarity_metric": stats["similarity_metric"],
            "db_type": stats["db_type"],
            "filepath": filepath,
            "warning": f"Previous cache state with {stats['previous_entries']} entries has been flushed"
        }


# Global cache orchestrator instance
semantic_cache_orchestrator = SemanticCacheOrchestrator()
