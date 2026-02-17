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

from functools import lru_cache
from typing import Optional

import numpy as np
import torch
from outlines_core import Guide, Index, Vocabulary
from outlines_core.json_schema import build_regex_from_schema

from optimum.ara import CustomLogitsProcessor

from ...config.LoggerConfig import get_logger

logger = get_logger(__name__)


class OutlinesLogitsProcessor(CustomLogitsProcessor):
    """Base class for guided generation logits processors."""
    
    # Class-level cache for vocabularies, keyed by tokenizer identifier
    _vocabulary_cache = {}
    
    @classmethod
    def _get_tokenizer_key(cls, tokenizer) -> str:
        """Generate a unique key for the tokenizer."""
        #TODO: Find a better way to identify tokenizers
        return f"{tokenizer.eos_token_id}"
    
    @classmethod
    def _get_or_create_vocabulary(cls, tokenizer) -> tuple[Vocabulary, int]:
        """
        Get vocabulary from cache or create it if not present.
        
        Returns:
            Tuple of (Vocabulary object, eos_token_id)
        """
        tokenizer_key = cls._get_tokenizer_key(tokenizer)
        
        if tokenizer_key not in cls._vocabulary_cache:
            logger.info(f"Building vocabulary for tokenizer {tokenizer_key}")
            
            # Build vocabulary
            vocab = tokenizer.get_vocab()
            vocab.pop(tokenizer.eos_token, None)
            vocab = {tokenizer.decode(v): [v] for _, v in vocab.items()}
            
            eos_token_id = tokenizer.eos_token_id
            vocabulary = Vocabulary(eos_token_id, vocab)
            
            # Cache it
            cls._vocabulary_cache[tokenizer_key] = (vocabulary, eos_token_id)
            logger.info(f"Vocabulary cached for tokenizer {tokenizer_key}")
        else:
            logger.debug(f"Reusing cached vocabulary for tokenizer {tokenizer_key}")
        
        return cls._vocabulary_cache[tokenizer_key]
    
    @classmethod
    @lru_cache(maxsize=128)
    def _get_or_create_index(cls, regex: str, tokenizer_key: str) -> Index:
        """
        Get Index from cache or create it if not present.
        Uses LRU cache with both regex and tokenizer_key as hashable arguments.
        
        Args:
            regex: The regex pattern
            tokenizer_key: The tokenizer identifier
            
        Returns:
            Index object
        """
        logger.info(f"Building Index for regex pattern and tokenizer {tokenizer_key}")
        vocabulary, _ = cls._vocabulary_cache[tokenizer_key]
        index = Index(regex, vocabulary)
        logger.info(f"Index created and cached")
        return index
    
    def __init__(self, tokenizer, schema: Optional[str] = None, regex: Optional[str] = None):
        """
        Initialize the base guided processor.
        
        Args:
            tokenizer: The tokenizer to use
            schema: Optional JSON schema to build regex from
            regex: Optional regex pattern to use directly (if schema is not provided)
        """
        super().__init__()
        self.tokenizer = tokenizer
        
        # Build regex from schema or use provided regex
        if schema is not None:
            self.schema = schema
            self.regex = build_regex_from_schema(schema, whitespace_pattern=r"[\n\t ]*")
        elif regex is not None:
            self.regex = regex
            self.schema = None
        else:
            raise ValueError("Either schema or regex must be provided")
        
        # Get vocabulary from cache (or create and cache it)
        self.vocabulary, self.eos_token_id = self._get_or_create_vocabulary(tokenizer)
        
        # Get tokenizer key
        tokenizer_key = self._get_tokenizer_key(tokenizer)
        
        # Get Index from cache (or create and cache it)
        self.index = self._get_or_create_index(self.regex, tokenizer_key)
        
        # Create guide (always new per processor instance)
        self.guide = Guide(self.index)
        self.allowed_tokens = self.guide.get_tokens()
    
    def reset_guide(self):
        """Reset the guide to initial state."""
        self.guide.reset()
        self.allowed_tokens = self.guide.get_tokens()
    
    def apply_mask(self, scores: np.ndarray) -> np.ndarray:
        """Apply mask to scores based on allowed tokens."""
        masked_scores = np.full_like(scores, np.iinfo(scores.dtype).min, dtype=scores.dtype)
        
        # Convert allowed_tokens to numpy array if it isn't already
        if not isinstance(self.allowed_tokens, np.ndarray):
            allowed_array = np.array(list(self.allowed_tokens), dtype=np.int32)
        else:
            allowed_array = self.allowed_tokens
        
        # For-loop replaced by a vectorized assignment
        masked_scores[allowed_array] = scores[allowed_array]
        return masked_scores 
    
    def select_token(self, scores: np.ndarray) -> np.ndarray:
        """Select token from scores and advance the guide."""
        token = np.argmax(scores, axis=-1, keepdims=True).astype("int32")
        try:
            self.allowed_tokens = self.guide.advance(token[0])
        except ValueError:
            logger.warning(f"Token {token[0]} not allowed by guide, selecting EOS token")
            token = np.array([self.eos_token_id], dtype="int32")
        return token
    
    def __call__(self, input_ids: torch.LongTensor, scores: np.ndarray, new_prompt: bool = False, **kwargs) -> np.ndarray:
        if new_prompt:
            self.reset_guide()

        if self.guide.is_finished():
            return np.array([self.eos_token_id])

        masked_scores = self.apply_mask(scores)

        return self.select_token(masked_scores)