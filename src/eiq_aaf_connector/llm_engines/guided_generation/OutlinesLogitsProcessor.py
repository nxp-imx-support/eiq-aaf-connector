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

from typing import Optional

import numpy as np
import torch
from outlines_core import Guide, Index, Vocabulary
from outlines_core.json_schema import build_regex_from_schema

from ...optimum.ara import CustomLogitsProcessor
from ...config.LoggerConfig import get_logger

logger = get_logger(__name__)


class OutlinesLogitsProcessor(CustomLogitsProcessor):
    """Base class for guided generation logits processors."""
    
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
            self.regex = build_regex_from_schema(schema)
        elif regex is not None:
            self.regex = regex
            self.schema = None
        else:
            raise ValueError("Either schema or regex must be provided")
        
        # Setup vocabulary
        vocab = tokenizer.get_vocab()
        vocab.pop(tokenizer.eos_token, None)
        vocab = {k: [v] for k, v in vocab.items()}
        
        self.eos_token_id = tokenizer.eos_token_id
        self.vocabulary = Vocabulary(self.eos_token_id, vocab)
        self.index = Index(self.regex, self.vocabulary)
        self.guide = Guide(self.index)
        self.allowed_tokens = self.guide.get_tokens()
    
    def reset_guide(self):
        """Reset the guide to initial state."""
        self.guide.reset()
        self.allowed_tokens = self.guide.get_tokens()
    
    def apply_mask(self, scores: np.ndarray) -> np.ndarray:
        """Apply mask to scores based on allowed tokens."""
        masked_scores = np.full_like(scores, -np.inf)
        for token_id in self.allowed_tokens:
            masked_scores[token_id] = scores[token_id]
        return masked_scores
    
    def select_token(self, scores: np.ndarray) -> np.ndarray:
        """Select token from scores and advance the guide."""
        token = np.argmax(scores, axis=-1, keepdims=True).astype("int32")
        self.allowed_tokens = self.guide.advance(token[0])
        return token
    
    def __call__(self, input_ids: torch.LongTensor, scores: np.ndarray, new_prompt: bool = False, **kwargs) -> np.ndarray:
        if new_prompt:
            self.reset_guide()

        if self.guide.is_finished():
            return np.array([self.eos_token_id])

        masked_scores = self.apply_mask(scores)

        return self.select_token(masked_scores)