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

from typing import List

from .base_embedding_engine import EmbeddingEngine


class SentenceTransformerEmbeddingEngine(EmbeddingEngine):
    """SentenceTransformer implementation of embedding engine."""
    
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        """
        Initialize a SentenceTransformer embedding engine.
        
        Args:
            model_name: Name of the SentenceTransformer model to use for embeddings.
        """
        self.model_name = model_name
        self._model = None
    
    @property
    def model(self):
        """
        Lazy load the model to avoid loading it during initialization.
        
        Returns:
            The SentenceTransformer model instance.
        """
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
        return self._model
    
    def get_embedding(self, text: str) -> List[float]:
        """
        Get embedding for the provided text using SentenceTransformer.
        
        Args:
            text: The text to embed.
            
        Returns:
            The embedding vector as a list of floats.
            
        Raises:
            Exception: If there's an error getting the embedding.
        """
        try:
            embedding = self.model.encode(text, convert_to_tensor=False)
            return embedding.tolist()
        except Exception as e:
            raise Exception(f"Error getting embedding from SentenceTransformer: {e}")
