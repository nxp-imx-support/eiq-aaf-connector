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

from unittest.mock import MagicMock, patch

import numpy as np
import pytest


class TestSentenceTransformerEmbeddingEngine:
    """Test SentenceTransformer embedding engine"""
    
    def test_lazy_loading_model(self):
        """Test that model is not loaded during initialization"""
        from src.eiq_aaf_connector.semantic_caching.embedding_engine.sentence_transformer_embedding_engine import (
            SentenceTransformerEmbeddingEngine,
        )
        
        engine = SentenceTransformerEmbeddingEngine("test-model")
        
        assert engine._model is None
        assert engine.model_name == "test-model"
    
    def test_model_loaded_on_first_access(self):
        """Test that model is loaded on first access"""
        # Mock sentence_transformers module before importing
        mock_st_module = MagicMock()
        mock_model_class = MagicMock()
        mock_model_instance = MagicMock()
        mock_model_class.return_value = mock_model_instance
        mock_st_module.SentenceTransformer = mock_model_class
        
        with patch.dict('sys.modules', {'sentence_transformers': mock_st_module}):
            from src.eiq_aaf_connector.semantic_caching.embedding_engine.sentence_transformer_embedding_engine import (
                SentenceTransformerEmbeddingEngine,
            )
            
            engine = SentenceTransformerEmbeddingEngine("test-model")
            
            # Access model property
            model = engine.model
            
            mock_model_class.assert_called_once_with("test-model")
            assert model == mock_model_instance
            assert engine._model == mock_model_instance
    
    def test_get_embedding_returns_list(self):
        """Test that get_embedding returns a list of floats"""
        # Mock sentence_transformers module
        mock_st_module = MagicMock()
        mock_model_class = MagicMock()
        mock_model_instance = MagicMock()
        
        # Create a numpy array that can be converted to list
        mock_embedding = np.array([0.1, 0.2, 0.3])
        mock_model_instance.encode.return_value = mock_embedding
        mock_model_class.return_value = mock_model_instance
        mock_st_module.SentenceTransformer = mock_model_class
        
        with patch.dict('sys.modules', {'sentence_transformers': mock_st_module}):
            from src.eiq_aaf_connector.semantic_caching.embedding_engine.sentence_transformer_embedding_engine import (
                SentenceTransformerEmbeddingEngine,
            )
            
            engine = SentenceTransformerEmbeddingEngine("test-model")
            result = engine.get_embedding("test text")
            
            mock_model_instance.encode.assert_called_once_with("test text", convert_to_tensor=False)
            assert result == [0.1, 0.2, 0.3]
            assert isinstance(result, list)
    
    def test_get_embedding_error_handling(self):
        """Test error handling when embedding generation fails"""
        # Mock sentence_transformers module
        mock_st_module = MagicMock()
        mock_model_class = MagicMock()
        mock_model_instance = MagicMock()
        mock_model_instance.encode.side_effect = RuntimeError("Model error")
        mock_model_class.return_value = mock_model_instance
        mock_st_module.SentenceTransformer = mock_model_class
        
        with patch.dict('sys.modules', {'sentence_transformers': mock_st_module}):
            from src.eiq_aaf_connector.semantic_caching.embedding_engine.sentence_transformer_embedding_engine import (
                SentenceTransformerEmbeddingEngine,
            )
            
            engine = SentenceTransformerEmbeddingEngine("test-model")
            
            with pytest.raises(Exception) as exc_info:
                engine.get_embedding("test text")
            
            assert "Error getting embedding from SentenceTransformer" in str(exc_info.value)
    
    def test_model_loaded_only_once(self):
        """Test that model is loaded only once (cached)"""
        # Mock sentence_transformers module
        mock_st_module = MagicMock()
        mock_model_class = MagicMock()
        mock_model_instance = MagicMock()
        mock_embedding = np.array([0.1, 0.2])
        mock_model_instance.encode.return_value = mock_embedding
        mock_model_class.return_value = mock_model_instance
        mock_st_module.SentenceTransformer = mock_model_class
        
        with patch.dict('sys.modules', {'sentence_transformers': mock_st_module}):
            from src.eiq_aaf_connector.semantic_caching.embedding_engine.sentence_transformer_embedding_engine import (
                SentenceTransformerEmbeddingEngine,
            )
            
            engine = SentenceTransformerEmbeddingEngine("test-model")
            
            # Access model multiple times
            _ = engine.model
            _ = engine.model
            _ = engine.get_embedding("text 1")
            _ = engine.get_embedding("text 2")
            
            # Model should be loaded only once
            mock_model_class.assert_called_once()
