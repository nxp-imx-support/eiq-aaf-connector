import pytest
import sys
import os
from unittest.mock import Mock, patch, MagicMock
from fastapi import BackgroundTasks

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

from src.naf_connector.model_manager.ModelManager import ModelManager
from src.naf_connector.models.models import LlmConfig
from src.naf_connector.model_manager.ModelManager import MMOpStatus

from tests.common import *

class TestModelManagerLoadModel:
    
    def setup_method(self):
        self.model_manager = ModelManager(server_config_path="tests/model_manager/dummy_server_config.json")
        self.model_manager.llmFactory = Mock()
    
    def test_load_model_success_without_background_tasks(self):
        """Test successful model loading without background tasks"""
        mock_llm = Mock()
        mock_llm.load_model.return_value = None
        self.model_manager.llmFactory.create.return_value = mock_llm
        
        model_config = LlmConfig(
            name="test_model",
            description="Test model",
            type="text",
            tool_calling="",
            llm_path="/path/to/llm",
            tokenizer_path="/path/to/tokenizer"
        )
        
        result = self.model_manager._ModelManager__load_model(model_config)
        
        expected_params = {
            "model_name": "test_model",
            "model_description": "Test model",
            "tool_calling": "",
            "llm_path": "/path/to/llm",
            "tokenizer_path": "/path/to/tokenizer",
            "max_prompt_size": 2047
        }
        
        self.model_manager.llmFactory.create.assert_called_once_with("text", expected_params)
        mock_llm.load_model.assert_called_once()
        assert self.model_manager.models["test_model"] == mock_llm
        assert result == MMOpStatus.SUCCESS
    
    def test_load_model_success_with_background_tasks(self):
        """Test successful model loading with background tasks"""
        mock_llm = Mock()
        mock_background_tasks = Mock(spec=BackgroundTasks)
        self.model_manager.llmFactory.create.return_value = mock_llm
        
        model_config = LlmConfig(
            name="test_model",
            description="Test model",
            type="text",
            tool_calling="",
            llm_path="/path/to/llm",
            tokenizer_path="/path/to/tokenizer"
        )
        
        result = self.model_manager._ModelManager__load_model(model_config, mock_background_tasks)
        
        expected_params = {
            "model_name": "test_model",
            "model_description": "Test model",
            "tool_calling": "",
            "llm_path": "/path/to/llm",
            "tokenizer_path": "/path/to/tokenizer",
            "max_prompt_size": 2047
        }
        
        self.model_manager.llmFactory.create.assert_called_once_with("text", expected_params)
        mock_background_tasks.add_task.assert_called_once_with(mock_llm.load_model)
        mock_llm.load_model.assert_not_called()
        assert self.model_manager.models["test_model"] == mock_llm
        assert result == MMOpStatus.IN_PROGRESS
    
    def test_load_model_factory_returns_none(self):
        """Test model loading when factory returns None"""
        self.model_manager.llmFactory.create.return_value = None
        
        model_config = LlmConfig(
            name="test_model",
            description="Test model",
            type="invalid_type",
            tool_calling="",
            llm_path="/path/to/llm",
            tokenizer_path="/path/to/tokenizer"
        )
        
        result = self.model_manager._ModelManager__load_model(model_config)
        
        assert len(self.model_manager.models) == 0
        assert result == MMOpStatus.INVALID_REQUEST
    
    def test_load_model_overwrites_existing_model(self):
        """Test loading model overwrites existing model with same name"""
        old_mock_llm = Mock()
        new_mock_llm = Mock()
        self.model_manager.models["test_model"] = old_mock_llm
        self.model_manager.llmFactory.create.return_value = new_mock_llm
        
        model_config = LlmConfig(
            name="test_model",
            description="New test model",
            type="text",
            tool_calling="",
            llm_path="/new/path/to/llm",
            tokenizer_path="/new/path/to/tokenizer"
        )
        
        result = self.model_manager._ModelManager__load_model(model_config)
        
        assert self.model_manager.models["test_model"] == new_mock_llm
        assert self.model_manager.models["test_model"] != old_mock_llm
        assert result == MMOpStatus.SUCCESS
    
    def test_load_model_with_empty_strings(self):
        """Test model loading with empty string values"""
        mock_llm = Mock()
        self.model_manager.llmFactory.create.return_value = mock_llm
        
        model_config = LlmConfig(
            name="",
            description="",
            type="text",
            tool_calling="",
            llm_path="",
            tokenizer_path="",
            max_prompt_size=0
        )
        
        result = self.model_manager._ModelManager__load_model(model_config)
        
        expected_params = {
            "model_name": "",
            "model_description": "",
            "tool_calling": "",
            "llm_path": "",
            "tokenizer_path": "",
            "max_prompt_size": 0
        }
        
        self.model_manager.llmFactory.create.assert_called_once_with("text", expected_params)
        assert self.model_manager.models[""] == mock_llm
        assert result == MMOpStatus.SUCCESS
    
    def test_load_model_factory_create_called_with_correct_params(self):
        """Test factory create is called with exactly the expected parameters"""
        mock_llm = Mock()
        self.model_manager.llmFactory.create.return_value = mock_llm
        
        model_config = LlmConfig(
            name="param_test_model",
            description="Parameter test",
            type="custom_type",
            tool_calling="non-native",
            llm_path="/custom/llm/path",
            tokenizer_path="/custom/tokenizer/path",
            max_prompt_size=8888
        )
        
        self.model_manager._ModelManager__load_model(model_config)
        
        call_args = self.model_manager.llmFactory.create.call_args
        assert call_args[0][0] == "custom_type"
        params = call_args[0][1]
        assert params["model_name"] == "param_test_model"
        assert params["model_description"] == "Parameter test"
        assert params["tool_calling"] is "non-native"
        assert params["llm_path"] == "/custom/llm/path"
        assert params["tokenizer_path"] == "/custom/tokenizer/path"
        assert params["max_prompt_size"] == 8888
        assert len(params) == 6
    
    def test_load_model_background_tasks_none_explicitly(self):
        """Test model loading with explicitly None background tasks"""
        mock_llm = Mock()
        self.model_manager.llmFactory.create.return_value = mock_llm
        
        model_config = LlmConfig(
            name="explicit_none_test",
            description="Test",
            type="text",
            tool_calling="",
            llm_path="/path",
            tokenizer_path="/tokenizer"
        )
        
        result = self.model_manager._ModelManager__load_model(model_config, None)
        
        mock_llm.load_model.assert_called_once()
        assert result == MMOpStatus.SUCCESS
