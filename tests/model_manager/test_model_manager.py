# Copyright 2025-2026 NXP
#
# NXP Proprietary. This software is owned or controlled by NXP
# and may only be used strictly in accordance with the applicable license terms.
# By expressly accepting such terms or by downloading, installing, activating
# and/or otherwise using the software, you are agreeing that you have read, and
# that you agree to comply with and are bound by, such license terms.
# If you do not agree to be bound by the applicable license terms, then you may
# not retain, install, activate or otherwise use the software.
#

import os
import sys
from unittest.mock import Mock, patch

import pytest
from fastapi import BackgroundTasks

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from src.eiq_aaf_connector.model_manager.ModelManager import MMOpStatus, ModelManager
from src.eiq_aaf_connector.models.models import LlmConfig, LLMParams, ServerConfig


@pytest.fixture
def llm_params() -> LLMParams:
    return LLMParams(
        generate_max_tokens=512,
        seed=42,
        temperature=0.0,
        top_k=0,
        top_p=0.0,
        repeat_penalty=1.12,
        repeat_last_n=32,
        ngram_penalty=10,
        target_token_post_mcp=1,
        target_token_pre_mcp=1,
        target_prompt_post_mcp=1,
        target_prompt_pre_mcp=1,
        is_model_specd=0,
        frequency_penalty=1.12,
        suppress_penalty=100.0,
    )


class TestModelManagerLoadModel:
    @pytest.fixture(autouse=True)
    def setup(self, llm_params: LLMParams):
        self._llm_params_fixture = llm_params

        # Create a mock server config
        mock_server_config = ServerConfig(
            model_config_path="",
            model_tokenizer_path="",
            log_level="",
            available_models=[],
            default_llm_params=self._llm_params_fixture,
        )

        self.model_manager = ModelManager(mock_server_config)
        self.model_manager.llmFactory = Mock()


    def test_load_model_success_without_background_tasks(self):
        """Test successful model loading without background tasks"""
        mock_llm = Mock()
        mock_llm.load_model.return_value = None
        self.model_manager.llmFactory.create.return_value = mock_llm  # type: ignore

        model_config = LlmConfig(
            name="test_model",
            description="Test model",
            type="text",
            tool_calling="",
            llm_path="/path/to/llm",
            tokenizer_path="/path/to/tokenizer",
        )

        result = self.model_manager._ModelManager__load_model( # type: ignore
            model_config, self._llm_params_fixture
        )

        call_args = self.model_manager.llmFactory.create.call_args  # type: ignore
        assert call_args[0][0] == "text"
        params = call_args[0][1]
        assert params["model_name"] == "test_model"
        assert params["model_description"] == "Test model"
        assert params["tool_calling"] == ""
        assert params["llm_path"] == "/path/to/llm"
        assert params["tokenizer_path"] == "/path/to/tokenizer"
        assert params["max_prompt_size"] == 2047
        assert params["model_type"] == "text"
        assert params["llm_params"] == self._llm_params_fixture
        assert "server_config" in params

        mock_llm.load_model.assert_called_once()
        assert self.model_manager.models["test_model"] == mock_llm
        assert result == MMOpStatus.SUCCESS

    def test_load_model_success_with_background_tasks(self):
        """Test successful model loading with background tasks"""
        mock_llm = Mock()
        mock_background_tasks = Mock(spec=BackgroundTasks)
        self.model_manager.llmFactory.create.return_value = mock_llm  # type: ignore

        model_config = LlmConfig(
            name="test_model",
            description="Test model",
            type="text",
            tool_calling="",
            llm_path="/path/to/llm",
            tokenizer_path="/path/to/tokenizer",
        )

        result = self.model_manager._ModelManager__load_model( # type: ignore
            model_config, self._llm_params_fixture, mock_background_tasks
        )

        call_args = self.model_manager.llmFactory.create.call_args  # type: ignore
        assert call_args[0][0] == "text"
        params = call_args[0][1]
        assert params["model_name"] == "test_model"
        assert params["model_description"] == "Test model"
        assert params["tool_calling"] == ""
        assert params["llm_path"] == "/path/to/llm"
        assert params["tokenizer_path"] == "/path/to/tokenizer"
        assert params["max_prompt_size"] == 2047
        assert params["model_type"] == "text"
        assert params["llm_params"] == self._llm_params_fixture
        assert "server_config" in params

        mock_background_tasks.add_task.assert_called_once_with(mock_llm.load_model)
        mock_llm.load_model.assert_not_called()
        assert self.model_manager.models["test_model"] == mock_llm
        assert result == MMOpStatus.IN_PROGRESS

    def test_load_model_factory_returns_none(self):
        """Test model loading when factory returns None"""
        self.model_manager.llmFactory.create.return_value = None  # type: ignore

        model_config = LlmConfig(
            name="test_model",
            description="Test model",
            type="invalid_type",
            tool_calling="",
            llm_path="/path/to/llm",
            tokenizer_path="/path/to/tokenizer",
        )

        result = self.model_manager._ModelManager__load_model( # type: ignore
            model_config, self._llm_params_fixture
        )

        assert len(self.model_manager.models) == 0
        assert result == MMOpStatus.INVALID_REQUEST

    def test_load_model_overwrites_existing_model(self):
        """Test loading model overwrites existing model with same name"""
        old_mock_llm = Mock()
        new_mock_llm = Mock()
        self.model_manager.models["test_model"] = old_mock_llm
        self.model_manager.llmFactory.create.return_value = new_mock_llm  # type: ignore

        model_config = LlmConfig(
            name="test_model",
            description="New test model",
            type="text",
            tool_calling="",
            llm_path="/new/path/to/llm",
            tokenizer_path="/new/path/to/tokenizer",
        )

        result = self.model_manager._ModelManager__load_model( # type: ignore
            model_config, self._llm_params_fixture
        )

        assert self.model_manager.models["test_model"] == new_mock_llm
        assert self.model_manager.models["test_model"] != old_mock_llm
        assert result == MMOpStatus.SUCCESS

    def test_load_model_with_empty_strings(self):
        """Test model loading with empty string values"""
        mock_llm = Mock()
        self.model_manager.llmFactory.create.return_value = mock_llm  # type: ignore

        model_config = LlmConfig(
            name="",
            description="",
            type="text",
            tool_calling="",
            llm_path="",
            tokenizer_path="",
            max_prompt_size=0,
        )

        result = self.model_manager._ModelManager__load_model( # type: ignore
            model_config, self._llm_params_fixture
        )

        call_args = self.model_manager.llmFactory.create.call_args  # type: ignore
        assert call_args[0][0] == "text"
        params = call_args[0][1]
        assert params["model_name"] == ""
        assert params["model_description"] == ""
        assert params["tool_calling"] == ""
        assert params["llm_path"] == ""
        assert params["tokenizer_path"] == ""
        assert params["max_prompt_size"] == 0
        assert params["model_type"] == "text"
        assert params["llm_params"] == self._llm_params_fixture

        assert self.model_manager.models[""] == mock_llm
        assert result == MMOpStatus.SUCCESS

    def test_load_model_factory_create_called_with_correct_params(self):
        """Test factory create is called with exactly the expected parameters"""
        mock_llm = Mock()
        self.model_manager.llmFactory.create.return_value = mock_llm  # type: ignore

        model_config = LlmConfig(
            name="param_test_model",
            description="Parameter test",
            type="custom_type",
            tool_calling="non-native",
            llm_path="/custom/llm/path",
            tokenizer_path="/custom/tokenizer/path",
            max_prompt_size=8888,
        )

        self.model_manager._ModelManager__load_model(model_config, self._llm_params_fixture)  # type: ignore

        call_args = self.model_manager.llmFactory.create.call_args  # type: ignore
        assert call_args[0][0] == "custom_type"
        params = call_args[0][1]
        assert params["model_name"] == "param_test_model"
        assert params["model_description"] == "Parameter test"
        assert params["tool_calling"] == "non-native"
        assert params["llm_path"] == "/custom/llm/path"
        assert params["tokenizer_path"] == "/custom/tokenizer/path"
        assert params["max_prompt_size"] == 8888
        assert params["model_type"] == "custom_type"
        assert params["llm_params"] == self._llm_params_fixture
        assert "server_config" in params
        assert len(params) == 9

    def test_load_model_background_tasks_none_explicitly(self):
        """Test model loading with explicitly None background tasks"""
        mock_llm = Mock()
        self.model_manager.llmFactory.create.return_value = mock_llm  # type: ignore

        model_config = LlmConfig(
            name="explicit_none_test",
            description="Test",
            type="text",
            tool_calling="",
            llm_path="/path",
            tokenizer_path="/tokenizer",
        )

        result = self.model_manager._ModelManager__load_model( # type: ignore
            model_config, self._llm_params_fixture, None
        )

        mock_llm.load_model.assert_called_once()
        assert result == MMOpStatus.SUCCESS


class TestModelManagerInitialization:
    """Test ModelManager initialization with different configurations"""

    @staticmethod
    def create_mock_server_config(llm_params: LLMParams, available_models=None, log_level="INFO"):
        """Helper function to create mock ServerConfig"""
        if available_models is None:
            available_models = []

        return ServerConfig(
            model_config_path="",
            log_level=log_level,
            available_models=available_models,
            model_tokenizer_path="",
            default_llm_params=llm_params,
        )

    def test_init_with_no_models(self, llm_params: LLMParams):
        """Test initialization when no models are configured"""
        mock_server_config = self.create_mock_server_config(llm_params=llm_params)
        model_manager = ModelManager(mock_server_config)

        assert len(model_manager.models) == 0

    def test_init_with_disabled_models(self, llm_params: LLMParams):
        """Test initialization with disabled models (should not load)"""
        disabled_model = LlmConfig(
            name="disabled_model",
            description="Disabled model",
            type="text",
            enabled=False,  # Model is disabled
            tool_calling="",
            llm_path="/path/to/llm",
            tokenizer_path="/path/to/tokenizer",
        )
        mock_server_config = self.create_mock_server_config(
            llm_params=llm_params,
            available_models=[disabled_model],
        )
        model_manager = ModelManager(mock_server_config)

        assert len(model_manager.models) == 0

    @patch("src.eiq_aaf_connector.model_manager.ModelManager.LlmFactory")
    def test_init_with_enabled_models(self, mock_llm_factory_class, llm_params: LLMParams):
        """Test initialization with enabled models"""
        enabled_model = LlmConfig(
            name="enabled_model",
            description="Enabled model",
            type="text",
            enabled=True,
            tool_calling="",
            llm_path="/path/to/llm",
            tokenizer_path="/path/to/tokenizer",
        )
        mock_server_config = self.create_mock_server_config(
            llm_params=llm_params,
            available_models=[enabled_model],
        )

        # Mock the factory instance and its create method
        mock_factory_instance = Mock()
        mock_llm = Mock()
        mock_factory_instance.create.return_value = mock_llm
        mock_llm_factory_class.return_value = mock_factory_instance

        model_manager = ModelManager(mock_server_config)

        # Verify the model was loaded
        assert len(model_manager.models) == 1
        assert "enabled_model" in model_manager.models
        mock_llm.load_model.assert_called_once()

    @patch("src.eiq_aaf_connector.model_manager.ModelManager.LlmFactory")
    def test_init_with_failed_model_load(self, mock_llm_factory_class, llm_params: LLMParams):
        """Test initialization when model loading fails"""
        model_config = LlmConfig(
            name="failing_model",
            description="Model that fails to load",
            type="text",
            enabled=True,
            tool_calling="",
            llm_path="/path/to/llm",
            tokenizer_path="/path/to/tokenizer",
        )
        mock_server_config = self.create_mock_server_config(
            llm_params=llm_params,
            available_models=[model_config],
        )

        # Mock factory to return None (simulating failure)
        mock_factory_instance = Mock()
        mock_factory_instance.create.return_value = None
        mock_llm_factory_class.return_value = mock_factory_instance

        with patch("src.eiq_aaf_connector.model_manager.ModelManager.logger") as mock_logger:
            model_manager = ModelManager(mock_server_config)

            # Verify error was logged
            mock_logger.error.assert_called_with("Couldn't load model failing_model")
            assert len(model_manager.models) == 0

    @patch("src.eiq_aaf_connector.model_manager.ModelManager.LlmFactory")
    def test_init_with_mixed_enabled_disabled_models(
        self, mock_llm_factory_class, llm_params: LLMParams
    ):
        """Test initialization with mix of enabled and disabled models"""
        enabled_model = LlmConfig(
            name="enabled_model",
            description="Enabled model",
            type="text",
            enabled=True,
            tool_calling="native",
            llm_path="/path/to/enabled",
            tokenizer_path="/path/to/tokenizer1",
        )
        disabled_model = LlmConfig(
            name="disabled_model",
            description="Disabled model",
            type="text",
            enabled=False,  # Disabled
            tool_calling="",
            llm_path="/path/to/disabled",
            tokenizer_path="/path/to/tokenizer2",
        )
        mock_server_config = self.create_mock_server_config(
            llm_params=llm_params,
            available_models=[enabled_model, disabled_model],
        )

        # Mock the factory instance and its create method
        mock_factory_instance = Mock()
        mock_llm = Mock()
        mock_factory_instance.create.return_value = mock_llm
        mock_llm_factory_class.return_value = mock_factory_instance

        model_manager = ModelManager(mock_server_config)

        # Verify only enabled model was loaded
        assert len(model_manager.models) == 1
        assert "enabled_model" in model_manager.models
        assert "disabled_model" not in model_manager.models
        mock_factory_instance.create.assert_called_once()
        mock_llm.load_model.assert_called_once()

    @patch("src.eiq_aaf_connector.model_manager.ModelManager.LlmFactory")
    def test_init_with_some_failed_loads(self, mock_llm_factory_class, llm_params: LLMParams):
        """Test initialization when some models fail to load"""
        model1 = LlmConfig(
            name="successful_model",
            description="Model that loads successfully",
            type="text",
            enabled=True,
            tool_calling="",
            llm_path="/path/to/successful",
            tokenizer_path="/path/to/tokenizer1",
        )
        model2 = LlmConfig(
            name="failing_model",
            description="Model that fails to load",
            type="text",
            enabled=True,
            tool_calling="",
            llm_path="/path/to/failing",
            tokenizer_path="/path/to/tokenizer2",
        )
        mock_server_config = self.create_mock_server_config(
            llm_params=llm_params,
            available_models=[model1, model2],
        )

        # Mock factory to return success for first model, None for second
        mock_factory_instance = Mock()
        mock_successful_llm = Mock()
        mock_factory_instance.create.side_effect = [mock_successful_llm, None]
        mock_llm_factory_class.return_value = mock_factory_instance

        with patch("src.eiq_aaf_connector.model_manager.ModelManager.logger") as mock_logger:
            model_manager = ModelManager(mock_server_config)

            # Verify only successful model was loaded
            assert len(model_manager.models) == 1
            assert "successful_model" in model_manager.models
            assert "failing_model" not in model_manager.models

            # Verify error was logged for failing model
            mock_logger.error.assert_called_with("Couldn't load model failing_model")
            mock_successful_llm.load_model.assert_called_once()
