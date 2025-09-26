import pytest
import sys
import os
from unittest.mock import Mock, patch, MagicMock

from src.eiq_aaf_connector.llm_engines.TextLlm import TextLlm
from src.eiq_aaf_connector.models.models import ChatRequest, ChatMessage, Tool, Function
import src.eiq_aaf_connector.kinara_wrapper.kinara_llm as kinara_llm
from tests.common import *


class TestTextLlm:
    
    def setup_method(self):
        with patch('src.eiq_aaf_connector.llm_engines.TextLlm.kinara_llm'):
            self.mock_llm = Mock()
            self.text_llm = TextLlm(TEST_MODEL_NAME, "description", 2047)
            self.text_llm.llm = self.mock_llm
            self.text_llm.tokenizer = Mock()
            self.text_llm.tool_parser = None
            self.text_llm._ready = False

    def test_load_model_success(self):
        """Test successful model loading"""
        
        self.text_llm.load_model()
        
        self.mock_llm.api_set_tokenizer.assert_called_once_with(None)
        self.mock_llm.api_loadmodel.assert_called_once()
        self.mock_llm.set_params.assert_called_once()
        assert self.text_llm._ready is True

    def test_unload_model_success(self):
        """Test successful model unloading"""
        self.mock_llm.api_unloadmodel.return_value = True
        
        result = self.text_llm.unload_model()
        
        self.mock_llm.api_unloadmodel.assert_called_once()
        assert result is True

    def test_unload_model_failure(self):
        """Test model unloading failure"""
        self.mock_llm.api_unloadmodel.return_value = False
        
        result = self.text_llm.unload_model()
        
        assert result is False

    def test_pre_parse_request_without_tool_parser(self):
        """Test pre-parsing request without tool parser"""
        request = ChatRequest(model=TEST_MODEL_NAME,
                              messages=[TEST_MESSAGE],
                              tools=[TEST_TOOL, TEST_TOOL_WEATHER])
        
        result = self.text_llm.pre_parse_request(request)
        
        assert result.tools == []

    def test_pre_parse_request_with_tool_parser(self):
        """Test pre-parsing request with tool parser"""
        mock_tool_parser = Mock()
        mock_request = ChatRequest(model=TEST_MODEL_NAME,
                                   messages=[TEST_MESSAGE],
                                   tools=[TEST_TOOL])
        mock_tool_parser.parse_request.return_value = mock_request
        self.text_llm.tool_parser = mock_tool_parser
        
        request = ChatRequest(model=TEST_MODEL_NAME, messages=[TEST_MESSAGE], tools=[TEST_TOOL])
        result = self.text_llm.pre_parse_request(request)
        
        mock_tool_parser.parse_request.assert_called_once_with(request)
        assert result == mock_request

    def test_post_parse_request_without_tool_parser(self):
        """Test post-parsing response without tool parser"""
        response = "Hello world"
        
        result = self.text_llm.post_parse_request(response)
        
        assert isinstance(result, ChatMessage)
        assert result.role == "assistant"
        assert result.content == "Hello world"

    def test_post_parse_request_with_tool_parser(self):
        """Test post-parsing response with tool parser"""
        mock_tool_parser = Mock()
        mock_message = ChatMessage(role="assistant", content="parsed response")
        mock_tool_parser.parse_response.return_value = mock_message
        self.text_llm.tool_parser = mock_tool_parser
        
        response = "raw response"
        result = self.text_llm.post_parse_request(response)
        
        mock_tool_parser.parse_response.assert_called_once_with(response)
        assert result == mock_message

    def test_response_generator_normal_completion(self):
        """Test response generator with normal completion"""
        token_ids = [1, 2, 3]
        self.mock_llm.api_generate_status.side_effect = [
            kinara_llm.GenerateStatus.Generating,
            kinara_llm.GenerateStatus.Generating,
            kinara_llm.GenerateStatus.Stopped
        ]
        self.mock_llm.api_get_generated_token_ids.side_effect = [[1], [2], None]
        self.mock_llm.get_performance_statistics.return_value = {}
        
        # Add twice to account for both prints and returns
        self.text_llm.tokenizer.decode.side_effect = ["Hello", "Hello", " world", " world"]
        
        with patch('time.sleep'):
            responses = list(self.text_llm.response_generator(token_ids))
        
        assert responses == ["Hello", " world"]
        self.mock_llm.api_generate_stream.assert_called_once_with(token_ids)

    def test_response_generator_error_status(self):
        """Test response generator with error status"""
        token_ids = [1, 2, 3]
        self.mock_llm.api_generate_status.return_value = kinara_llm.GenerateStatus.Error
        
        with patch('time.sleep'):
            responses = list(self.text_llm.response_generator(token_ids))
        
        assert responses == []

    def test_response_generator_abort_status(self):
        """Test response generator with abort status"""
        token_ids = [1, 2, 3]
        self.mock_llm.api_generate_status.return_value = kinara_llm.GenerateStatus.Abort
        
        with patch('time.sleep'):
            responses = list(self.text_llm.response_generator(token_ids))
        
        assert responses == []

    def test_get_full_response(self):
        """Test getting full response"""
        messages = [ChatMessage(role="user", content="Hello")]
        request = ChatRequest(model=TEST_MODEL_NAME, messages=messages, tools=[TEST_TOOL])
        
        self.text_llm.pre_parse_request = Mock(return_value=request)
        self.text_llm.tokenizer.encode_chat.return_value = [1, 2, 3]
        self.text_llm.response_generator = Mock(return_value=["Hello", " world"])
        expected_message = ChatMessage(role="assistant", content="Hello world")
        self.text_llm.post_parse_request = Mock(return_value=expected_message)
        
        result = self.text_llm.get_full_response(request)
        
        self.text_llm.pre_parse_request.assert_called_once_with(request)
        self.text_llm.tokenizer.encode_chat.assert_called_once_with(messages=messages, tools=[TEST_TOOL])
        self.text_llm.post_parse_request.assert_called_once_with("Hello world")
        assert result == expected_message

    def test_get_full_response_empty_tools(self):
        """Test getting full response with empty tools"""
        messages = [ChatMessage(role="user", content="Hello")]
        request = ChatRequest(model=TEST_MODEL_NAME, messages=messages, tools=None)
        request_with_empty_tools = ChatRequest(model=TEST_MODEL_NAME, messages=messages, tools=[])
        
        self.text_llm.pre_parse_request = Mock(return_value=request_with_empty_tools)
        self.text_llm.tokenizer.encode_chat.return_value = [1, 2, 3]
        self.text_llm.response_generator = Mock(return_value=["Response"])
        expected_message = ChatMessage(role="assistant", content="Response")
        self.text_llm.post_parse_request = Mock(return_value=expected_message)
        
        result = self.text_llm.get_full_response(request)
        
        self.text_llm.tokenizer.encode_chat.assert_called_once_with(messages=messages, tools=[])

    def test_get_default_params_sampling(self):
        """Test getting default parameters for sampling approach"""
        result = self.text_llm.get_default_params("sampling")
        
        assert result.temperature == 0.2
        assert result.top_k == 40
        assert result.top_p == 0.9
        assert result.generate_max_tokens == 512
        assert result.n_ctx == 2048
        assert result.seed == 42

    def test_get_default_params_greedy(self):
        """Test getting default parameters for greedy approach"""
        result = self.text_llm.get_default_params("greedy")
        
        assert result.temperature == 0
        assert result.top_k == 0
        assert result.top_p == 0.0
        assert result.repeat_penalty == 1.12
        assert result.repeat_last_n == 32

    def test_get_default_params_unknown_approach(self):
        """Test getting default parameters for unknown approach defaults to greedy"""
        result = self.text_llm.get_default_params("unknown")
        
        assert result.temperature == 0
        assert result.top_k == 0
        assert result.top_p == 0.0

    def test_get_default_params_contains_all_required_keys(self):
        """Test that default parameters contain all required keys"""
        result = self.text_llm.get_default_params("sampling")
        
        required_keys = [
            "generate_max_tokens", "n_ctx", "seed", "temperature", "top_k", "top_p",
            "repeat_penalty", "repeat_last_n", "n_vocab", "ngram_penalty",
            "target_token_post_mcp", "target_token_pre_mcp", "target_prompt_post_mcp",
            "target_prompt_pre_mcp", "is_model_specd", "frequency_penalty", "suppress_penalty"
        ]
        
        for key in required_keys:
            assert hasattr(result, key)

    def test_response_generator_no_tokens_generated(self):
        """Test response generator when no tokens are generated"""
        token_ids = [1, 2, 3]
        self.mock_llm.api_generate_status.side_effect = [
            kinara_llm.GenerateStatus.Generating,
            kinara_llm.GenerateStatus.Stopped
        ]
        self.mock_llm.api_get_generated_token_ids.return_value = None
        
        with patch('time.sleep'):
            responses = list(self.text_llm.response_generator(token_ids))
        
        assert responses == []

    def test_response_generator_empty_token_list(self):
        """Test response generator with empty token list"""
        token_ids = []
        self.mock_llm.api_generate_status.return_value = kinara_llm.GenerateStatus.Stopped
        
        with patch('time.sleep'):
            responses = list(self.text_llm.response_generator(token_ids))
        
        assert responses == []
        self.mock_llm.api_generate_stream.assert_called_once_with([])

    def test_get_performance_all_stats_present(self):
        """Test get_performance returns all expected statistics"""
        mock_stats = Mock()
        mock_stats.llm_load_duration = 1.5
        mock_stats.llm_first_infer_duration = 0.8
        mock_stats.llm_prompt_evaluation_duration = 0.3
        mock_stats.llm_generate_next_token_duration = 0.05
        mock_stats.llm_token_generation_time = 2.1
        mock_stats.llm_average_token_per_second = 25.4
        mock_stats.input_token_num = 100
        mock_stats.generated_token_num = 50
        
        self.mock_llm.get_performance_statistics.return_value = mock_stats
        
        result = self.text_llm.get_performance()
        
        expected_keys = [
            "llm_load_duration", 
            "llm_first_infer_duration", 
            "llm_prompt_evaluation_duration",
            "llm_generate_next_token_duration", 
            "llm_token_generation_time", 
            "llm_average_token_per_second",
            "input_token_num", 
            "generated_token_num"
        ]
        
        assert len(result) == len(expected_keys)
        for key in expected_keys:
            assert key in result
        
        assert result["llm_load_duration"] == 1.5
        assert result["llm_first_infer_duration"] == 0.8
        assert result["llm_prompt_evaluation_duration"] == 0.3
        assert result["llm_generate_next_token_duration"] == 0.05
        assert result["llm_token_generation_time"] == 2.1
        assert result["llm_average_token_per_second"] == 25.4
        assert result["input_token_num"] == 100
        assert result["generated_token_num"] == 50

    def test_get_performance_calls_llm_method(self):
        """Test that get_performance calls the correct LLM method"""
        mock_stats = Mock()
        self.mock_llm.get_performance_statistics.return_value = mock_stats
        
        self.text_llm.get_performance()
        
        self.mock_llm.get_performance_statistics.assert_called_once()

    def test_get_performance_missing_attributes(self):
        """Test get_performance when stats object is missing some attributes"""
        mock_stats = Mock()
        mock_stats.llm_load_duration = 1.0
        mock_stats.llm_first_infer_duration = 0.5
        del mock_stats.llm_prompt_evaluation_duration
        
        self.mock_llm.get_performance_statistics.return_value = mock_stats
        
        with pytest.raises(AttributeError):
            self.text_llm.get_performance()

    def test_get_performance_return_type(self):
        """Test that get_performance returns a dictionary"""
        mock_stats = Mock()
        mock_stats.llm_load_duration = 1.0
        mock_stats.llm_first_infer_duration = 0.5
        mock_stats.llm_prompt_evaluation_duration = 0.2
        mock_stats.llm_generate_next_token_duration = 0.01
        mock_stats.llm_token_generation_time = 1.5
        mock_stats.llm_average_token_per_second = 20.0
        mock_stats.input_token_num = 50
        mock_stats.generated_token_num = 25
        
        self.mock_llm.get_performance_statistics.return_value = mock_stats
        
        result = self.text_llm.get_performance()
        
        assert isinstance(result, dict)
        assert len(result) == 8


class TestTextLlmIntegration:
    """Integration tests that test real functionality without extensive mocking"""
    
    def setup_method(self):
        """Setup a real TextLlm instance for integration testing"""
        # Create a real TextLlm instance without mocking the core components
        self.text_llm = TextLlm(TEST_MODEL_NAME,
                                "Test model description",
                                max_prompt_size=2047)

    def test_initialization_properties(self):
        """Test that TextLlm initializes with correct properties"""
        assert self.text_llm.name == TEST_MODEL_NAME
        assert self.text_llm.description == "Test model description"
        assert self.text_llm._ready is False
        assert self.text_llm.tool_parser is None

    def test_get_default_params_structure_and_types(self):
        """Test that get_default_params returns properly structured parameters"""
        # Test sampling parameters
        sampling_params = self.text_llm.get_default_params("sampling")
        
        # Verify all required keys are present
        required_keys = [
            "generate_max_tokens", "n_ctx", "seed", "temperature", "top_k", "top_p",
            "repeat_penalty", "repeat_last_n", "n_vocab", "ngram_penalty",
            "target_token_post_mcp", "target_token_pre_mcp", "target_prompt_post_mcp",
            "target_prompt_pre_mcp", "is_model_specd", "frequency_penalty", "suppress_penalty"
        ]
        
        for key in required_keys:
            assert hasattr(sampling_params, key), f"Missing required key: {key}"
        
        # Verify parameter types and ranges
        assert isinstance(sampling_params.generate_max_tokens, int)
        assert sampling_params.generate_max_tokens > 0
        
        assert isinstance(sampling_params.temperature, (int, float))
        assert 0 <= sampling_params.temperature <= 2.0
        
        assert isinstance(sampling_params.top_k, int)
        assert sampling_params.top_k >= 0
        
        assert isinstance(sampling_params.top_p, (int, float))
        assert 0 <= sampling_params.top_p <= 1.0
        
        # Test greedy parameters
        greedy_params = self.text_llm.get_default_params("greedy")
        assert greedy_params.temperature == 0
        assert greedy_params.top_k == 0
        assert greedy_params.top_p == 0.0

    def test_get_default_params_consistency(self):
        """Test that get_default_params returns consistent results"""
        params1 = self.text_llm.get_default_params("sampling")
        params2 = self.text_llm.get_default_params("sampling")
        
        assert params1 == params2, "get_default_params should return consistent results"
        
        # Test that different approaches return different parameters
        sampling_params = self.text_llm.get_default_params("sampling")
        greedy_params = self.text_llm.get_default_params("greedy")
        
        assert sampling_params.temperature != greedy_params.temperature
        assert sampling_params.top_k != greedy_params.top_k
        assert sampling_params.top_p != greedy_params.top_p