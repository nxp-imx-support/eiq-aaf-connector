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
from unittest.mock import Mock, patch

import pytest

from src.eiq_aaf_connector.llm_engines.ToolParsers import (
    NativeToolParser,
    NonNativeParser,
    ToolParser,
    ToolParserFactory,
)
from src.eiq_aaf_connector.models.models import ChatMessage, ChatMessageToolCall, ChatRequest
from tests.common.test_setup import TEST_TOOL


# Mock classes for testing
class MockChatRequest(ChatRequest):
    def __init__(self, messages=None, tools=None):
        super().__init__(model="test_model",
                         messages=messages or [ChatMessage(role="user", content="Test message")],
                         tools=tools or [])

class TestNonNativeParser:
    
    def setup_method(self):
        self.parser = NonNativeParser()
    
    def test_parse_request_with_tools(self):
        """Test parsing request with tools adds system prompt"""
        mock_message = ChatMessage(role="system", content="Original content")
        
        request = MockChatRequest(
            messages=[mock_message],
            tools=[TEST_TOOL]
        )
        
        result = self.parser.parse_request(request)
        
        assert isinstance(result.messages[0].content, str)
        assert NonNativeParser.SYS_PROMPT_ADDON in result.messages[0].content
        assert "Original content" in result.messages[0].content
        assert result.tools == []
    
    def test_parse_request_without_tools(self):
        """Test parsing request without tools doesn't modify content"""
        mock_message = ChatMessage(role="user", content="Original content")
        
        request = MockChatRequest(messages=[mock_message], tools=[])
        original_content = mock_message.content
        
        result = self.parser.parse_request(request)
        
        assert mock_message.content == original_content
        assert result == request
    
    @patch('src.eiq_aaf_connector.llm_engines.ToolParsers.ChatMessage')
    def test_parse_response_valid_json(self, mock_chat_message):
        """Test parsing valid JSON tool call response"""
        mock_instance = Mock()
        mock_chat_message.return_value = mock_instance
        
        response = '{"name": "test_function", "arguments": {"param": "value"}}'
        
        result = self.parser.parse_response(response)
        
        expected_tool_call = {"name": "test_function", "arguments": json.dumps({"param": "value"})}
        mock_chat_message.assert_called_once_with(
            role="assistant", 
            content="", 
            tool_calls=[ChatMessageToolCall.model_validate({"function": expected_tool_call})]
        )
        assert result == mock_instance
    
    @patch('src.eiq_aaf_connector.llm_engines.ToolParsers.ChatMessage')
    def test_parse_response_invalid_json(self, mock_chat_message, caplog):
        """Test parsing invalid JSON falls back to chat response"""
        mock_instance = Mock()
        mock_chat_message.return_value = mock_instance
        
        response = "This is not JSON"

        caplog.set_level(logging.DEBUG)
        
        result = self.parser.parse_response(response)
        
        mock_chat_message.assert_called_once_with(role="assistant", content=response)
        assert result == mock_instance
        assert "Didn't find tool call. Falling back to chat response" in caplog.text
    
    @patch('src.eiq_aaf_connector.llm_engines.ToolParsers.ChatMessage')
    def test_parse_response_json_with_backslashes(self, mock_chat_message):
        """Test parsing JSON with backslashes"""
        mock_instance = Mock()
        mock_chat_message.return_value = mock_instance
        
        response = '{\\"name\\": \\"test_function\\", \\"arguments\\": {\\"param\\": \\"value\\"}}'
        
        result = self.parser.parse_response(response)
        
        expected_tool_call = {"name": "test_function", "arguments": json.dumps({"param": "value"})}
        mock_chat_message.assert_called_once_with(
            role="assistant", 
            content="", 
            tool_calls=[ChatMessageToolCall.model_validate({"function": expected_tool_call})]
        )
        assert result == mock_instance


class TestNativeToolParser:
    
    def setup_method(self):
        self.parser = NativeToolParser()
    
    def test_parse_request_unchanged(self):
        """Test that native parser doesn't modify request"""
        request = MockChatRequest()
        result = self.parser.parse_request(request)
        assert result == request
    
    @patch('src.eiq_aaf_connector.llm_engines.ToolParsers.ToolParser.parse_response')
    def test_parse_response_with_tool_tags(self, mock_super_parse):
        """Test parsing response with tool call tags"""
        mock_result = Mock()
        mock_super_parse.return_value = mock_result
        
        response = 'Some text <tool_call>{"name": "test", "args": {}}</tool_call> more text'
        
        result = self.parser.parse_response(response)
        
        mock_super_parse.assert_called_once_with('{"name": "test", "args": {}}')
        assert result == mock_result
    
    @patch('src.eiq_aaf_connector.llm_engines.ToolParsers.ToolParser.parse_response')
    def test_parse_response_without_tool_tags(self, mock_super_parse):
        """Test parsing response without tool call tags"""
        mock_result = Mock()
        mock_super_parse.return_value = mock_result
        
        response = 'Regular response without tool calls'
        
        result = self.parser.parse_response(response)
        
        mock_super_parse.assert_called_once_with(response)
        assert result == mock_result
    
    @patch('src.eiq_aaf_connector.llm_engines.ToolParsers.ToolParser.parse_response')
    def test_parse_response_multiline_tool_call(self, mock_super_parse):
        """Test parsing multiline tool call"""
        mock_result = Mock()
        mock_super_parse.return_value = mock_result
        
        response = '''Text before
        <tool_call>
        {
            "name": "test_function",
            "arguments": {
                "param1": "value1",
                "param2": "value2"
            }
        }
        </tool_call>
        Text after'''
        
        expected_tool_call = '''
        {
            "name": "test_function",
            "arguments": {
                "param1": "value1",
                "param2": "value2"
            }
        }
        '''
        
        result = self.parser.parse_response(response)
        
        mock_super_parse.assert_called_once_with(expected_tool_call)
        assert result == mock_result
    
    def test_tool_tags_configuration(self):
        """Test that tool tags are properly configured"""
        assert self.parser.tool_start_tag == "<tool_call>"
        assert self.parser.tool_end_tag == "</tool_call>"


class TestToolParserFactory:
    
    def setup_method(self):
        self.factory = ToolParserFactory()
    
    def test_create_non_native_parser(self):
        """Test creating non-native parser"""
        parser = self.factory.create("non-native")
        assert isinstance(parser, NonNativeParser)
    
    def test_create_native_parser(self):
        """Test creating native parser"""
        parser = self.factory.create("native")
        assert isinstance(parser, NativeToolParser)
    
    def test_create_invalid_type(self):
        """Test creating parser with invalid type returns None"""
        parser = self.factory.create("invalid")
        assert parser is None
    
    def test_create_empty_string(self):
        """Test creating parser with empty string returns None"""
        parser = self.factory.create("")
        assert parser is None
    
    def test_create_none_type(self):
        """Test creating parser with None type returns None"""
        parser = self.factory.create(None) # type: ignore
        assert parser is None
    
    @patch('src.eiq_aaf_connector.llm_engines.ToolParsers.NonNativeParser.__init__')
    def test_create_with_exception(self, mock_init, caplog):
        """Test factory handles exceptions during creation"""
        mock_init.side_effect = Exception("Test exception")
        
        parser = self.factory.create("non-native")
        
        assert parser is None
        caplog.set_level(logging.DEBUG)
        assert "Error instantiating ToolParser" in caplog.text
        assert "Test exception" in caplog.text


class TestToolParserAbstractBase:
    
    def test_tool_parser_is_abstract(self):
        """Test that ToolParser cannot be instantiated directly"""
        with pytest.raises(TypeError):
            ToolParser() # type: ignore
    
    def test_parse_request_is_abstract(self):
        """Test that parse_request is abstract method"""
        # This is implicitly tested by the fact that concrete classes must implement it
        assert hasattr(ToolParser, 'parse_request')
        assert getattr(ToolParser.parse_request, '__isabstractmethod__', False)
    
    @patch('src.eiq_aaf_connector.llm_engines.ToolParsers.ChatMessage')
    @patch('builtins.print')
    def test_base_parse_response_valid_json(self, mock_print, mock_chat_message):
        """Test base class parse_response with valid JSON"""
        # Create a concrete implementation to test base parse_response
        parser = NonNativeParser()
        mock_instance = Mock()
        mock_chat_message.return_value = mock_instance
        
        response = '{"name": "test_func", "arguments": {"key": "value"}}'
        
        # Call the base class method directly
        result = ToolParser.parse_response(parser, response)
        
        expected_tool_call = {"name": "test_func", "arguments": json.dumps({"key": "value"})}
        mock_chat_message.assert_called_once_with(
            role="assistant", 
            content="", 
            tool_calls=[ChatMessageToolCall.model_validate({"function": expected_tool_call})]
        )
        assert result == mock_instance
    
    @patch('src.eiq_aaf_connector.llm_engines.ToolParsers.ChatMessage')
    def test_base_parse_response_invalid_json(self, mock_chat_message, caplog):
        """Test base class parse_response with invalid JSON"""
        parser = NonNativeParser()
        mock_instance = Mock()
        mock_chat_message.return_value = mock_instance
        
        response = "Invalid JSON response"

        caplog.set_level(logging.DEBUG)
        
        result = ToolParser.parse_response(parser, response)
        
        mock_chat_message.assert_called_once_with(role="assistant", content=response)
        assert result == mock_instance
        assert len(caplog.records) == 3


class TestEdgeCases:
    
    def test_non_native_parser_sys_prompt_content(self):
        """Test that system prompt addon contains expected instructions"""
        addon = NonNativeParser.SYS_PROMPT_ADDON
        
        assert "expert in composing functions" in addon
        assert "function calls in your response" in addon
        assert '{"name": "function_name"' in addon
        assert "tool:" in addon
        assert "status" in addon
    
    @patch('src.eiq_aaf_connector.llm_engines.ToolParsers.ChatMessage')
    @patch('builtins.print')
    def test_parse_response_empty_string(self, mock_print, mock_chat_message):
        """Test parsing empty string response"""
        parser = NonNativeParser()
        mock_instance = Mock()
        mock_chat_message.return_value = mock_instance
        
        result = parser.parse_response("")
        
        mock_chat_message.assert_called_once_with(role="assistant", content="")
        assert result == mock_instance
    
    @patch('src.eiq_aaf_connector.llm_engines.ToolParsers.ChatMessage')
    @patch('builtins.print')
    def test_parse_response_malformed_json(self, mock_print, mock_chat_message):
        """Test parsing malformed JSON"""
        parser = NonNativeParser()
        mock_instance = Mock()
        mock_chat_message.return_value = mock_instance
        
        response = '{"name": "test", "arguments": {'
        
        result = parser.parse_response(response)
        
        mock_chat_message.assert_called_once_with(role="assistant", content=response)
        assert result == mock_instance
    
    def test_native_parser_no_closing_tag(self):
        """Test native parser with missing closing tag"""
        parser = NativeToolParser()
        
        with patch('src.eiq_aaf_connector.llm_engines.ToolParsers.ToolParser.parse_response') as mock_super:
            mock_super.return_value = Mock()
            response = 'Text <tool_call>{"name": "test"} no closing tag'
            
            parser.parse_response(response)
            
            # Should call super with original response since no complete tag pair found
            mock_super.assert_called_once_with(response)
    
    def test_native_parser_multiple_tool_calls(self):
        """Test native parser with multiple tool call tags (should match first)"""
        parser = NativeToolParser()
        
        with patch('src.eiq_aaf_connector.llm_engines.ToolParsers.ToolParser.parse_response') as mock_super:
            mock_super.return_value = Mock()
            response = '<tool_call>{"name": "first"}</tool_call> text <tool_call>{"name": "second"}</tool_call>'
            
            parser.parse_response(response)
            
            # Should extract only the first tool call
            mock_super.assert_called_once_with('{"name": "first"}')
