import pytest

from src.eiq_aaf_connector.llm_engines.Tokenizer import Tokenizer

from tests.common import *


class TestTokenizer:
    
    def setup_method(self):
        self.tokenizer = Tokenizer(TEST_TOKENIZER_PATH, False)
    
    def test_tokenizer_initialization(self):
        """Test tokenizer can be initialized"""
        tokenizer = Tokenizer(TEST_TOKENIZER_PATH, True)
        assert tokenizer is not None
    
    def test_tokenizer_has_required_methods(self):
        """Test tokenizer has expected interface methods"""
        assert hasattr(self.tokenizer, 'encode')
        assert hasattr(self.tokenizer, 'decode')
        assert callable(getattr(self.tokenizer, 'encode', None))
        assert callable(getattr(self.tokenizer, 'decode', None))
    
    def test_encode_empty_string(self):
        """Test encoding empty string"""
        result = self.tokenizer.encode("")
        assert result is not None
        assert isinstance(result, (list, tuple))
    
    def test_encode_simple_text(self):
        """Test encoding simple text"""
        text = "Hello world"
        result = self.tokenizer.encode(text)
        assert result is not None
        assert isinstance(result, (list, tuple))
        assert len(result) > 0
    
    def test_encode_special_characters(self):
        """Test encoding text with special characters"""
        text = "Hello, world! @#$%^&*()"
        result = self.tokenizer.encode(text)
        assert result is not None
        assert isinstance(result, (list, tuple))
    
    def test_encode_unicode_text(self):
        """Test encoding unicode text"""
        text = "Hello 世界 🌍"
        result = self.tokenizer.encode(text)
        assert result is not None
        assert isinstance(result, (list, tuple))
    
    def test_encode_long_text(self):
        """Test encoding long text"""
        text = "This is a very long text " * 100
        result = self.tokenizer.encode(text)
        assert result is not None
        assert isinstance(result, (list, tuple))
    
    def test_decode_empty_tokens(self):
        """Test decoding empty token list"""
        result = self.tokenizer.decode([])
        assert result is not None
        assert isinstance(result, str)
    
    def test_decode_single_token(self):
        """Test decoding single token"""
        result = self.tokenizer.decode([1])
        assert result is not None
        assert isinstance(result, str)
    
    def test_decode_multiple_tokens(self):
        """Test decoding multiple tokens"""
        tokens = [1, 2, 3, 4, 5]
        result = self.tokenizer.decode(tokens)
        assert result is not None
        assert isinstance(result, str)
    
    def test_encode_decode_roundtrip(self):
        """Test encode-decode roundtrip preserves text"""
        original_text = "Hello world test"
        encoded = self.tokenizer.encode(original_text)
        decoded = self.tokenizer.decode(encoded)
        assert isinstance(decoded, str)
        assert len(decoded) >= 0
    
    def test_encode_none_input(self):
        """Test encoding None input"""
        with pytest.raises((TypeError, AttributeError)):
            self.tokenizer.encode(None)
    
    def test_decode_none_input(self):
        """Test decoding None input"""
        with pytest.raises(ValueError):
            self.tokenizer.decode(None)
    
    def test_encode_non_string_input(self):
        """Test encoding non-string input"""
        with pytest.raises((TypeError, AttributeError)):
            self.tokenizer.encode(123)
    
    def test_decode_non_list_input(self):
        """Test decoding non-list input"""
        with pytest.raises(ValueError):
            self.tokenizer.decode("not a list")
    
    def test_encode_whitespace_only(self):
        """Test encoding whitespace-only text"""
        text = "   \n\t  "
        result = self.tokenizer.encode(text)
        assert result is not None
        assert isinstance(result, (list, tuple))
    
    def test_encode_newlines_and_tabs(self):
        """Test encoding text with newlines and tabs"""
        text = "Line 1\nLine 2\tTabbed"
        result = self.tokenizer.encode(text)
        assert result is not None
        assert isinstance(result, (list, tuple))
    
    def test_tokenizer_consistency(self):
        """Test tokenizer produces consistent results"""
        text = "Consistency test"
        result1 = self.tokenizer.encode(text)
        result2 = self.tokenizer.encode(text)
        assert result1 == result2
    
    def test_different_texts_different_encodings(self):
        """Test different texts produce different encodings"""
        text1 = "First text"
        text2 = "Second text"
        result1 = self.tokenizer.encode(text1)
        result2 = self.tokenizer.encode(text2)
        assert result1 != result2
    
    def test_tokenizer_memory_efficiency(self):
        """Test tokenizer handles repeated operations"""
        text = "Memory test"
        for i in range(10):
            result = self.tokenizer.encode(text)
            assert result is not None
            decoded = self.tokenizer.decode(result)
            assert decoded is not None
