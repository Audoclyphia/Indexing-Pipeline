"""
Unit tests for OpenRouter LLM service.

Tests initialization, API calls, token counting, response extraction,
model fallback, and error handling.
"""
import pytest
from unittest.mock import MagicMock, patch, PropertyMock
import time

from src.services.llm.openrouter import OpenRouter


# ───────────────────────── Fixtures ─────────────────────────

@pytest.fixture
def mock_openai_client():
    """Mock OpenAI client."""
    with patch('src.services.llm.openrouter.OpenAI') as MockClient:
        mock_client = MagicMock()
        MockClient.return_value = mock_client
        yield mock_client


@pytest.fixture
def llm(mock_openai_client, tmp_path):
    """Create OpenRouter instance with mocked client."""
    log_path = tmp_path / "token_log.jsonl"
    return OpenRouter(
        model="deepseek/deepseek-v3",
        api_key="test-api-key",
        token_log_path=str(log_path),
    )


@pytest.fixture
def mock_response():
    """Create a mock OpenRouter/OpenAI response."""
    response = MagicMock()
    
    # Create mock choice
    choice = MagicMock()
    message = MagicMock()
    message.content = "This is the response"
    choice.message = message
    response.choices = [choice]
    
    # Create mock usage
    usage = MagicMock()
    usage.prompt_tokens = 100
    usage.completion_tokens = 50
    response.usage = usage
    
    return response


# ───────────────────────── Initialization Tests ─────────────────────────

class TestInitialization:
    def test_init_with_all_params(self, mock_openai_client):
        """Initialize with all parameters."""
        llm = OpenRouter(
            model="gpt-4",
            api_key="test-key",
            model_list=["gpt-4", "gpt-3.5-turbo"],
            max_tokens=1000,
            temperature=0.5,
            timeout=60.0,
        )
        
        assert llm.model == "gpt-4"
        assert llm.api_key == "test-key"
        assert llm.model_list == ["gpt-4", "gpt-3.5-turbo"]
        assert llm.max_tokens == 1000
        assert llm.temperature == 0.5
        assert llm.timeout == 60.0

    def test_init_from_env_vars(self, mock_openai_client, monkeypatch):
        """Initialize from environment variables."""
        monkeypatch.setenv("OPENROUTER_MODEL", "env-model")
        monkeypatch.setenv("OPENROUTER_API_KEY", "env-key")
        
        llm = OpenRouter()
        
        assert llm.model == "env-model"
        assert llm.api_key == "env-key"

    def test_init_raises_error_without_api_key(self, mock_openai_client):
        """Should raise error when API key is missing."""
        with patch.dict('os.environ', {}, clear=True):
            with pytest.raises(ValueError, match="OpenRouter requires an api_key"):
                OpenRouter(model="gpt-4", api_key=None)

    def test_init_raises_error_without_model(self, mock_openai_client):
        """Should raise error when model and model_list are both missing."""
        with patch.dict('os.environ', {'OPENROUTER_API_KEY': 'test-key'}, clear=True):
            with pytest.raises(ValueError, match="OpenRouter requires a model name or model_list"):
                OpenRouter(api_key="test-key", model=None, model_list=None)

    def test_init_creates_openai_client(self, mock_openai_client):
        """Should create OpenAI client with correct parameters."""
        llm = OpenRouter(
            model="gpt-4",
            api_key="test-key",
            timeout=120.0,
        )
        
        # Check that OpenAI was instantiated with correct params
        from src.services.llm.openrouter import OpenAI
        OpenAI.assert_called_once()
        call_kwargs = OpenAI.call_args.kwargs
        assert call_kwargs["base_url"] == "https://openrouter.ai/api/v1"
        assert call_kwargs["api_key"] == "test-key"
        assert call_kwargs["timeout"] == 120.0

    def test_model_list_defaults_to_single_model(self, mock_openai_client):
        """model_list should default to [model] if not provided."""
        llm = OpenRouter(model="gpt-4", api_key="test-key")
        assert llm.model_list == ["gpt-4"]


# ───────────────────────── Property Tests ─────────────────────────

class TestProperties:
    def test_repo_id_returns_model_name(self, llm):
        """repo_id should return model name for compatibility."""
        assert llm.repo_id == "deepseek/deepseek-v3"


# ───────────────────────── Token Counting Tests ─────────────────────────

class TestTokenCounting:
    def test_count_tokens_estimates_from_length(self, llm):
        """Token counting uses character-based estimation."""
        text = "a" * 400  # 400 characters
        
        tokens = llm._count_tokens("gpt-4", text)
        
        # Should be ~100 tokens (400 chars / 4 chars per token)
        assert tokens == 100

    def test_count_tokens_empty_string(self, llm):
        """Empty string should return 0 tokens."""
        tokens = llm._count_tokens("gpt-4", "")
        assert tokens == 0


# ───────────────────────── Response Extraction Tests ─────────────────────────

class TestExtractText:
    def test_extract_text_from_standard_response(self, llm, mock_response):
        """Extract text from standard OpenRouter response."""
        text = llm._extract_text_from_response(mock_response)
        assert text == "This is the response"

    def test_extract_text_from_dict_response(self, llm):
        """Extract text from dict-like response."""
        response = {
            "choices": [
                {
                    "message": {
                        "content": "Response text"
                    }
                }
            ]
        }
        
        text = llm._extract_text_from_response(response)
        assert text == "Response text"

    def test_extract_text_from_plain_text_field(self, llm):
        """Some providers use .text field instead of .message.content."""
        response = MagicMock()
        choice = MagicMock()
        choice.message = None
        choice.text = "Plain text response"
        response.choices = [choice]
        
        text = llm._extract_text_from_response(response)
        assert text == "Plain text response"

    def test_extract_text_from_list_content(self, llm):
        """Handle list-based content."""
        response = MagicMock()
        choice = MagicMock()
        message = MagicMock()
        message.content = ["Part 1", "Part 2", "Part 3"]
        choice.message = message
        response.choices = [choice]
        
        text = llm._extract_text_from_response(response)
        assert "Part 1" in text
        assert "Part 2" in text
        assert "Part 3" in text

    def test_extract_text_from_list_with_dicts(self, llm):
        """Handle list content with dict items."""
        response = MagicMock()
        choice = MagicMock()
        message = MagicMock()
        message.content = [
            {"text": "First part"},
            {"content": "Second part"},
        ]
        choice.message = message
        response.choices = [choice]
        
        text = llm._extract_text_from_response(response)
        assert "First part" in text
        assert "Second part" in text

    def test_extract_text_strips_whitespace(self, llm):
        """Should strip leading/trailing whitespace."""
        response = MagicMock()
        choice = MagicMock()
        message = MagicMock()
        message.content = "  \n  Response with spaces  \n  "
        choice.message = message
        response.choices = [choice]
        
        text = llm._extract_text_from_response(response)
        assert text == "Response with spaces"

    def test_extract_text_raises_error_on_empty_content(self, llm):
        """Should raise error when content is empty string."""
        response = MagicMock()
        choice = MagicMock()
        message = MagicMock()
        message.content = "   "  # Only whitespace
        choice.message = message
        response.choices = [choice]
        
        with pytest.raises(ValueError, match="content is empty string"):
            llm._extract_text_from_response(response)

    def test_extract_text_raises_error_on_missing_choices(self, llm):
        """Should raise error when response has no choices."""
        response = MagicMock()
        response.choices = None
        
        with pytest.raises(ValueError, match="missing choices"):
            llm._extract_text_from_response(response)

    def test_extract_text_returns_empty_string_when_no_text_found(self, llm):
        """Should return empty string when unable to extract any text."""
        response = MagicMock()
        choice = MagicMock()
        choice.message = None
        choice.text = None
        response.choices = [choice]
        
        text = llm._extract_text_from_response(response)
        assert text == ""


# ───────────────────────── Call Tests ─────────────────────────

class TestCall:
    def test_call_successful_first_model(self, llm, mock_openai_client, mock_response):
        """Successful call with first model."""
        mock_openai_client.chat.completions.create.return_value = mock_response
        
        result = llm.call("Test prompt")
        
        assert result == "This is the response"
        mock_openai_client.chat.completions.create.assert_called_once()
        
        # Check call parameters
        call_kwargs = mock_openai_client.chat.completions.create.call_args.kwargs
        assert call_kwargs["model"] == "deepseek/deepseek-v3"
        assert call_kwargs["messages"] == [{"role": "user", "content": "Test prompt"}]
        assert call_kwargs["max_tokens"] == 120000
        assert call_kwargs["temperature"] == 0.7

    def test_call_records_success_stats(self, llm, mock_openai_client, mock_response):
        """Should record success statistics."""
        mock_openai_client.chat.completions.create.return_value = mock_response
        
        llm.call("Test prompt")
        
        stats = llm._accumulated_stats
        assert stats["call_count"] == 1
        assert stats["success_count"] == 1
        assert stats["failure_count"] == 0
        assert stats["prompt_tokens"] == 100
        assert stats["completion_tokens"] == 50
        assert stats["total_tokens"] == 150

    def test_call_fallback_on_402_error(self, llm, mock_openai_client, mock_response):
        """Should fallback to next model on 402 Payment Required error."""
        llm.model_list = ["model1", "model2", "model3"]
        
        # First two models fail with 402, third succeeds
        mock_openai_client.chat.completions.create.side_effect = [
            Exception("402: Payment Required"),
            Exception("402: Payment Required"),
            mock_response,
        ]
        
        result = llm.call("Test prompt")
        
        assert result == "This is the response"
        assert mock_openai_client.chat.completions.create.call_count == 3

    def test_call_raises_on_non_402_error(self, llm, mock_openai_client):
        """Should raise exception immediately on non-402 errors."""
        mock_openai_client.chat.completions.create.side_effect = Exception("500: Server Error")
        
        with pytest.raises(Exception, match="500: Server Error"):
            llm.call("Test prompt")

    def test_call_raises_when_all_models_fail_with_402(self, llm, mock_openai_client):
        """Should raise last exception when all models fail with 402."""
        llm.model_list = ["model1", "model2"]
        
        last_error = Exception("402: Payment Required - model2")
        mock_openai_client.chat.completions.create.side_effect = [
            Exception("402: Payment Required - model1"),
            last_error,
        ]
        
        with pytest.raises(Exception):
            llm.call("Test prompt")

    def test_call_records_failure_stats(self, llm, mock_openai_client):
        """Should record failure statistics."""
        mock_openai_client.chat.completions.create.side_effect = Exception("Test error")
        
        try:
            llm.call("Test prompt")
        except Exception:
            pass
        
        stats = llm._accumulated_stats
        assert stats["call_count"] == 1
        assert stats["success_count"] == 0
        assert stats["failure_count"] == 1
        assert "Test error" in stats["errors"]

    def test_call_handles_missing_usage_info(self, llm, mock_openai_client):
        """Should handle response without usage information."""
        response = MagicMock()
        choice = MagicMock()
        message = MagicMock()
        message.content = "Response"
        choice.message = message
        response.choices = [choice]
        response.usage = None  # No usage info
        
        mock_openai_client.chat.completions.create.return_value = response
        
        result = llm.call("Test prompt")
        
        assert result == "Response"
        # Should not crash when usage is None

    def test_call_with_custom_temperature(self, mock_openai_client, tmp_path):
        """Should use custom temperature."""
        llm = OpenRouter(
            model="gpt-4",
            api_key="test-key",
            temperature=0.2,
            token_log_path=str(tmp_path / "log.jsonl"),
        )
        
        response = MagicMock()
        choice = MagicMock()
        message = MagicMock()
        message.content = "Response"
        choice.message = message
        response.choices = [choice]
        response.usage = None
        
        mock_openai_client.chat.completions.create.return_value = response
        
        llm.call("Test")
        
        call_kwargs = mock_openai_client.chat.completions.create.call_args.kwargs
        assert call_kwargs["temperature"] == 0.2

    def test_call_with_custom_max_tokens(self, mock_openai_client, tmp_path):
        """Should use custom max_tokens."""
        llm = OpenRouter(
            model="gpt-4",
            api_key="test-key",
            max_tokens=5000,
            token_log_path=str(tmp_path / "log.jsonl"),
        )
        
        response = MagicMock()
        choice = MagicMock()
        message = MagicMock()
        message.content = "Response"
        choice.message = message
        response.choices = [choice]
        response.usage = None
        
        mock_openai_client.chat.completions.create.return_value = response
        
        llm.call("Test")
        
        call_kwargs = mock_openai_client.chat.completions.create.call_args.kwargs
        assert call_kwargs["max_tokens"] == 5000


# ───────────────────────── Integration Tests ─────────────────────────

class TestIntegration:
    def test_full_flow_with_stats_tracking(self, llm, mock_openai_client, mock_response, tmp_path):
        """Test full flow including stats tracking and flushing."""
        mock_openai_client.chat.completions.create.return_value = mock_response
        
        # Make multiple calls
        llm.call("Prompt 1")
        llm.call("Prompt 2")
        
        # Flush stats
        result = llm.flush_stats(files=5, nodes=100, relations=50, total_time=10.5)
        
        assert result["call_count"] == 2
        assert result["success_count"] == 2
        assert result["total_tokens"] == 300  # (100+50) * 2
        # Note: flush_stats doesn't return files/nodes/relations, only logs them
        assert "models_used" in result

    def test_fallback_with_stats_tracking(self, llm, mock_openai_client, mock_response):
        """Test model fallback records stats for failed attempts."""
        llm.model_list = ["model1", "model2"]
        
        mock_openai_client.chat.completions.create.side_effect = [
            Exception("402: Payment Required"),
            mock_response,
        ]
        
        llm.call("Test")
        
        stats = llm._accumulated_stats
        assert stats["call_count"] == 2  # Both attempts counted
        assert stats["success_count"] == 1  # Only second succeeded
        assert stats["failure_count"] == 1  # First failed


# ───────────────────────── Edge Cases Tests ─────────────────────────

class TestEdgeCases:
    def test_empty_prompt(self, llm, mock_openai_client, mock_response):
        """Should handle empty prompt."""
        mock_openai_client.chat.completions.create.return_value = mock_response
        
        result = llm.call("")
        
        assert result == "This is the response"

    def test_very_long_prompt(self, llm, mock_openai_client, mock_response):
        """Should handle very long prompts."""
        long_prompt = "a" * 100000
        mock_openai_client.chat.completions.create.return_value = mock_response
        
        result = llm.call(long_prompt)
        
        assert result == "This is the response"

    def test_unicode_prompt(self, llm, mock_openai_client, mock_response):
        """Should handle unicode characters in prompt."""
        unicode_prompt = "测试 🎉 Тест"
        mock_openai_client.chat.completions.create.return_value = mock_response
        
        result = llm.call(unicode_prompt)
        
        assert result == "This is the response"

    def test_response_with_newlines(self, llm, mock_openai_client):
        """Should preserve newlines in response."""
        response = MagicMock()
        choice = MagicMock()
        message = MagicMock()
        message.content = "Line 1\nLine 2\nLine 3"
        choice.message = message
        response.choices = [choice]
        response.usage = None
        
        mock_openai_client.chat.completions.create.return_value = response
        
        result = llm.call("Test")
        
        assert result == "Line 1\nLine 2\nLine 3"

    def test_latency_tracking(self, llm, mock_openai_client, mock_response):
        """Should track latency for each call."""
        mock_openai_client.chat.completions.create.return_value = mock_response
        
        with patch('time.time', side_effect=[0, 1.5]):  # 1.5 seconds elapsed
            llm.call("Test")
        
        stats = llm._accumulated_stats
        assert stats["latency_ms"] == 1500  # 1.5 seconds = 1500 ms
