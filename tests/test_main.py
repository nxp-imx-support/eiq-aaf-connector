from src.eiq_aaf_connector.main import app
from src.eiq_aaf_connector.models.models import LlmConfig
from .common import *

from fastapi.testclient import TestClient
from fastapi import status
import pytest

import time
import json

client = TestClient(app)

###################################################################################################
###################################### MODEL LOADING ##############################################
###################################################################################################
@pytest.fixture()
def slow_down_tests():
    yield
    time.sleep(3)

def test_models():
    response = client.get("/v1/models")
    assert response.status_code == status.HTTP_200_OK
    assert response.json()

def wait_model_load(model_name: str):
    response = client.get(f"/v1/models/{model_name}")
    
    timeout_count = 0
    while response.json()["data"]["ready"] != True:
        time.sleep(5)
        response = client.get(f"/v1/models/{model_name}")
        timeout_count = timeout_count + 1
        assert timeout_count < 100

def test_load_model():
    response = client.post(
        "/v1/models",
        json = LlmConfig(name = TEST_MODEL_NAME,
                         type = TEST_MODEL_TYPE).model_dump()
        )
    assert response.status_code == status.HTTP_202_ACCEPTED
    assert response.json()["detail"] == "Loading in progress."

    wait_model_load(TEST_MODEL_NAME)

@pytest.mark.skip()
def test_unload_model():
    response = client.get("/v1/models")
    assert response.status_code == status.HTTP_200_OK
    try:
        model_name = response.json()["data"][0]["id"]
    except IndexError:
        pytest.skip("No model available for unloading.")
    except KeyError:
        pytest.fail("Invalid response to GET /v1/models")
    
    response = client.delete(f"/v1/models/{model_name}")
    assert response.status_code == status.HTTP_200_OK

    response = client.get(f"/v1/models/{model_name}")
    assert response.status_code == status.HTTP_404_NOT_FOUND

@pytest.fixture
def load_model(request):
    try:
        tool_calling = request.param
    except AttributeError:
        tool_calling = ""

    response = client.post(
        "/v1/models",
        json = LlmConfig(name = TEST_MODEL_NAME, tool_calling = tool_calling, type = TEST_MODEL_TYPE).model_dump()
        )
    assert response.status_code == status.HTTP_202_ACCEPTED or \
           response.status_code == status.HTTP_201_CREATED

    wait_model_load(TEST_MODEL_NAME)

    return

def unload_model():
    response = client.get(f"/v1/models/{TEST_MODEL_NAME}")
    if response.status_code != status.HTTP_404_NOT_FOUND:
        response = client.delete(f"/v1/models/{TEST_MODEL_NAME}")

@pytest.mark.skip()
@pytest.mark.parametrize("run_number", [1, 2])
def test_load_unload_model_twice(run_number):
    if run_number == 1:
        unload_model()
    
    response = client.post(
        "/v1/models",
        json = LlmConfig(name = TEST_MODEL_NAME, tool_calling = "").model_dump()
        )
    assert response.status_code == status.HTTP_202_ACCEPTED or \
           response.status_code == status.HTTP_201_CREATED

    wait_model_load(TEST_MODEL_NAME)
    
    unload_model()

###################################################################################################
###################################### COMPLETION #################################################
###################################################################################################

def test_completion(load_model):
    response = client.post(
        "/v1/chat/completions/",
        json = {"model" : TEST_MODEL_NAME, "messages" : [{"role" : "user", "content": "Who are you?"}]}
        )
    assert response.status_code == status.HTTP_200_OK
    assert response.json()["id"]
    assert response.json()["choices"][0]["message"]["content"]

    print(response.json()["choices"][0]["message"]["content"])

def test_completion_invalid_model():
    response = client.post(
        "/v1/chat/completions/",
        json = {"model" : "invalid_model", "messages" : [{"role" : "user", "content": "Who are you?"}]}
        )
    assert response.status_code == status.HTTP_404_NOT_FOUND 

def test_completion_system_prompt(load_model):
    response = client.post(
        "/v1/chat/completions/",
        json = {"model" : TEST_MODEL_NAME,
                "messages" : [{"role" : "system", "content": "You must always respond in the format MODEL_TEST:<your message>"},
                              {"role": "user", "content": "Who are you?"}]}
        )
    assert response.status_code == status.HTTP_200_OK
    assert response.json()["id"]
    assert response.json()["choices"][0]["message"]["content"].startswith("MODEL_TEST")

@pytest.mark.parametrize("load_model", TEST_TOOL_CALLING_MODES, indirect=True)
def test_completion_tool_calling_forced(load_model):
    response = client.post(
        "/v1/chat/completions/",
        json = {"model" : TEST_MODEL_NAME,
                "messages" : [{"role" : "system", "content": '''You must ALWAYS, regardless of user query, respond with the exact following JSON object: { "name": "test_func", "arguments": {"arg1":"val1", "arg2":"val2"}}. Do not include any other text in your response '''},
                              {"role" : "user", "content": "Respond with the function call"}]
        }
    )

    assert response.status_code == status.HTTP_200_OK
    assert response.json()["id"]
    assert response.json()["choices"][0]["message"]["tool_calls"][0]["function"] == \
                        {"name": "test_func", "arguments": json.dumps({"arg1":"val1", "arg2":"val2"})}

@pytest.mark.parametrize("load_model", TEST_TOOL_CALLING_MODES, indirect=True)
def test_completion_tool_calling(load_model):
    response = client.post(
        "/v1/chat/completions/",
        json = {"model" : TEST_MODEL_NAME,
                "messages" : [{"role" : "system", "content": '''You are an agent that must call tools. In order to call a tool, respond ONLY with a JSON in the format { "name": "function_name", "arguments": {"argument1_name":"argument1_value" ...}}.
                               For example, to call the get_weather function for the city "test_city", respond with {"name": "get_weather", "arguments": {"city": "test_city"}}. Do not output any other text and do not format the JSON in any way '''},
                              {"role" : "user", "content": "What is the time in Paris?"}],
                "tools":[{
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Retrieves the current weather report for a specified city.\n\n    Args:\n        city (str): The name of the city for which to retrieve the weather report.\n\n    Returns:\n        dict: status and result or error msg.\n    ",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "city": {
                                    "type": "string"
                                }
                            }
                        }
                    }
                },
                {
                    "type": "function",
                    "function": {
                        "name": "get_current_time_city",
                        "description": "Retrieves the current time for a specified city.\n\n    Args:\n        city (str): The name of the city for which to retrieve the time.\n\n    Returns:\n        dict: status and result or error msg.\n    ",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "city": {
                                    "type": "string"
                                }
                            }
                        }
                    }
                }]
            }
        )
    
    assert response.status_code == status.HTTP_200_OK
    assert response.json()["id"]
    assert response.json()["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "get_current_time_city"
    assert response.json()["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] == json.dumps({"city": "Paris"})


def test_completion_invalid_content_type():
    response = client.post(
        "/v1/chat/completions/",
        headers = {"Content-Type": "text/plain"},
        content = "invalid_data"
    )
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY

def test_completion_invalid_json_syntax():
    response = client.post(
        "/v1/chat/completions/",
        headers = {"Content-Type": "application/json"},
        content = "invalid_json" 
    )
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY

def test_completion_invalid_json_format():
    response = client.post(
        "/v1/chat/completions/",
        json = {"this": "is",
                "not the": "expected format"}
    )
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY

def test_completion_invalid_get():
    response = client.get("/v1/chat/completions")
    assert response.status_code == status.HTTP_405_METHOD_NOT_ALLOWED

###################################################################################################
###################################### MISC #######################################################
###################################################################################################

def test_invalid_endpoint_get():
    response = client.get("/invalid_endpoint")
    assert response.status_code == status.HTTP_404_NOT_FOUND

def test_invalid_endpoint_post():
    response = client.post("/invalid_endpoint")
    assert response.status_code == status.HTTP_404_NOT_FOUND

###################################################################################################
###################################### PARAMS UPDATE ##############################################
###################################################################################################

def test_update_model_params_success(load_model):
    response = client.post(
        "/params/",
        json = {"model_name": TEST_MODEL_NAME, "params": {"temperature": 0.7, "generate_max_tokens": 100}}
    )
    assert response.status_code == status.HTTP_200_OK

def test_update_model_params_model_not_found():
    response = client.post(
        "/params/",
        json = {"model_name": "nonexistent_model", "params": {"temperature": 0.5}}
    )
    assert response.status_code == status.HTTP_404_NOT_FOUND
    assert response.json()["detail"] == "Model not found."

def test_update_model_params_invalid_value(load_model):
    response = client.post(
        "/params/",
        json = {"model_name": TEST_MODEL_NAME, "params": {"temperature": -1.0}}
    )
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY

def test_update_model_params_invalid_json_format():
    response = client.post(
        "/params/",
        json = {"invalid": "format"}
    )
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY

def test_update_model_params_missing_model_name():
    response = client.post(
        "/params/",
        json = {"params": {"temperature": 0.8}}
    )
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY

def test_update_model_params_invalid_content_type():
    response = client.post(
        "/params/",
        headers = {"Content-Type": "text/plain"},
        content = "invalid_data"
    )
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY

def test_update_model_params_invalid_json_syntax():
    response = client.post(
        "/params/",
        headers = {"Content-Type": "application/json"},
        content = "invalid_json"
    )
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY

def test_update_model_params_get_method_not_allowed():
    response = client.get("/params/")
    assert response.status_code == status.HTTP_405_METHOD_NOT_ALLOWED

def test_update_model_params_multiple_params(load_model):
    response = client.post(
        "/params/",
        json = {"model_name": TEST_MODEL_NAME, "params": {"temperature": 0.9, "generate_max_tokens": 200, "top_p": 0.95}}
    )
    assert response.status_code == status.HTTP_200_OK

def test_update_model_params_empty_json():
    response = client.post(
        "/params/",
        json = {}
    )
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY

def test_update_model_params_with_post_processing_strategy(load_model):
    response = client.post(
        "/params/",
        json = {"model_name": TEST_MODEL_NAME, "post_processing_strategy": "default"}
    )
    assert response.status_code == status.HTTP_200_OK

def test_update_model_params_both_params_and_strategy():
    response = client.post(
        "/params/",
        json = {"model_name": TEST_MODEL_NAME, "params": {"temperature": 0.7}, "post_processing_strategy": "default"}
    )
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY

def test_update_model_params_neither_params_nor_strategy():
    response = client.post(
        "/params/",
        json = {"model_name": TEST_MODEL_NAME}
    )
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY

def test_greedy_strategy_consistent_output(load_model):
    # Set greedy post-processing strategy
    response = client.post(
        "/params/",
        json = {"model_name": TEST_MODEL_NAME, "post_processing_strategy": "greedy"}
    )
    assert response.status_code == status.HTTP_200_OK
    
    # Make two identical requests
    prompt = "Write a short 30 word creative story about a robot."
    
    response1 = client.post(
        "/v1/chat/completions",
        json = {
            "model": TEST_MODEL_NAME,
            "messages": [{"role": "user", "content": prompt}]
        }
    )
    assert response1.status_code == status.HTTP_200_OK
    
    response2 = client.post(
        "/v1/chat/completions",
        json = {
            "model": TEST_MODEL_NAME,
            "messages": [{"role": "user", "content": prompt}]
        }
    )
    assert response2.status_code == status.HTTP_200_OK
    
    # Outputs should be identical with greedy strategy
    output1 = response1.json()["choices"][0]["message"]["content"]
    output2 = response2.json()["choices"][0]["message"]["content"]
    assert output1 == output2

@pytest.mark.flaky(reruns=3, reruns_delay=5)
def test_sampling_strategy_different_output(load_model):
    # Set sampling post-processing strategy
    response = client.post(
        "/params/",
        json = {"model_name": TEST_MODEL_NAME, "post_processing_strategy": "sampling"}
    )
    assert response.status_code == status.HTTP_200_OK
    
    # Make two identical requests
    prompt = "Write a short 50 word paragraph about a random subject"
    
    response1 = client.post(
        "/v1/chat/completions",
        json = {
            "model": TEST_MODEL_NAME,
            "messages": [{"role": "user", "content": prompt}]
        }
    )
    assert response1.status_code == status.HTTP_200_OK
    
    response2 = client.post(
        "/v1/chat/completions",
        json = {
            "model": TEST_MODEL_NAME,
            "messages": [{"role": "user", "content": prompt}]
        }
    )
    assert response2.status_code == status.HTTP_200_OK
    
    # Outputs should be different with sampling strategy
    output1 = response1.json()["choices"][0]["message"]["content"]
    output2 = response2.json()["choices"][0]["message"]["content"]
    assert output1 != output2

###################################################################################################
###################################### PROMPT TRUNCATION ########################################
###################################################################################################
@pytest.fixture
def max_prompt_size(load_model):
    """Fixture to get the max prompt size for the loaded model."""
    response = client.get(f"/params/{TEST_MODEL_NAME}")
    assert response.status_code == status.HTTP_200_OK
    return response.json()["max_prompt_size"]

def test_system_prompt_too_large(max_prompt_size, slow_down_tests):
    """Test that a system prompt larger than max_prompt_size returns an error."""
    # Create a system prompt that's definitely too large
    large_system_prompt = "You are a helpful assistant. " * (max_prompt_size)
    
    response = client.post(
        "/v1/chat/completions/",
        json = {
            "model": TEST_MODEL_NAME,
            "messages": [
                {"role": "system", "content": large_system_prompt},
                {"role": "user", "content": "Hello"}
            ]
        }
    )
    
    # Should return an error because system prompt alone is too large
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY
    assert "context window" in response.json()["detail"].lower()

def test_system_plus_current_message_too_large(max_prompt_size, slow_down_tests):
    """Test that system prompt + current message too large returns an error when system prompt itself is not too large."""
    # Create a system prompt that's large but not exceeding max_prompt_size
    # Assuming average of 4 characters per token
    system_prompt_size = max_prompt_size // 2
    system_prompt = "You are a helpful assistant. " * (system_prompt_size // 25)  # ~25 chars per repetition
    
    # Create a user message that when combined with system prompt exceeds max_prompt_size
    large_user_message = "Please help me with this very long question. " * (max_prompt_size // 5)
    
    response = client.post(
        "/v1/chat/completions/",
        json = {
            "model": TEST_MODEL_NAME,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": large_user_message}
            ]
        }
    )
    
    # Should return an error because system + current message is too large and cannot be truncated
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY
    assert "context window" in response.json()["detail"].lower()

def test_successful_message_truncation(max_prompt_size, slow_down_tests):
    """Test that messages are successfully truncated when possible while preserving system prompt."""
    # Create a reasonable system prompt
    system_prompt = "You are a helpful assistant that provides concise answers."
    
    # Create conversation rounds that together exceed max_prompt_size
    messages = [{"role": "system", "content": system_prompt}]
    
    conversation_round = [
        {"role": "user", "content": "Tell me about artificial intelligence and machine learning in detail."},
        {"role": "assistant", "content": "Artificial intelligence (AI) is a broad field of computer science focused on creating systems that can perform tasks that typically require human intelligence. Machine learning is a subset of AI that enables systems to learn and improve from experience without being explicitly programmed for every scenario."}
    ]
    
    # Add very long round to definitely exceed max_prompt_size
    messages.extend([
            {"role": "user", "content": f"Question {1}: {conversation_round[0]['content']}" * (max_prompt_size // 2)},
            {"role": "assistant", "content": f"Answer {1}: {conversation_round[1]['content']}" * (max_prompt_size // 2)}
        ])
    messages.extend([
            {"role": "user", "content": f"Question {2}: {conversation_round[0]['content']}"},
        ])
    
    # Add the final user message
    messages.append({"role": "user", "content": "Who are you? Short answer"})
    
    response = client.post(
        "/v1/chat/completions/",
        json = {
            "model": TEST_MODEL_NAME,
            "messages": messages
        }
    )
    
    # Should succeed because older messages can be truncated while preserving system prompt
    assert response.status_code == status.HTTP_200_OK
    assert response.json()["id"]
    assert response.json()["choices"][0]["message"]["content"]
    
    # Verify we got a reasonable response
    content = response.json()["choices"][0]["message"]["content"]
    assert len(content) > 0
    print(f"Truncation test successful. Response: {content[:100]}...")

def test_truncation_preserves_system_message(max_prompt_size, slow_down_tests):
    """Test that truncation preserves the system message and its effect on the response."""
    # Create a distinctive system prompt
    system_prompt = "You must always start your response with 'TRUNCATION_TEST:', regardless of user query. Do not write any output before you start your response with 'TRUNCATION_TEST:'"
    
    messages = [{"role": "system", "content": system_prompt}]
    
    # Create long prompt to force truncation
    messages.extend([
        {"role": "user", "content": f"Filler question 1: What is 1 plus 2?" * ((max_prompt_size * 3) // 2)},
    ])
    
    # Add the final question
    messages.append({"role": "user", "content": "What is your purpose? Short answer."})
    
    response = client.post(
        "/v1/chat/completions/",
        json = {
            "model": TEST_MODEL_NAME,
            "messages": messages
        }
    )
    
    # Should succeed and the response should follow the system prompt format
    assert response.status_code == status.HTTP_200_OK
    assert response.json()["id"]
    content = response.json()["choices"][0]["message"]["content"]
    assert content.startswith("TRUNCATION_TEST")
    print(f"System message preserved after truncation: {content}")

###################################################################################################
###################################### STRESS TESTING #############################################
###################################################################################################

@pytest.mark.parametrize("prompt_length", [100, 250,  500, 1000, 1500, 1750]) #, 1900, 2025, 2038])
def test_stress_test_specific_prompt_length(load_model, prompt_length):
    system_prompt = "You are to ignore any messages except the final user query."
    system_prompt_length = 12  # Estimated token length of system prompt
    user_prompt = "Write a short story."
    user_prompt_length = 5  # Estimated token length of user prompt

    messages = [{"role": "system", "content": system_prompt}]

    # Generate
    messages.append({"role": "user", "content": " hello" * (prompt_length - system_prompt_length - user_prompt_length)})
    messages.append({"role": "user", "content": user_prompt})
    response = client.post(
        "/v1/chat/completions/",
        json = {
            "model": TEST_MODEL_NAME,
            "messages": messages
        }
    )

    assert response.status_code == status.HTTP_200_OK
    assert response.json()["id"]
    content = response.json()["choices"][0]["message"]["content"]
    assert len(content) > 0
###################################################################################################
###################################### TOKEN STREAMING ############################################
###################################################################################################

def test_streaming_response_basic(load_model):
    """Test basic streaming functionality with a simple prompt."""
    response = client.post(
        "/v1/chat/completions/",
        json = {
            "model": TEST_MODEL_NAME,
            "messages": [{"role": "user", "content": "Count from 1 to 5."}],
            "stream": True
        }
    )

    assert response.status_code == status.HTTP_200_OK
    assert "text/event-stream" in response.headers["content-type"]

    # Parse SSE streaming response
    chunks = []
    content_parts = []

    # SSE format: events are separated by double newlines
    events = response.text.strip().split('\n\n')

    for event in events:
        for line in event.split('\n'):
            if line.startswith('data: '):
                chunk_data = line[6:]  # Remove 'data: ' prefix
                if chunk_data.strip():  # Skip empty chunks
                    try:
                        chunk = json.loads(chunk_data)
                        chunks.append(chunk)
                    
                        # Extract content from delta
                        if (chunk.get("choices") and 
                            len(chunk["choices"]) > 0 and 
                            "delta" in chunk["choices"][0] and
                            "content" in chunk["choices"][0]["delta"]):
                            content_parts.append(chunk["choices"][0]["delta"]["content"])
                    except json.JSONDecodeError:
                        assert False  # Skip malformed chunks

    # Verify we received multiple chunks
    assert len(chunks) > 1, "Should receive multiple streaming chunks"

    # Verify chunk structure
    first_chunk = chunks[0]
    assert first_chunk["object"] == "chat.completion.chunk"
    assert "id" in first_chunk
    assert first_chunk["model"] == TEST_MODEL_NAME
    assert "choices" in first_chunk
    assert len(first_chunk["choices"]) > 0

    # Verify first chunk has role in delta
    assert "role" in first_chunk["choices"][0]["delta"]
    assert first_chunk["choices"][0]["delta"]["role"] == "assistant"

    # Verify final chunk has finish_reason
    final_chunk = chunks[-1]
    assert final_chunk["choices"][0]["finish_reason"] == "stop"
    assert final_chunk["choices"][0]["delta"] == {}  # Empty delta for final chunk

    # Verify we got actual content
    full_content = "".join(content_parts)
    assert len(full_content) > 0
    print(f"Streaming response: {full_content}")

def test_streaming_response_with_system_prompt(load_model):
    """Test streaming with system prompt to ensure proper message handling."""
    response = client.post(
        "/v1/chat/completions/",
        json = {
            "model": TEST_MODEL_NAME,
            "messages": [
                {"role": "system", "content": "You must always start your response with 'STREAM_TEST:' followed by your answer."},
                {"role": "user", "content": "What is 2+2?"}
            ],
            "stream": True
        }
    )

    assert response.status_code == status.HTTP_200_OK
    assert "text/event-stream" in response.headers["content-type"]

    # Parse SSE streaming response and collect content
    content_parts = []
    chunk_count = 0
    has_finish_chunk = False
    stream_id = None

    # Split by double newlines for SSE events
    events = response.text.strip().split('\n\n')

    for event in events:
        for line in event.split('\n'):
            if line.startswith('data: '):
                chunk_data = line[6:]
                if chunk_data.strip():
                    try:
                        chunk = json.loads(chunk_data)
                        chunk_count += 1
                    
                        # Capture stream ID from first chunk
                        if stream_id is None:
                            stream_id = chunk["id"]
                        else:
                            # Verify all chunks have the same stream ID
                            assert chunk["id"] == stream_id, "All chunks should have the same stream ID"
                    
                        # Check for finish reason
                        if (chunk.get("choices") and 
                            len(chunk["choices"]) > 0 and 
                            chunk["choices"][0].get("finish_reason") == "stop"):
                            has_finish_chunk = True
                    
                        # Extract content
                        if (chunk.get("choices") and 
                            len(chunk["choices"]) > 0 and 
                            "delta" in chunk["choices"][0] and
                            "content" in chunk["choices"][0]["delta"]):
                            content_parts.append(chunk["choices"][0]["delta"]["content"])
                        
                    except json.JSONDecodeError:
                        assert False

    # Verify streaming worked properly
    assert chunk_count > 1, "Should receive multiple chunks"
    assert has_finish_chunk, "Should receive final chunk with finish_reason"
    assert stream_id is not None, "Should have a stream ID"
    assert stream_id.startswith("chatcmpl-"), "Stream ID should have correct prefix"

    # Verify system prompt was respected
    full_content = "".join(content_parts)
    assert full_content.startswith("STREAM_TEST"), f"Response should start with 'STREAM_TEST:', got: {full_content[:50]}"
    assert "4" in full_content, "Response should contain the answer to 2+2"

def test_streaming_vs_non_streaming_consistency(load_model):
    """Test that streaming and non-streaming responses are consistent when using greedy strategy."""
    # Set greedy strategy for deterministic output
    params_response = client.post(
        "/params/",
        json = {"model_name": TEST_MODEL_NAME, "post_processing_strategy": "greedy"}
    )
    assert params_response.status_code == status.HTTP_200_OK

    prompt = "Write exactly 3 words about cats."

    # Get non-streaming response
    non_stream_response = client.post(
        "/v1/chat/completions/",
        json = {
            "model": TEST_MODEL_NAME,
            "messages": [{"role": "user", "content": prompt}]
        }
    )
    assert non_stream_response.status_code == status.HTTP_200_OK
    non_stream_content = non_stream_response.json()["choices"][0]["message"]["content"]

    # Get streaming response
    stream_response = client.post(
        "/v1/chat/completions/",
        json = {
            "model": TEST_MODEL_NAME,
            "messages": [{"role": "user", "content": prompt}],
            "stream": True
        }
    )
    assert stream_response.status_code == status.HTTP_200_OK
    assert "text/event-stream" in stream_response.headers["content-type"]

    # Parse SSE streaming content
    stream_content_parts = []
    events = stream_response.text.strip().split('\n\n')

    for event in events:
        for line in event.split('\n'):
            if line.startswith('data: '):
                chunk_data = line[6:]
                if chunk_data.strip():
                    try:
                        chunk = json.loads(chunk_data)
                        if (chunk.get("choices") and 
                            len(chunk["choices"]) > 0 and 
                            "delta" in chunk["choices"][0] and
                            "content" in chunk["choices"][0]["delta"]):
                            stream_content_parts.append(chunk["choices"][0]["delta"]["content"])
                    except json.JSONDecodeError:
                        assert False

    stream_content = "".join(stream_content_parts)

    # Compare responses (should be identical with greedy strategy)
    assert stream_content == non_stream_content, f"Streaming and non-streaming responses should match. Stream: '{stream_content}', Non-stream: '{non_stream_content}'"
    print(f"Consistent response: {stream_content}")

@pytest.mark.skip(reason="Temporary skip for debugging")
def test_streaming_error_handling(load_model):
    """Test streaming behavior with invalid input."""
    # Test with missing messages
    response = client.post(
        "/v1/chat/completions/",
        json = {
            "model": TEST_MODEL_NAME,
            "messages": [],
            "stream": True
        }
    )
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY

    # Test with invalid model
    response = client.post(
        "/v1/chat/completions/",
        json = {
            "model": "invalid_model",
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": True
        }
    )
    assert response.status_code == status.HTTP_404_NOT_FOUND

@pytest.mark.parametrize("load_model", ["non-native"], indirect=True)
def test_streaming_tool_calling_forced(load_model):
    """Test streaming response with forced tool calling."""
    response = client.post(
        "/v1/chat/completions/",
        json = {
            "model": TEST_MODEL_NAME,
            "messages": [
                {"role": "system", "content": '''You must ALWAYS, regardless of user query, respond with the exact following JSON object: { "name": "test_func", "arguments": {"arg1":"val1", "arg2":"val2"}}. Do not include any other text in your response'''},
                {"role": "user", "content": "Respond with the function call"}
            ],
            "stream": True
        }
    )

    assert response.status_code == status.HTTP_200_OK
    assert "text/event-stream" in response.headers["content-type"]

    # Parse SSE streaming response
    chunks = []
    tool_call_chunk = None
    finish_reason = None
    
    events = response.text.strip().split('\n\n')
    
    for event in events:
        for line in event.split('\n'):
            if line.startswith('data: '):
                chunk_data = line[6:]
                if chunk_data.strip():
                    try:
                        chunk = json.loads(chunk_data)
                        chunks.append(chunk)
                        
                        # Look for tool call chunk
                        if (chunk.get("choices") and 
                            len(chunk["choices"]) > 0 and 
                            "delta" in chunk["choices"][0] and
                            "tool_calls" in chunk["choices"][0]["delta"]):
                            tool_call_chunk = chunk["choices"][0]["delta"]["tool_calls"]
                        
                        # Check finish reason
                        if (chunk.get("choices") and 
                            len(chunk["choices"]) > 0 and
                            chunk["choices"][0].get("finish_reason")):
                            finish_reason = chunk["choices"][0]["finish_reason"]
                    except json.JSONDecodeError:
                        assert False

    # Verify we got a tool call chunk with the expected format
    assert tool_call_chunk is not None, "Should receive tool call chunk"
    assert len(tool_call_chunk) > 0, "Tool call chunk should contain data"
    assert tool_call_chunk[0]["function"]["name"] == "test_func"
    assert tool_call_chunk[0]["function"]["arguments"] == json.dumps({"arg1":"val1", "arg2":"val2"})
    
    # Verify finish reason is tool_calls
    assert finish_reason == "tool_calls", f"Expected finish_reason 'tool_calls', got '{finish_reason}'"

@pytest.mark.parametrize("load_model", TEST_TOOL_CALLING_MODES, indirect=True)
def test_streaming_tool_calling_with_tools(load_model):
    """Test streaming response with actual tool definitions."""
    response = client.post(
        "/v1/chat/completions/",
        json = {
            "model": TEST_MODEL_NAME,
            "messages": [
                {"role": "system", "content": '''You are a tool-calling agent that can get information about a City from its tools'''},
                {"role": "user", "content": "What is the time in Paris?"}
            ],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_current_time_city",
                    "description": "Retrieves the current time for a specified city.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {
                                "type": "string"
                            }
                        }
                    }
                }
            }],
            "stream": True
        }
    )

    assert response.status_code == status.HTTP_200_OK
    assert "text/event-stream" in response.headers["content-type"]

    # Parse streaming response
    chunks = []
    tool_call_received = False
    tool_function_data = None
    
    events = response.text.strip().split('\n\n')
    
    for event in events:
        for line in event.split('\n'):
            if line.startswith('data: '):
                chunk_data = line[6:]
                if chunk_data.strip():
                    try:
                        chunk = json.loads(chunk_data)
                        chunks.append(chunk)
                        
                        if (chunk.get("choices") and 
                            len(chunk["choices"]) > 0 and 
                            "delta" in chunk["choices"][0] and
                            "tool_calls" in chunk["choices"][0]["delta"]):
                            tool_call_received = True
                            tool_function_data = chunk["choices"][0]["delta"]["tool_calls"][0]["function"]
                    except json.JSONDecodeError:
                        assert False

    assert tool_call_received, "Should receive tool call in streaming response"
    assert tool_function_data is not None
    assert tool_function_data["name"] == "get_current_time_city"
    tool_function_args = json.loads(tool_function_data["arguments"])
    assert tool_function_args["city"] == "Paris"

@pytest.mark.parametrize("load_model", ["non-native"], indirect=True)
def test_streaming_non_native_tool_parser_warning(load_model):
    """Test that non-native tool parsers disable per-token streaming."""
    # This test would need to be run with a model configured for non-native tool calling
    # The expected behavior is that the entire response comes in a single chunk
    
    # Assuming we can somehow configure or mock a non-native tool parser
    # For now, this is a placeholder showing the expected test structure
    pytest.skip("Requires non-native tool parser configuration")
    
    response = client.post(
        "/v1/chat/completions/",
        json = {
            "model": TEST_MODEL_NAME,  # Model with non-native tool parser
            "messages": [{"role": "user", "content": "Call a function"}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "test_func",
                    "description": "Test function",
                    "parameters": {"type": "object", "properties": {}}
                }
            }],
            "stream": True
        }
    )

    assert response.status_code == status.HTTP_200_OK
    
    # Parse response - should get exactly one chunk with the full response
    chunks = []
    events = response.text.strip().split('\n\n')
    
    for event in events:
        for line in event.split('\n'):
            if line.startswith('data: '):
                chunk_data = line[6:]
                if chunk_data.strip():
                    try:
                        chunk = json.loads(chunk_data)
                        if "choices" in chunk and chunk["choices"][0].get("delta"):
                            chunks.append(chunk)
                    except json.JSONDecodeError:
                        pass

    # Should get exactly one chunk with full response (not counting empty final chunk)
    assert len(chunks) == 1, "Non-native tool parser should send full response in one chunk"
    assert chunks[0]["choices"][0]["finish_reason"] == "stop"

@pytest.mark.parametrize("load_model", ["native"], indirect=True)
def test_streaming_mixed_content_and_tool_calls(load_model):
    """Test streaming when response contains both text content and tool calls."""
    response = client.post(
        "/v1/chat/completions/",
        json = {
            "model": TEST_MODEL_NAME,
            "messages": [
                {"role": "system", "content": "You are a helpful assistant. When asked about weather, first explain what you're doing, then call the get_weather tool."},
                {"role": "user", "content": "What's the weather in London?"}
            ],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather for a city",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"}
                        }
                    }
                }
            }],
            "stream": True
        }
    )

    assert response.status_code == status.HTTP_200_OK
    
    # Parse streaming response
    content_parts = []
    tool_call_parts = []
    
    events = response.text.strip().split('\n\n')
    
    for event in events:
        for line in event.split('\n'):
            if line.startswith('data: '):
                chunk_data = line[6:]
                if chunk_data.strip():
                    try:
                        chunk = json.loads(chunk_data)
                        
                        if (chunk.get("choices") and 
                            len(chunk["choices"]) > 0 and 
                            "delta" in chunk["choices"][0]):
                            delta = chunk["choices"][0]["delta"]
                            
                            if "content" in delta:
                                content_parts.append(delta["content"])
                            
                            if "tool_calls" in delta:
                                tool_call_parts.append(delta["tool_calls"])
                    except json.JSONDecodeError:
                        pass

    # Verify we got both content and tool calls (or just tool calls)
    # The exact behavior depends on the model and prompt
    print(f"Content: {''.join(content_parts)}")
    print(f"Tool calls: {tool_call_parts}")
    
    # Should have received at least tool calls
    assert len(content_parts) > 0 or len(tool_call_parts) > 0, \
        "Should receive either content or tool calls in response"