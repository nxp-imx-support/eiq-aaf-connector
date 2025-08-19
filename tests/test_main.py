from src.eiq_aaf_connector.main import app
from src.eiq_aaf_connector.models.models import LlmConfig
from .common import *

from fastapi.testclient import TestClient
from fastapi import status
import pytest

import time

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
        json = LlmConfig(name = TEST_MODEL_NAME).model_dump()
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
        json = LlmConfig(name = TEST_MODEL_NAME, tool_calling = tool_calling).model_dump()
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
                        {"name": "test_func", "arguments": {"arg1":"val1", "arg2":"val2"}}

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
    assert response.json()["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] == {"city": "Paris"}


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

@pytest.mark.parametrize("prompt_length", [100, 250,  500, 1000, 1500, 1750, 1900, 2025, 2038])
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
