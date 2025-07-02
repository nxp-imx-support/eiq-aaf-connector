from main import app
from models.models import LlmConfig

from fastapi.testclient import TestClient
from fastapi import status
import pytest

import time


TEST_MODEL_NAME         = "qwen2_5-7b-float-int4"
TEST_TOOL_CALLING_MODES = ["non-native", "native"]

client = TestClient(app)

###################################################################################################
###################################### MODEL LOADING ##############################################
###################################################################################################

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

    yield

def unload_model():
    response = client.get(f"/v1/models/{TEST_MODEL_NAME}")
    if response.status_code != status.HTTP_404_NOT_FOUND:
        response = client.delete(f"/v1/models/{TEST_MODEL_NAME}")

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
