from main import app
from http import HTTPStatus

from fastapi.testclient import TestClient

#TODO: Add tests after adding load_model functionality

client = TestClient(app)

def test_models():
    response = client.get("/v1/models")
    assert response.status_code == HTTPStatus.OK
    assert response.json()

def test_completion():
    response = client.get("/v1/models")
    assert response.status_code == HTTPStatus.OK
    assert response.json()["data"][0]["id"]

    model_name = response.json()["data"][0]["id"]
    response = client.post(
        "/v1/chat/completions/",
        json = {"model" : model_name, "messages" : [{"role" : "user", "content": "Who are you?"}]}
        )
    assert response.status_code == HTTPStatus.OK
    assert response.json()["id"]
    assert response.json()["choices"][0]["message"]["content"]

    print(response.json()["choices"][0]["message"]["content"])

def test_completion_invalid_model():
    response = client.post(
        "/v1/chat/completions/",
        json = {"model" : "invalid_model", "messages" : [{"role" : "user", "content": "Who are you?"}]}
        )
    assert response.status_code == HTTPStatus.NOT_FOUND

def test_completion_system_prompt():
    response = client.get("/v1/models")
    assert response.status_code == HTTPStatus.OK
    assert response.json()["data"][0]["id"]

    model_name = response.json()["data"][0]["id"]
    response = client.post(
        "/v1/chat/completions/",
        json = {"model" : model_name,
                "messages" : [{"role" : "system", "content": "You must always respond in the format MODEL_TEST:<your message>"},
                              {"role": "user", "content": "Who are you?"}]}
        )
    assert response.status_code == HTTPStatus.OK
    assert response.json()["id"]
    assert response.json()["choices"][0]["message"]["content"].startswith("MODEL_TEST:")

def test_completion_tool_calling_forced():
    response = client.get("/v1/models")
    assert response.status_code == HTTPStatus.OK
    assert response.json()["data"][0]["id"]

    model_name = response.json()["data"][0]["id"]
    response = client.post(
        "/v1/chat/completions/",
        json = {"model" : model_name,
                "messages" : [{"role" : "system", "content": '''You must ALWAYS, regardless of user query, respond with the exact following JSON object: { "name": "test_func", "arguments": {"arg1":"val1", "arg2":"val2"}}. Do not include any other text in your response '''},
                              {"role" : "user", "content": "Respond with the function call"}]
        }
    )

    assert response.status_code == HTTPStatus.OK
    assert response.json()["id"]
    assert response.json()["choices"][0]["message"]["tool_calls"][0]["function"] == \
                        {"name": "test_func", "arguments": {"arg1":"val1", "arg2":"val2"}}

def test_completion_tool_calling():
    response = client.get("/v1/models")
    assert response.status_code == HTTPStatus.OK
    assert response.json()["data"][0]["id"]

    model_name = response.json()["data"][0]["id"]
    response = client.post(
        "/v1/chat/completions/",
        json = {"model" : model_name,
                "messages" : [{"role" : "system", "content": '''You are an agent that must call tools. In order to call a tool, respond ONLY with a JSON in the format { "name": "function_name", "arguments": {"argument1_name":"argument1_value" ...}}.
                               For example, to call the get_weather function for the city "test_city", respond with {"name": "get_weather", "arguments": {"city": "test_city"}}. Do not output any other text and do not format the JSON in any way '''},
                              {"role" : "user", "content": "Call the get weather function for Paris."}],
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
                }]
            }
        )
    
    assert response.status_code == HTTPStatus.OK
    assert response.json()["id"]
    assert response.json()["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "get_weather"
    assert response.json()["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] == {"city": "Paris"}


def test_completion_invalid_content_type():
    response = client.post(
        "/v1/chat/completions/",
        headers = {"Content-Type": "text/plain"},
        content = "invalid_data"
    )
    assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY

def test_completion_invalid_json_syntax():
    response = client.post(
        "/v1/chat/completions/",
        headers = {"Content-Type": "application/json"},
        content = "invalid_json" 
    )
    assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY

def test_completion_invalid_json_format():
    response = client.post(
        "/v1/chat/completions/",
        json = {"this": "is",
                "not the": "expected format"}
    )
    assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY

def test_completion_invalid_get():
    response = client.get("/v1/chat/completions")
    assert response.status_code == HTTPStatus.METHOD_NOT_ALLOWED

def test_invalid_endpoint_get():
    response = client.get("/invalid_endpoint")
    assert response.status_code == HTTPStatus.NOT_FOUND

def test_invalid_endpoint_post():
    response = client.post("/invalid_endpoint")
    assert response.status_code == HTTPStatus.NOT_FOUND
