from main import app

from fastapi.testclient import TestClient

#TODO: Add custom server configurations to test with

client = TestClient(app)

def test_completion():
    response = client.get("/v1/models")
    assert response.status_code == 200
    assert response.json()["data"][0]["id"]

    model_name = response.json()["data"][0]["id"]
    response = client.post(
        "/v1/chat/completions/",
        json = {"model" : model_name, "messages" : [{"role" : "user", "content": "Who are you?"}]}
        )
    assert response.status_code == 200
    assert response.json()["id"]
    assert response.json()["choices"][0]["message"]["content"]

    print(response.json()["choices"][0]["message"]["content"])
    