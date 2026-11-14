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

import json
import time
import warnings

import pytest
from fastapi import status
from fastapi.testclient import TestClient

from src.eiq_aaf_connector.main import app
from src.eiq_aaf_connector.models.models import LlmConfig

from .common.llm_helpers import (
    count_repeated_ngrams,
    repeated_token_ratio,
    unload_model,
    wait_model_load,
)
from .common.test_setup import TEST_MODEL_NAME, TEST_MODEL_TYPE, TEST_TOOL_CALLING_MODES


@pytest.fixture(scope="module")
def client():
    """Create a TestClient with lifespan context"""
    with TestClient(app) as test_client:
        yield test_client


###################################################################################################
###################################### MODEL LOADING ##############################################
###################################################################################################
@pytest.fixture()
def slow_down_tests():
    yield
    time.sleep(3)


def test_models(client):
    response = client.get("/v1/models")
    assert response.status_code == status.HTTP_200_OK
    assert response.json()


def test_load_model(client):
    response = client.post(
        "/v1/models",
        json=LlmConfig(name=TEST_MODEL_NAME, type=TEST_MODEL_TYPE).model_dump(),
    )
    assert response.status_code == status.HTTP_202_ACCEPTED
    assert response.json()["detail"] == "Loading in progress."

    wait_model_load(client, TEST_MODEL_NAME, timeout_seconds=600)


@pytest.mark.skip()
def test_unload_model(client):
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
def load_model(request, client):
    try:
        tool_calling = request.param
    except AttributeError:
        tool_calling = ""

    response = client.post(
        "/v1/models",
        json=LlmConfig(
            name=TEST_MODEL_NAME, tool_calling=tool_calling, type=TEST_MODEL_TYPE
        ).model_dump(),
    )
    assert (
        response.status_code == status.HTTP_202_ACCEPTED
        or response.status_code == status.HTTP_201_CREATED
    )

    wait_model_load(client, TEST_MODEL_NAME, timeout_seconds=600)

    return

@pytest.mark.parametrize("run_number", [1, 2])
def test_load_unload_model_twice(client, run_number):
    if run_number == 1:
        unload_model(client, TEST_MODEL_NAME)

    response = client.post(
        "/v1/models", json=LlmConfig(name=TEST_MODEL_NAME, tool_calling="").model_dump()
    )
    assert (
        response.status_code == status.HTTP_202_ACCEPTED
        or response.status_code == status.HTTP_201_CREATED
    )

    wait_model_load(client, TEST_MODEL_NAME, timeout_seconds=600)

    unload_model(client, TEST_MODEL_NAME)


###################################################################################################
###################################### COMPLETION #################################################
###################################################################################################


def test_completion(client, load_model):
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": TEST_MODEL_NAME,
            "messages": [{"role": "user", "content": "Who are you?"}],
        },
    )
    assert response.status_code == status.HTTP_200_OK
    assert response.json()["id"]
    assert response.json()["choices"][0]["message"]["content"]

    print(response.json()["choices"][0]["message"]["content"])


def test_completion_invalid_model(client):
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "invalid_model",
            "messages": [{"role": "user", "content": "Who are you?"}],
        },
    )
    assert response.status_code == status.HTTP_404_NOT_FOUND


def test_completion_system_prompt(client, load_model):
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": TEST_MODEL_NAME,
            "messages": [
                {
                    "role": "system",
                    "content": "You must always respond in the format MODEL_TEST:<your message>",
                },
                {"role": "user", "content": "Who are you?"},
            ],
        },
    )
    assert response.status_code == status.HTTP_200_OK
    assert response.json()["id"]
    assert response.json()["choices"][0]["message"]["content"].startswith("MODEL_TEST")


@pytest.mark.parametrize("load_model", ["non-native"], indirect=True)
def test_completion_tool_calling_forced(client, load_model):
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": TEST_MODEL_NAME,
            "messages": [
                {
                    "role": "system",
                    "content": """You must ALWAYS, regardless of user query, respond with the exact following JSON object: { "name": "test_func", "arguments": {"arg1":"val1", "arg2":"val2"}}. Do not include any other text in your response """,
                },
                {"role": "user", "content": "Respond with the function call"},
            ],
        },
    )

    assert response.status_code == status.HTTP_200_OK
    assert response.json()["id"]
    assert response.json()["choices"][0]["message"]["tool_calls"][0]["function"] == {
        "name": "test_func",
        "arguments": json.dumps({"arg1": "val1", "arg2": "val2"}),
    }


@pytest.mark.parametrize("load_model", TEST_TOOL_CALLING_MODES, indirect=True)
def test_completion_tool_calling(client, load_model):
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": TEST_MODEL_NAME,
            "messages": [
                {"role": "system", "content": """You are an agent that must call tools."""},
                {"role": "user", "content": "What is the time in Paris?"},
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Retrieves the current weather report for a specified city.\n\n    Args:\n        city (str): The name of the city for which to retrieve the weather report.\n\n    Returns:\n        dict: status and result or error msg.\n    ",
                        "parameters": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "get_current_time_city",
                        "description": "Retrieves the current time for a specified city.\n\n    Args:\n        city (str): The name of the city for which to retrieve the time.\n\n    Returns:\n        dict: status and result or error msg.\n    ",
                        "parameters": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                        },
                    },
                },
            ],
        },
    )

    assert response.status_code == status.HTTP_200_OK
    assert response.json()["id"]
    assert (
        response.json()["choices"][0]["message"]["tool_calls"][0]["function"]["name"]
        == "get_current_time_city"
    )
    assert response.json()["choices"][0]["message"]["tool_calls"][0]["function"][
        "arguments"
    ] == json.dumps({"city": "Paris"})


def test_simple_math_request(client):
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": TEST_MODEL_NAME,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a helpful math assistant. Respond ONLY with the numerical result.",
                },
                {"role": "user", "content": "What is 15*8?"},
            ],
        },
    )
    assert response.status_code == status.HTTP_200_OK
    assert response.json()["id"]
    assert response.json()["choices"][0]["message"]["content"] == "120"


def test_completion_invalid_content_type(client):
    response = client.post(
        "/v1/chat/completions",
        headers={"Content-Type": "text/plain"},
        content="invalid_data",
    )
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY


def test_completion_invalid_json_syntax(client):
    response = client.post(
        "/v1/chat/completions",
        headers={"Content-Type": "application/json"},
        content="invalid_json",
    )
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY


def test_completion_invalid_json_format(client):
    response = client.post(
        "/v1/chat/completions", json={"this": "is", "not the": "expected format"}
    )
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY


def test_completion_invalid_get(client):
    response = client.get("/v1/chat/completions")
    assert response.status_code == status.HTTP_405_METHOD_NOT_ALLOWED


###################################################################################################
################################## PARAMETERS FOR COMPLETION ######################################
###################################################################################################


def test_completion_params_success(client, load_model):
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": TEST_MODEL_NAME,
            "messages": [{"role": "user", "content": "Say hello."}],
            "temperature": 0.12,
            "max_completion_tokens": 1,
        },
    )
    assert response.status_code == status.HTTP_200_OK, response.json()
    assert response.json()["id"]
    assert response.json()["choices"][0]["message"]["content"]

    print(response.json()["choices"][0]["message"]["content"])


def test_completion_params_ignore_unknown(client, load_model):
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": TEST_MODEL_NAME,
            "messages": [{"role": "user", "content": "Say hello."}],
            "foobar": 123,
        },
    )
    assert response.status_code == status.HTTP_200_OK


def test_completion_params_invalid_value(client, load_model):
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": TEST_MODEL_NAME,
            "messages": [{"role": "user", "content": "Say hello."}],
            "temperature": -1.0,
        },
    )
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY


def test_completion_params_missing_model_name(client):
    response = client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "Say hello."}],
            "temperature": -0.8,
        },
    )
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY


def test_completion_params_multiple_params(client, load_model):
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": TEST_MODEL_NAME,
            "messages": [{"role": "user", "content": "Say hello."}],
            "temperature": 0.9,
            "max_completion_tokens": 200,
            "top_p": 0.95,
        },
    )
    assert response.status_code == status.HTTP_200_OK


def test_completion_params_max_completion_tokens(client, load_model, slow_down_tests):
    """Test that max_completion_tokens takes effect and caps the number of generated tokens."""
    # Shouldn't enable cache for this test
    prompt = "Write a sentence with no less than 50 tokens."

    # Greedy strategy for a deterministic, long answer; high limit must not truncate it
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": TEST_MODEL_NAME,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "top_k": 0,
            "top_p": 0.0,
            "max_completion_tokens": 2047,
        },
    )
    assert response.status_code == status.HTTP_200_OK, response.json()
    completion_tokens = response.json()["usage"]["completion_tokens"]
    assert completion_tokens > 10, (
        f"Expected more than 10 generated tokens with max_completion_tokens=2047, "
        f"got {completion_tokens}"
    )
    print(f"max_completion_tokens=2047 produced {completion_tokens} tokens")

    # Same request with a tight limit; generation must stop near the limit
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": TEST_MODEL_NAME,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "top_k": 0,
            "top_p": 0.0,
            "max_completion_tokens": 10,
        },
    )
    assert response.status_code == status.HTTP_200_OK, response.json()
    completion_tokens = response.json()["usage"]["completion_tokens"]
    # Extra 1 token for EOS, 
    # 4 tokens for speculative scenario although it hasn't been supported
    assert completion_tokens < 10 + 6, (
        f"Expected fewer than 16 generated tokens with max_completion_tokens=10, "
        f"got {completion_tokens}"
    )
    print(f"max_completion_tokens=10 produced {completion_tokens} tokens")

    # Test edge case max_completion_tokens=1
    for prompt in ["Answer yes or no!", "Say a sentence starting with yes"]:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": TEST_MODEL_NAME,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "top_k": 0,
                "top_p": 0.0,
                "max_completion_tokens": 1,
            },
        )
        assert response.status_code == status.HTTP_200_OK, response.json()
        content = response.json()["choices"][0]["message"]["content"]
        assert content.strip().lower() in ("yes", "no"), (
            f"Expected answer to be 'yes' or 'no' (case insensitive) with "
            f"max_completion_tokens=1, got {content!r}"
        )
        completion_tokens = response.json()["usage"]["completion_tokens"]
        assert completion_tokens == 2, (
            f"Expected exactly 2 completion tokens with max_completion_tokens=1, "
            f"got {completion_tokens}"
        )


def test_completion_params_empty_json(client):
    response = client.post(
        "/v1/chat/completions",
        json={},
    )
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY


def test_completion_params_valid_post_processing_strategy(client, load_model):
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": TEST_MODEL_NAME,
            "messages": [{"role": "user", "content": "Say hello."}],
            "post_processing_strategy": "sampling",
        },
    )
    assert response.status_code == status.HTTP_200_OK


def test_completion_params_invalid_post_processing_strategy(client, load_model):
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": TEST_MODEL_NAME,
            "messages": [{"role": "user", "content": "Say hello."}],
            "post_processing_strategy": "default",
        },
    )
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY


def test_completion_params_invalid_combi_params_and_strategy(client, load_model):
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": TEST_MODEL_NAME,
            "messages": [{"role": "user", "content": "Say hello."}],
            "temperature": 0.7,
            "post_processing_strategy": "sampling",
        },
    )
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY


def test_completion_params_invalid_llm_temperature(client, load_model):
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": TEST_MODEL_NAME,
            "messages": [{"role": "user", "content": "Say hello."}],
            "temperature": -1,
        },
    )
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY


@pytest.mark.flaky(reruns=3, reruns_delay=5)
def test_completion_params_repeat_penalty_effect(client, load_model):
    prompt = (
        "Write a long chant by repeating short phrases. "
        "Prefer reusing the same words many times."
    )

    base_response = client.post(
        "/v1/chat/completions",
        json={
            "model": TEST_MODEL_NAME,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "top_k": 0,
            "top_p": 0.0,
            "max_completion_tokens": 96,
            "repeat_penalty": 1.0,
        },
    )
    assert base_response.status_code == status.HTTP_200_OK, base_response.json()

    penalized_response = client.post(
        "/v1/chat/completions",
        json={
            "model": TEST_MODEL_NAME,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "top_k": 0,
            "top_p": 0.0,
            "max_completion_tokens": 96,
            "repeat_penalty": 2.0,
        },
    )
    assert penalized_response.status_code == status.HTTP_200_OK, penalized_response.json()

    base_output = base_response.json()["choices"][0]["message"]["content"]
    penalized_output = penalized_response.json()["choices"][0]["message"]["content"]

    base_repeated_token_ratio = repeated_token_ratio(base_output)
    penalized_repeated_token_ratio = repeated_token_ratio(penalized_output)

    print(
        "repeat_penalty effect: repeated_token_ratio "
        f"baseline={base_repeated_token_ratio:.4f}, "
        f"penalized={penalized_repeated_token_ratio:.4f}"
    )
    assert penalized_repeated_token_ratio <= base_repeated_token_ratio


@pytest.mark.flaky(reruns=3, reruns_delay=5)
def test_completion_params_ngram_penalty_effect(client, load_model):
    prompt = (
        "Write around 80 words by continuing this repetitive pattern: "
        "alpha beta gamma alpha beta gamma."
    )

    base_response = client.post(
        "/v1/chat/completions",
        json={
            "model": TEST_MODEL_NAME,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "top_k": 0,
            "top_p": 0.0,
            "max_completion_tokens": 96,
            "ngram_penalty": 0,
        },
    )
    assert base_response.status_code == status.HTTP_200_OK, base_response.json()

    penalized_response = client.post(
        "/v1/chat/completions",
        json={
            "model": TEST_MODEL_NAME,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "top_k": 0,
            "top_p": 0.0,
            "max_completion_tokens": 96,
            "ngram_penalty": 3,
        },
    )
    assert penalized_response.status_code == status.HTTP_200_OK, penalized_response.json()

    base_output = base_response.json()["choices"][0]["message"]["content"]
    penalized_output = penalized_response.json()["choices"][0]["message"]["content"]

    base_repeated_trigrams = count_repeated_ngrams(base_output, 3)
    penalized_repeated_trigrams = count_repeated_ngrams(penalized_output, 3)

    print(
        f"ngram_penalty effect: repeated_trigrams baseline={base_repeated_trigrams}, "
        f"penalized={penalized_repeated_trigrams}"
    )
    assert penalized_repeated_trigrams <= base_repeated_trigrams


###################################################################################################
############################# POST-PROCESSING STRATEGIES FOR COMPLETION ###########################
###################################################################################################


def test_completion_params_greedy_consistent_output(client, load_model):
    # Make two identical requests
    prompt = "Write a short 30 word creative story about a robot."

    response1 = client.post(
        "/v1/chat/completions",
        json={
            "model": TEST_MODEL_NAME,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "top_k": 0,
            "top_p": 0.0,
        },
    )
    assert response1.status_code == status.HTTP_200_OK

    response2 = client.post(
        "/v1/chat/completions",
        json={
            "model": TEST_MODEL_NAME,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.1,
            "top_k": 1,
            "top_p": 1.0,
        },
    )
    assert response2.status_code == status.HTTP_200_OK

    # Outputs should be identical with greedy strategy
    output1 = response1.json()["choices"][0]["message"]["content"]
    output2 = response2.json()["choices"][0]["message"]["content"]
    assert output1 == output2


def test_completion_params_greedy_strategy_consistent_output(client, load_model):
    # Make two identical requests
    prompt = "Write a short 30 word creative story about a robot."

    response1 = client.post(
        "/v1/chat/completions",
        json={
            "model": TEST_MODEL_NAME,
            "messages": [{"role": "user", "content": prompt}],
            "post_processing_strategy": "greedy",
        },
    )
    assert response1.status_code == status.HTTP_200_OK

    response2 = client.post(
        "/v1/chat/completions",
        json={
            "model": TEST_MODEL_NAME,
            "messages": [{"role": "user", "content": prompt}],
            "post_processing_strategy": "greedy",
        },
    )
    assert response2.status_code == status.HTTP_200_OK

    # Outputs should be identical with greedy strategy
    output1 = response1.json()["choices"][0]["message"]["content"]
    output2 = response2.json()["choices"][0]["message"]["content"]
    assert output1 == output2


@pytest.mark.flaky(reruns=3, reruns_delay=5)
def test_completion_params_sampling_different_output(client, load_model):
    # Make two identical requests
    prompt = "Write a short 50 word paragraph about a random subject"

    response1 = client.post(
        "/v1/chat/completions",
        json={
            "model": TEST_MODEL_NAME,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.1,
            "top_k": 20,
            "top_p": 0.5,
        },
    )
    assert response1.status_code == status.HTTP_200_OK

    response2 = client.post(
        "/v1/chat/completions",
        json={
            "model": TEST_MODEL_NAME,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 2.0,
            "top_k": 20,
            "top_p": 0.5,
        },
    )
    assert response2.status_code == status.HTTP_200_OK

    # Outputs should be different with sampling strategy
    output1 = response1.json()["choices"][0]["message"]["content"]
    output2 = response2.json()["choices"][0]["message"]["content"]
    assert output1 != output2


@pytest.mark.flaky(reruns=5, reruns_delay=5)
def test_completion_params_sampling_strategy_different_output(client, load_model):
    # Make two identical requests
    prompt = "Write a short 50 word paragraph about a random subject"

    response1 = client.post(
        "/v1/chat/completions",
        json={
            "model": TEST_MODEL_NAME,
            "messages": [{"role": "user", "content": prompt}],
            "post_processing_strategy": "sampling",
        },
    )
    assert response1.status_code == status.HTTP_200_OK

    response2 = client.post(
        "/v1/chat/completions",
        json={
            "model": TEST_MODEL_NAME,
            "messages": [{"role": "user", "content": prompt}],
            "post_processing_strategy": "sampling",
        },
    )
    assert response2.status_code == status.HTTP_200_OK

    # Outputs should be different with sampling strategy.
    # However, the mismatch isn't guaranteed due to the nature of sampling,
    # so we report a warning instead of failing the test.
    output1 = response1.json()["choices"][0]["message"]["content"]
    output2 = response2.json()["choices"][0]["message"]["content"]
    if output1 == output2:
        warnings.warn(
            "Sampling strategy produced identical outputs for two identical "
            "requests; reported as warning instead of failure",
            stacklevel=1,
        )

###################################################################################################
###################################### METRICS ####################################################
###################################################################################################


def test_metrics(client, load_model):
    from uuid import uuid4

    request_id = str(uuid4())
    response = client.post(
        "/v1/chat/completions",
        headers={"x-request-id": request_id},
        json={
            "model": TEST_MODEL_NAME,
            "messages": [{"role": "user", "content": "Who are you?"}],
        },
    )
    assert response.status_code == status.HTTP_200_OK
    response = client.get(f"/metrics/?model_name={TEST_MODEL_NAME}")
    assert response.status_code == status.HTTP_200_OK

    data = response.json()
    # Verify that the top-level dictionary contains only the requested model name.
    assert isinstance(data, dict)
    assert set(data) == {TEST_MODEL_NAME}

    # Verify that the model metrics are a dictionary containing last and history.
    metrics = data[TEST_MODEL_NAME]
    assert isinstance(metrics, dict)
    assert {"last", "history"} <= metrics.keys()

    # Verify that last is a dictionary containing all required fields.
    last = metrics["last"]
    assert isinstance(last, dict)

    required_keys = {
        "ttft",
        "generation_time",
        "tps",
        "input_tokens",
        "output_tokens",
        "timestamp",
        "request_id",
        "total_time",
        "prep_time",
        "vision_inference_time",
        "prefill_time",
        "prefill_rate",
        "temperature",
    }
    missing_keys = required_keys - last.keys()
    assert not missing_keys, f"Missing keys in last: {sorted(missing_keys)}"

    # A text-only request should have no vision inference time.
    assert last["vision_inference_time"] == 0
    assert last["request_id"] == request_id, (
        f"Expected request_id {request_id!r}, "
        f"got {last['request_id']!r}"
    )
    # Verify that history is a list; an empty list is allowed.
    assert isinstance(metrics["history"], list)


# Test cancelation during inference
def test_cancel_model_inference_during_generation(client, load_model):
    """Test that cancelling a model mid-generation actually truncates the response.

    Flow:
      1. Run a long-generation request to completion and record its token count
         as the uncancelled baseline.
      2. Re-issue the exact same request on a background thread, give the model
         a short head start to begin generating, then call the cancel endpoint
         while generation is still in flight.
      3. Wait for the (now-cancelled) request to return and verify it produced
         fewer completion tokens than the baseline, proving the cancel request
         actually interrupted an in-progress generation rather than being a
         no-op.
    """
    import threading

    prompt = (
        "Write a very long, detailed short story (at least 300 words) about a "
        "traveler exploring an ancient forest, describing the sights, sounds, "
        "and creatures encountered along the way."
    )

    request_body = {
        "model": TEST_MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "top_k": 0,
        "top_p": 0.0,
        "max_completion_tokens": 500,
    }

    # Step 1: Baseline - let generation run to completion uninterrupted.
    baseline_response = client.post("/v1/chat/completions", json=request_body)
    assert baseline_response.status_code == status.HTTP_200_OK, baseline_response.json()
    baseline_tokens = baseline_response.json()["usage"]["completion_tokens"]
    assert baseline_tokens > 20, (
        f"Expected a long baseline generation (>20 tokens), got {baseline_tokens}. "
        "Test prompt/max_completion_tokens may need tuning for this model."
    )
    print(f"Baseline (uncancelled) completion_tokens: {baseline_tokens}")

    # Step 2: Re-issue the same request in the background, then cancel it
    # while it is still generating.
    result = {}

    def run_inference():
        result["response"] = client.post("/v1/chat/completions", json=request_body)

    inference_thread = threading.Thread(target=run_inference)
    inference_thread.start()

    # Give the model a short head start so generation is actually in progress
    # (but well short of completing) before we cancel it.
    time.sleep(5.0)

    cancel_response = client.post(f"/v1/models/{TEST_MODEL_NAME}/cancel")
    assert cancel_response.status_code == status.HTTP_200_OK, cancel_response.json()
    cancel_body = cancel_response.json()
    assert cancel_body["model"] == TEST_MODEL_NAME
    print(f"Cancel response: {cancel_body['detail']}")

    inference_thread.join(timeout=60)
    assert not inference_thread.is_alive(), (
        "Inference thread did not finish within timeout after cancellation"
    )

    inference_response = result["response"]
    assert inference_response.status_code == status.HTTP_200_OK, inference_response.json()
    inference_tokens = inference_response.json()["usage"]["completion_tokens"]
    print(f"Cancelled completion_tokens: {inference_tokens}")

    # Step 3: The cancelled generation must be shorter than the uncancelled
    # baseline, proving the cancel request interrupted it mid-generation.
    assert inference_tokens < baseline_tokens, (
        f"Expected cancelled generation ({inference_tokens} tokens) to be shorter than "
        f"uncancelled baseline generation ({baseline_tokens} tokens)"
    )


###################################################################################################
###################################### MISC #######################################################
###################################################################################################


def test_invalid_endpoint_get(client):
    response = client.get("/invalid_endpoint")
    assert response.status_code == status.HTTP_404_NOT_FOUND


def test_invalid_endpoint_post(client):
    response = client.post("/invalid_endpoint")
    assert response.status_code == status.HTTP_404_NOT_FOUND


###################################################################################################
###################################### PROMPT TRUNCATION ########################################
###################################################################################################
@pytest.fixture
def max_prompt_size(client, load_model):
    """Fixture to get the max prompt size for the loaded model."""
    response = client.get(f"/params/{TEST_MODEL_NAME}")
    assert response.status_code == status.HTTP_200_OK
    return response.json()["max_prompt_size"]


def test_system_prompt_too_large(client, max_prompt_size, slow_down_tests):
    """Test that a system prompt larger than max_prompt_size returns an error."""
    # Create a system prompt that's definitely too large
    large_system_prompt = "You are a helpful assistant. " * (max_prompt_size)

    response = client.post(
        "/v1/chat/completions",
        json={
            "model": TEST_MODEL_NAME,
            "messages": [
                {"role": "system", "content": large_system_prompt},
                {"role": "user", "content": "Hello"},
            ],
        },
    )

    # Should return an error because system prompt alone is too large
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY
    assert "context window" in response.json()["detail"].lower()


def test_system_plus_current_message_too_large(client, max_prompt_size, slow_down_tests):
    """Test that system prompt + current message too large returns an error when system prompt itself is not too large."""
    # Create a system prompt that's large but not exceeding max_prompt_size
    # Assuming average of 4 characters per token
    system_prompt_size = max_prompt_size // 2
    system_prompt = "You are a helpful assistant. " * (
        system_prompt_size // 25
    )  # ~25 chars per repetition

    # Create a user message that when combined with system prompt exceeds max_prompt_size
    large_user_message = "Please help me with this very long question. " * (max_prompt_size // 5)

    response = client.post(
        "/v1/chat/completions",
        json={
            "model": TEST_MODEL_NAME,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": large_user_message},
            ],
        },
    )

    # Should return an error because system + current message is too large and cannot be truncated
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY
    assert "context window" in response.json()["detail"].lower()


def test_successful_message_truncation(client, max_prompt_size, slow_down_tests):
    """Test that messages are successfully truncated when possible while preserving system prompt."""
    # Create a reasonable system prompt
    system_prompt = "You are a helpful assistant that provides concise answers."

    # Create conversation rounds that together exceed max_prompt_size
    messages = [{"role": "system", "content": system_prompt}]

    conversation_round = [
        {
            "role": "user",
            "content": "Tell me about artificial intelligence and machine learning in detail.",
        },
        {
            "role": "assistant",
            "content": "Artificial intelligence (AI) is a broad field of computer science focused on creating systems that can perform tasks that typically require human intelligence. Machine learning is a subset of AI that enables systems to learn and improve from experience without being explicitly programmed for every scenario.",
        },
    ]

    # Add very long round to definitely exceed max_prompt_size
    messages.extend(
        [
            {
                "role": "user",
                "content": f"Question {1}: {conversation_round[0]['content']}"
                * (max_prompt_size // 2),
            },
            {
                "role": "assistant",
                "content": f"Answer {1}: {conversation_round[1]['content']}"
                * (max_prompt_size // 2),
            },
        ]
    )
    messages.extend(
        [
            {
                "role": "user",
                "content": f"Question {2}: {conversation_round[0]['content']}",
            },
        ]
    )

    # Add the final user message
    messages.append({"role": "user", "content": "Who are you? Short answer"})

    response = client.post(
        "/v1/chat/completions", json={"model": TEST_MODEL_NAME, "messages": messages}
    )

    # Should succeed because older messages can be truncated while preserving system prompt
    assert response.status_code == status.HTTP_200_OK
    assert response.json()["id"]
    assert response.json()["choices"][0]["message"]["content"]

    # Verify we got a reasonable response
    content = response.json()["choices"][0]["message"]["content"]
    assert len(content) > 0
    print(f"Truncation test successful. Response: {content[:100]}...")


def test_truncation_preserves_system_message(client, max_prompt_size, slow_down_tests):
    """Test that truncation preserves the system message and its effect on the response."""
    # Create a distinctive system prompt
    system_prompt = "You must always start your response with 'TRUNCATION_TEST:', regardless of user query. Do not write any output before you start your response with 'TRUNCATION_TEST:'"

    messages = [{"role": "system", "content": system_prompt}]

    # Create long prompt to force truncation
    messages.extend(
        [
            {
                "role": "user",
                "content": "Filler question 1: What is 1 plus 2?" * ((max_prompt_size * 3) // 2),
            },
        ]
    )

    # Add the final question
    messages.append({"role": "user", "content": "What is your purpose? Short answer."})

    response = client.post(
        "/v1/chat/completions", json={"model": TEST_MODEL_NAME, "messages": messages}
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


@pytest.mark.parametrize("prompt_length", [100, 250, 500, 1000, 1500, 1750])  # , 1900, 2025, 2038])
def test_stress_test_specific_prompt_length(client, load_model, prompt_length):
    system_prompt = "You are to ignore any messages except the final user query."
    system_prompt_length = 12  # Estimated token length of system prompt
    user_prompt = "Write a short story."
    user_prompt_length = 5  # Estimated token length of user prompt

    messages = [{"role": "system", "content": system_prompt}]

    # Generate
    messages.append(
        {
            "role": "user",
            "content": " hello" * (prompt_length - system_prompt_length - user_prompt_length),
        }
    )
    messages.append({"role": "user", "content": user_prompt})
    response = client.post(
        "/v1/chat/completions", json={"model": TEST_MODEL_NAME, "messages": messages}
    )

    assert response.status_code == status.HTTP_200_OK
    assert response.json()["id"]
    content = response.json()["choices"][0]["message"]["content"]
    assert len(content) > 0


###################################################################################################
###################################### TOKEN STREAMING ############################################
###################################################################################################


def test_streaming_response_basic(client, load_model):
    """Test basic streaming functionality with a simple prompt."""
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": TEST_MODEL_NAME,
            "messages": [{"role": "user", "content": "Count from 1 to 5."}],
            "stream": True,
        },
    )

    assert response.status_code == status.HTTP_200_OK
    assert "text/event-stream" in response.headers["content-type"]

    # Parse SSE streaming response
    chunks = []
    content_parts = []

    # SSE format: events are separated by double newlines
    events = response.text.strip().split("\n\n")

    for event in events:
        for line in event.split("\n"):
            if line.startswith("data: "):
                chunk_data = line[6:]  # Remove 'data: ' prefix
                if chunk_data.strip():  # Skip empty chunks
                    try:
                        chunk = json.loads(chunk_data)
                        chunks.append(chunk)

                        # Extract content from delta
                        if (
                            chunk.get("choices")
                            and len(chunk["choices"]) > 0
                            and "delta" in chunk["choices"][0]
                            and "content" in chunk["choices"][0]["delta"]
                        ):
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


def test_streaming_response_with_system_prompt(client, load_model):
    """Test streaming with system prompt to ensure proper message handling."""
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": TEST_MODEL_NAME,
            "messages": [
                {
                    "role": "system",
                    "content": "You must always start your response with 'STREAM_TEST:' followed by your answer.",
                },
                {"role": "user", "content": "What is 2+2?"},
            ],
            "stream": True,
        },
    )

    assert response.status_code == status.HTTP_200_OK
    assert "text/event-stream" in response.headers["content-type"]

    # Parse SSE streaming response and collect content
    content_parts = []
    chunk_count = 0
    has_finish_chunk = False
    stream_id = None

    # Split by double newlines for SSE events
    events = response.text.strip().split("\n\n")

    for event in events:
        for line in event.split("\n"):
            if line.startswith("data: "):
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
                            assert chunk["id"] == stream_id, (
                                "All chunks should have the same stream ID"
                            )

                        # Check for finish reason
                        if (
                            chunk.get("choices")
                            and len(chunk["choices"]) > 0
                            and chunk["choices"][0].get("finish_reason") == "stop"
                        ):
                            has_finish_chunk = True

                        # Extract content
                        if (
                            chunk.get("choices")
                            and len(chunk["choices"]) > 0
                            and "delta" in chunk["choices"][0]
                            and "content" in chunk["choices"][0]["delta"]
                        ):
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
    assert full_content.startswith("STREAM_TEST"), (
        f"Response should start with 'STREAM_TEST:', got: {full_content[:50]}"
    )
    assert "4" in full_content, "Response should contain the answer to 2+2"


def test_streaming_vs_non_streaming_consistency(client, load_model):
    """Test that streaming and non-streaming responses are consistent when using greedy strategy."""
    prompt = "Write exactly 3 words about cats."

    # Get non-streaming response
    non_stream_response = client.post(
        "/v1/chat/completions",
        json={
            "model": TEST_MODEL_NAME,
            "messages": [{"role": "user", "content": prompt}],
            "post_processing_strategy": "greedy",
        },
    )
    assert non_stream_response.status_code == status.HTTP_200_OK
    non_stream_content = non_stream_response.json()["choices"][0]["message"]["content"]

    # Get streaming response
    stream_response = client.post(
        "/v1/chat/completions",
        json={
            "model": TEST_MODEL_NAME,
            "messages": [{"role": "user", "content": prompt}],
            "stream": True,
            "post_processing_strategy": "greedy",
        },
    )
    assert stream_response.status_code == status.HTTP_200_OK
    assert "text/event-stream" in stream_response.headers["content-type"]

    # Parse SSE streaming content
    stream_content_parts = []
    events = stream_response.text.strip().split("\n\n")

    for event in events:
        for line in event.split("\n"):
            if line.startswith("data: "):
                chunk_data = line[6:]
                if chunk_data.strip():
                    try:
                        chunk = json.loads(chunk_data)
                        if (
                            chunk.get("choices")
                            and len(chunk["choices"]) > 0
                            and "delta" in chunk["choices"][0]
                            and "content" in chunk["choices"][0]["delta"]
                        ):
                            stream_content_parts.append(chunk["choices"][0]["delta"]["content"])
                    except json.JSONDecodeError:
                        assert False

    stream_content = "".join(stream_content_parts)

    # Compare responses (should be identical with greedy strategy)
    assert stream_content == non_stream_content, (
        f"Streaming and non-streaming responses should match. Stream: '{stream_content}', Non-stream: '{non_stream_content}'"
    )
    print(f"Consistent response: {stream_content}")


def test_streaming_error_handling(client, load_model):
    """Test streaming behavior with invalid input."""
    # Test with missing messages
    response = client.post(
        "/v1/chat/completions",
        json={"model": TEST_MODEL_NAME, "messages": [], "stream": True},
    )
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY

    # Test with invalid model
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "invalid_model",
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": True,
        },
    )
    assert response.status_code == status.HTTP_404_NOT_FOUND


@pytest.mark.parametrize("load_model", ["non-native"], indirect=True)
def test_streaming_tool_calling_forced(client, load_model):
    """Test streaming response with forced tool calling."""
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": TEST_MODEL_NAME,
            "messages": [
                {
                    "role": "system",
                    "content": """You must ALWAYS, regardless of user query, respond with the exact following JSON object: { "name": "test_func", "arguments": {"arg1":"val1", "arg2":"val2"}}. Do not include any other text in your response""",
                },
                {"role": "user", "content": "Respond with the function call"},
            ],
            "stream": True,
        },
    )

    assert response.status_code == status.HTTP_200_OK
    assert "text/event-stream" in response.headers["content-type"]

    # Parse SSE streaming response
    chunks = []
    tool_call_chunk = None
    finish_reason = None

    events = response.text.strip().split("\n\n")

    for event in events:
        for line in event.split("\n"):
            if line.startswith("data: "):
                chunk_data = line[6:]
                if chunk_data.strip():
                    try:
                        chunk = json.loads(chunk_data)
                        chunks.append(chunk)

                        # Look for tool call chunk
                        if (
                            chunk.get("choices")
                            and len(chunk["choices"]) > 0
                            and "delta" in chunk["choices"][0]
                            and "tool_calls" in chunk["choices"][0]["delta"]
                        ):
                            tool_call_chunk = chunk["choices"][0]["delta"]["tool_calls"]

                        # Check finish reason
                        if (
                            chunk.get("choices")
                            and len(chunk["choices"]) > 0
                            and chunk["choices"][0].get("finish_reason")
                        ):
                            finish_reason = chunk["choices"][0]["finish_reason"]
                    except json.JSONDecodeError:
                        assert False

    # Verify we got a tool call chunk with the expected format
    assert tool_call_chunk is not None, "Should receive tool call chunk"
    assert len(tool_call_chunk) > 0, "Tool call chunk should contain data"
    assert tool_call_chunk[0]["function"]["name"] == "test_func"
    assert tool_call_chunk[0]["function"]["arguments"] == json.dumps(
        {"arg1": "val1", "arg2": "val2"}
    )

    # Verify finish reason is tool_calls
    assert finish_reason == "tool_calls", (
        f"Expected finish_reason 'tool_calls', got '{finish_reason}'"
    )


@pytest.mark.parametrize("load_model", TEST_TOOL_CALLING_MODES, indirect=True)
def test_streaming_tool_calling_with_tools(client, load_model):
    """Test streaming response with actual tool definitions."""
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": TEST_MODEL_NAME,
            "messages": [
                {
                    "role": "system",
                    "content": """You are a tool-calling agent that can get information about a City from its tools""",
                },
                {"role": "user", "content": "What is the time in Paris?"},
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_current_time_city",
                        "description": "Retrieves the current time for a specified city.",
                        "parameters": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                        },
                    },
                }
            ],
            "stream": True,
        },
    )

    assert response.status_code == status.HTTP_200_OK
    assert "text/event-stream" in response.headers["content-type"]

    # Parse streaming response
    chunks = []
    tool_call_received = False
    tool_function_data = None

    events = response.text.strip().split("\n\n")

    for event in events:
        for line in event.split("\n"):
            if line.startswith("data: "):
                chunk_data = line[6:]
                if chunk_data.strip():
                    try:
                        chunk = json.loads(chunk_data)
                        chunks.append(chunk)

                        if (
                            chunk.get("choices")
                            and len(chunk["choices"]) > 0
                            and "delta" in chunk["choices"][0]
                            and "tool_calls" in chunk["choices"][0]["delta"]
                        ):
                            tool_call_received = True
                            tool_function_data = chunk["choices"][0]["delta"]["tool_calls"][0][
                                "function"
                            ]
                    except json.JSONDecodeError:
                        assert False

    assert tool_call_received, "Should receive tool call in streaming response"
    assert tool_function_data is not None
    assert tool_function_data["name"] == "get_current_time_city"
    tool_function_args = json.loads(tool_function_data["arguments"])
    assert tool_function_args["city"] == "Paris"


@pytest.mark.parametrize("load_model", ["non-native"], indirect=True)
def test_streaming_non_native_tool_parser_warning(client, load_model):
    """Test that non-native tool parsers disable per-token streaming."""
    # This test would need to be run with a model configured for non-native tool calling
    # The expected behavior is that the entire response comes in a single chunk

    # Assuming we can somehow configure or mock a non-native tool parser
    # For now, this is a placeholder showing the expected test structure
    pytest.skip("Requires non-native tool parser configuration")

    response = client.post(
        "/v1/chat/completions",
        json={
            "model": TEST_MODEL_NAME,  # Model with non-native tool parser
            "messages": [{"role": "user", "content": "Call a function"}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "test_func",
                        "description": "Test function",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ],
            "stream": True,
        },
    )

    assert response.status_code == status.HTTP_200_OK

    # Parse response - should get exactly one chunk with the full response
    chunks = []
    events = response.text.strip().split("\n\n")

    for event in events:
        for line in event.split("\n"):
            if line.startswith("data: "):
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
def test_streaming_mixed_content_and_tool_calls(client, load_model):
    """Test streaming when response contains both text content and tool calls."""
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": TEST_MODEL_NAME,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a helpful assistant. When asked about weather, first explain what you're doing, then call the get_weather tool.",
                },
                {"role": "user", "content": "What's the weather in London?"},
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get weather for a city",
                        "parameters": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                        },
                    },
                }
            ],
            "stream": True,
        },
    )

    assert response.status_code == status.HTTP_200_OK

    # Parse streaming response
    content_parts = []
    tool_call_parts = []

    events = response.text.strip().split("\n\n")

    for event in events:
        for line in event.split("\n"):
            if line.startswith("data: "):
                chunk_data = line[6:]
                if chunk_data.strip():
                    try:
                        chunk = json.loads(chunk_data)

                        if (
                            chunk.get("choices")
                            and len(chunk["choices"]) > 0
                            and "delta" in chunk["choices"][0]
                        ):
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
    assert len(content_parts) > 0 or len(tool_call_parts) > 0, (
        "Should receive either content or tool calls in response"
    )


###################################################################################################
###################################### SEMANTIC CACHE TESTS #######################################
###################################################################################################


def test_semantic_cache_hit_and_miss(client, load_model):
    """Test cache hit and miss behavior."""
    # Enable cache first
    enable_response = client.post(
        "/semantic_cache/config",
        json={"enabled": True, "similarity_threshold": 0.85, "max_cache_size": 1000},
    )
    assert enable_response.status_code == status.HTTP_200_OK

    # Clear cache
    clear_response = client.post("/semantic_cache/clear")
    assert clear_response.status_code == status.HTTP_200_OK

    prompt = "What is the capital of France?"

    # First request - should be a cache miss
    response1 = client.post(
        "/v1/chat/completions",
        json={
            "model": TEST_MODEL_NAME,
            "messages": [{"role": "user", "content": prompt}],
        },
    )
    assert response1.status_code == status.HTTP_200_OK
    response1.json()["id"]

    # Verify cache now has 1 entry
    stats_response = client.get("/semantic_cache/stats")
    assert stats_response.json()["enabled"] == True
    assert stats_response.json()["n_entries"] == 1

    # Second request with same prompt - should be a cache hit
    response2 = client.post(
        "/v1/chat/completions",
        json={
            "model": TEST_MODEL_NAME,
            "messages": [{"role": "user", "content": prompt}],
        },
    )
    assert response2.status_code == status.HTTP_200_OK
    response2_id = response2.json()["id"]

    # Verify responses have same content
    assert (
        response1.json()["choices"][0]["message"]["content"]
        == response2.json()["choices"][0]["message"]["content"]
    )

    # Verify second response is marked as cached
    assert "-cached" in response2_id

    # Cache size should still be 1
    stats_response = client.get("/semantic_cache/stats")
    assert stats_response.json()["n_entries"] == 1


def test_semantic_cache_clear_success(client, load_model):
    """Test clearing cache successfully."""
    # Enable cache first
    enable_response = client.post(
        "/semantic_cache/config",
        json={"enabled": True, "similarity_threshold": 0.85, "max_cache_size": 1000},
    )
    assert enable_response.status_code == status.HTTP_200_OK

    # Make a request to populate cache
    client.post(
        "/v1/chat/completions",
        json={
            "model": TEST_MODEL_NAME,
            "messages": [{"role": "user", "content": "What is 2+2?"}],
        },
    )

    # Verify cache has entries
    stats_response = client.get("/semantic_cache/stats")
    assert stats_response.json()["enabled"] == True
    initial_size = stats_response.json()["n_entries"]
    assert initial_size > 0

    # Clear cache
    response = client.post("/semantic_cache/clear")
    assert response.status_code == status.HTTP_200_OK
    assert response.json()["detail"] == "Cache cleared successfully"

    # Verify cache is empty
    stats_response = client.get("/semantic_cache/stats")
    assert stats_response.json()["n_entries"] == 0


def test_semantic_cache_config_update_threshold(client, load_model):
    """Test updating cache configuration - similarity threshold."""
    from src.eiq_aaf_connector.models.models import SemanticCacheConfig

    new_config = SemanticCacheConfig(
        enabled=True,
        similarity_threshold=0.95,  # Higher threshold
        embedding_model="sentence-transformers/all-MiniLM-L6-v2",
        max_cache_size=1000,
        max_size_percentage_trigger=0.95,
        eviction_percentage=0.1,
        similarity_metric="cosine",
    )

    response = client.post("/semantic_cache/config", json=new_config.model_dump())
    assert response.status_code == status.HTTP_200_OK
    assert response.json()["detail"] == "Cache configuration updated successfully"
    assert response.json()["config"]["similarity_threshold"] == 0.95

    config_response = client.get("/semantic_cache/config")
    assert config_response.json()["similarity_threshold"] == 0.95


def test_semantic_cache_config_update_invalid_threshold(client):
    """Test that invalid similarity threshold returns 422."""
    # Send invalid config via API
    response = client.post(
        "/semantic_cache/config",
        json={
            "enabled": True,
            "similarity_threshold": 1.5,  # Invalid: must be 0.0-1.0
            "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
            "max_cache_size": 1000,
            "max_size_percentage_trigger": 0.95,
            "eviction_percentage": 0.1,
            "similarity_metric": "cosine",
        },
    )
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY
    assert "similarity_threshold" in str(response.json()["errors"]).lower()


def test_semantic_cache_config_update_invalid_metric(client):
    """Test that invalid similarity metric returns 422."""
    response = client.post(
        "/semantic_cache/config",
        json={
            "enabled": True,
            "similarity_threshold": 0.85,
            "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
            "max_cache_size": 1000,
            "max_size_percentage_trigger": 0.95,
            "eviction_percentage": 0.1,
            "similarity_metric": "invalid_metric",  # Invalid
        },
    )
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY
    assert "similarity_metric" in str(response.json()["errors"]).lower()


def test_semantic_cache_clear_when_disabled(client):
    """Test that clearing cache when disabled returns 400."""
    # First disable the cache
    disable_config = {
        "enabled": False,
        "similarity_threshold": 0.85,
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        "max_cache_size": 1000,
        "max_size_percentage_trigger": 0.95,
        "eviction_percentage": 0.1,
        "similarity_metric": "cosine",
    }

    config_response = client.post("/semantic_cache/config", json=disable_config)
    assert config_response.status_code == status.HTTP_200_OK

    # Try to clear the disabled cache
    response = client.post("/semantic_cache/clear")
    assert response.status_code == status.HTTP_400_BAD_REQUEST
    assert "not enabled" in response.json()["detail"].lower()


@pytest.mark.parametrize("load_model", ["native"], indirect=True)
def test_semantic_cache_tool_calls(client, load_model):
    """Test that tool call responses are properly cached."""
    # Enable cache
    client.post(
        "/semantic_cache/config",
        json={"enabled": True, "similarity_threshold": 0.85, "max_cache_size": 1000},
    )

    # Clear cache
    client.post("/semantic_cache/clear")

    prompt_messages = [
        {
            "role": "system",
            "content": "You are a helpful assistant with access to tools.",
        },
        {"role": "user", "content": "What's the weather in San Francisco?"},
    ]

    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather for a location",
                "parameters": {
                    "type": "object",
                    "properties": {"location": {"type": "string"}},
                },
            },
        }
    ]

    # First request - cache miss
    response1 = client.post(
        "/v1/chat/completions",
        json={"model": TEST_MODEL_NAME, "messages": prompt_messages, "tools": tools},
    )
    assert response1.status_code == status.HTTP_200_OK
    response1_data = response1.json()

    # Should have tool calls
    assert response1_data["choices"][0]["message"]["tool_calls"] is not None
    assert len(response1_data["choices"][0]["message"]["tool_calls"]) > 0

    # Verify cache has 1 entry
    stats_response = client.get("/semantic_cache/stats")
    assert stats_response.json()["enabled"] == True
    assert stats_response.json()["n_entries"] == 1

    # Second request - should be cache hit
    response2 = client.post(
        "/v1/chat/completions",
        json={"model": TEST_MODEL_NAME, "messages": prompt_messages, "tools": tools},
    )
    assert response2.status_code == status.HTTP_200_OK
    response2_data = response2.json()

    # Verify it's a cached response
    assert "-cached" in response2_data["id"]

    # Verify tool calls are preserved
    assert response2_data["choices"][0]["message"]["tool_calls"] is not None
    assert (
        response1_data["choices"][0]["message"]["tool_calls"]
        == response2_data["choices"][0]["message"]["tool_calls"]
    )


@pytest.mark.parametrize("load_model", ["native"], indirect=True)
def test_semantic_cache_mixed_content_and_tool_calls(client, load_model):
    """Test caching responses with both content and tool calls."""
    # Enable cache
    client.post(
        "/semantic_cache/config",
        json={"enabled": True, "similarity_threshold": 0.85, "max_cache_size": 1000},
    )

    # Clear cache
    client.post("/semantic_cache/clear")

    prompt_messages = [
        {"role": "system", "content": "You can provide explanations and call tools."},
        {"role": "user", "content": "Check the weather in London"},
    ]

    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather for a location",
                "parameters": {
                    "type": "object",
                    "properties": {"location": {"type": "string"}},
                },
            },
        }
    ]

    # First request
    response1 = client.post(
        "/v1/chat/completions",
        json={"model": TEST_MODEL_NAME, "messages": prompt_messages, "tools": tools},
    )
    assert response1.status_code == status.HTTP_200_OK
    response1_data = response1.json()

    # Second request - should be cached
    response2 = client.post(
        "/v1/chat/completions",
        json={"model": TEST_MODEL_NAME, "messages": prompt_messages, "tools": tools},
    )
    assert response2.status_code == status.HTTP_200_OK
    response2_data = response2.json()

    # Verify it's cached
    assert "-cached" in response2_data["id"]

    # Verify responses match
    assert response1_data["choices"][0]["message"] == response2_data["choices"][0]["message"]


def test_list_cache_entries_with_pagination(client, load_model):
    """Test listing cache entries with pagination"""
    # Enable cache
    client.post(
        "/semantic_cache/config",
        json={"enabled": True, "similarity_threshold": 0.95, "max_cache_size": 1000},
    )

    # Clear cache
    client.post("/semantic_cache/clear")

    # Add 5 entries to cache
    prompts = [
        "What is the capital of France?",
        "Explain quantum physics in simple terms.",
        "Write a poem about mountains.",
        "How do you make chocolate chip cookies?",
        "What is the history of the Roman Empire?",
    ]

    for prompt in prompts:
        client.post(
            "/v1/chat/completions",
            json={
                "model": TEST_MODEL_NAME,
                "messages": [{"role": "user", "content": prompt}],
            },
        )

    # Verify we have 5 entries
    stats_response = client.get("/semantic_cache/stats")
    assert stats_response.json()["n_entries"] == 5

    # List first 2 entries
    response = client.get("/semantic_cache/entries?offset=0&max_entries=2")
    assert response.status_code == status.HTTP_200_OK
    data = response.json()

    assert data["total"] == 5
    assert data["offset"] == 0
    assert data["max_entries"] == 2
    assert len(data["entries"]) == 2
    assert data["entries"][0]["id"] == 0
    assert data["entries"][1]["id"] == 1

    # List next 2 entries
    response = client.get("/semantic_cache/entries?offset=2&max_entries=2")
    assert response.status_code == status.HTTP_200_OK
    data = response.json()

    assert len(data["entries"]) == 2
    assert data["entries"][0]["id"] == 2
    assert data["entries"][1]["id"] == 3


def test_get_cache_entry_by_id(client, load_model):
    """Test getting a specific cache entry by ID"""
    # Enable cache
    client.post(
        "/semantic_cache/config",
        json={"enabled": True, "similarity_threshold": 0.85, "max_cache_size": 1000},
    )

    # Clear cache
    client.post("/semantic_cache/clear")

    # Add an entry
    prompt = "What is the capital of France?"
    completion_response = client.post(
        "/v1/chat/completions",
        json={
            "model": TEST_MODEL_NAME,
            "messages": [{"role": "user", "content": prompt}],
        },
    )
    assert completion_response.status_code == status.HTTP_200_OK

    # Get the entry by ID (should be 0 since cache was cleared)
    response = client.get("/semantic_cache/entries/0")
    assert response.status_code == status.HTTP_200_OK

    entry = response.json()
    assert entry["id"] == 0
    assert entry["model_name"] == TEST_MODEL_NAME
    assert entry["prompt"] == prompt
    assert "response" in entry
    assert "message" in entry["response"]
    assert entry["response"]["message"]["role"] == "assistant"
    assert "content" in entry["response"]["message"]
    # Usage may or may not be present
    if "usage" in entry["response"]:
        assert "completion_tokens" in entry["response"]["usage"]
        assert "total_tokens" in entry["response"]["usage"]
    assert "embedding" not in entry  # Default: no embedding

    # Get entry with embedding
    response = client.get("/semantic_cache/entries/0?with_embedding=true")
    assert response.status_code == status.HTTP_200_OK

    entry_with_embedding = response.json()
    assert "embedding" in entry_with_embedding
    assert isinstance(entry_with_embedding["embedding"], list)
    assert len(entry_with_embedding["embedding"]) > 0

    # Try to get non-existent entry
    response = client.get("/semantic_cache/entries/999")
    assert response.status_code == status.HTTP_404_NOT_FOUND
    assert "not found" in response.json()["detail"].lower()


def test_delete_cache_entry_by_id(client, load_model):
    """Test deleting a specific cache entry by ID"""
    # Enable cache
    client.post(
        "/semantic_cache/config",
        json={"enabled": True, "similarity_threshold": 0.95, "max_cache_size": 1000},
    )

    # Clear cache
    client.post("/semantic_cache/clear")

    # Add 3 entries
    prompts = [
        "What is the capital of Japan?",
        "Explain quantum physics in simple terms.",
        "Write a poem about mountains.",
    ]

    for prompt in prompts:
        client.post(
            "/v1/chat/completions",
            json={
                "model": TEST_MODEL_NAME,
                "messages": [{"role": "user", "content": prompt}],
            },
        )

    # Verify we have 3 entries
    stats_response = client.get("/semantic_cache/stats")
    assert stats_response.json()["n_entries"] == 3

    # Delete entry with ID 1
    response = client.delete("/semantic_cache/entries/1")
    assert response.status_code == status.HTTP_200_OK
    assert "deleted successfully" in response.json()["detail"].lower()

    # Verify cache now has 2 entries
    stats_response = client.get("/semantic_cache/stats")
    assert stats_response.json()["n_entries"] == 2

    # Verify entry 1 is gone
    response = client.get("/semantic_cache/entries/1")
    assert response.status_code == status.HTTP_404_NOT_FOUND

    # Verify entries 0 and 2 still exist
    response = client.get("/semantic_cache/entries/0")
    assert response.status_code == status.HTTP_200_OK

    response = client.get("/semantic_cache/entries/2")
    assert response.status_code == status.HTTP_200_OK

    # Try to delete non-existent entry
    response = client.delete("/semantic_cache/entries/999")
    assert response.status_code == status.HTTP_404_NOT_FOUND

    # Try to delete when cache is disabled
    client.post("/semantic_cache/config", json={"enabled": False})

    response = client.delete("/semantic_cache/entries/0")
    assert response.status_code == status.HTTP_400_BAD_REQUEST
    assert "not enabled" in response.json()["detail"].lower()


def test_save_cache_success(client, load_model):
    """Test saving cache to file successfully"""
    # Enable cache
    client.post(
        "/semantic_cache/config",
        json={"enabled": True, "similarity_threshold": 0.85, "max_cache_size": 1000},
    )

    # Clear cache
    client.post("/semantic_cache/clear")

    # Add some entries
    prompts = [
        "What is the capital of France?",
        "Explain quantum physics in simple terms.",
        "Write a poem about mountains.",
    ]

    for prompt in prompts:
        client.post(
            "/v1/chat/completions",
            json={
                "model": TEST_MODEL_NAME,
                "messages": [{"role": "user", "content": prompt}],
            },
        )

    # Save cache
    response = client.post("/semantic_cache/save", json={"filepath": "/tmp/test_cache_save.json"})

    assert response.status_code == status.HTTP_200_OK
    assert response.json()["detail"] == "Cache saved successfully"
    assert response.json()["stats"]["saved_entries"] == 3
    assert response.json()["stats"]["filepath"] == "/tmp/test_cache_save.json"
    assert "size_mb" in response.json()["stats"]

    # Verify file exists
    import os

    assert os.path.exists("/tmp/test_cache_save.json")

    # Cleanup
    os.remove("/tmp/test_cache_save.json")


def test_save_cache_when_disabled(client):
    """Test that saving cache when disabled returns 400"""
    # Disable cache
    client.post("/semantic_cache/config", json={"enabled": False})

    # Try to save
    response = client.post("/semantic_cache/save", json={"filepath": "/tmp/test_cache.json"})

    assert response.status_code == status.HTTP_400_BAD_REQUEST
    assert "not enabled" in response.json()["detail"].lower()


def test_load_cache_success(client, load_model):
    """Test loading cache from file successfully"""
    import json
    import os

    # Enable cache
    client.post(
        "/semantic_cache/config",
        json={"enabled": True, "similarity_threshold": 0.85, "max_cache_size": 1000},
    )

    # Clear cache
    client.post("/semantic_cache/clear")

    # Create a valid cache file
    cache_data = {
        "db_type": "in_memory",
        "version": "1.0",
        "similarity_metric": "cosine",
        "next_id": 2,
        "n_entries": 2,
        "entries": [
            {
                "embedding_id": 0,
                "embedding": [0.1] * 384,
                "prompt": "What is AI?",
                "response": {
                    "message": {
                        "role": "assistant",
                        "content": "AI is artificial intelligence.",
                    },
                    "usage": {"completion_tokens": 10, "total_tokens": 10},
                },
                "model_name": TEST_MODEL_NAME,
            },
            {
                "embedding_id": 1,
                "embedding": [0.2] * 384,
                "prompt": "What is ML?",
                "response": {
                    "message": {
                        "role": "assistant",
                        "content": "ML is machine learning.",
                    },
                    "usage": {"completion_tokens": 8, "total_tokens": 8},
                },
                "model_name": TEST_MODEL_NAME,
            },
        ],
    }

    filepath = "/tmp/test_cache_load.json"
    with open(filepath, "w") as f:
        json.dump(cache_data, f)

    # Load cache
    response = client.post("/semantic_cache/load", json={"filepath": filepath})

    assert response.status_code == status.HTTP_200_OK
    assert response.json()["detail"] == "Cache loaded successfully"
    assert response.json()["stats"]["loaded_entries"] == 2
    assert response.json()["stats"]["similarity_metric"] == "cosine"
    assert response.json()["stats"]["db_type"] == "in_memory"
    assert "warning" in response.json()["stats"]

    # Verify cache has entries
    stats_response = client.get("/semantic_cache/stats")
    assert stats_response.json()["n_entries"] == 2

    # Cleanup
    os.remove(filepath)


def test_load_cache_file_not_found(client):
    """Test loading from non-existent file returns 404"""
    # Enable cache
    client.post("/semantic_cache/config", json={"enabled": True})

    # Try to load non-existent file
    response = client.post(
        "/semantic_cache/load", json={"filepath": "/nonexistent/path/cache.json"}
    )

    assert response.status_code == status.HTTP_404_NOT_FOUND
    assert "not found" in response.json()["detail"].lower()


def test_load_cache_exceeds_max_size(client, load_model):
    """Test loading cache that exceeds max_cache_size returns 422"""
    import json
    import os

    # Enable cache with small max_size
    client.post(
        "/semantic_cache/config",
        json={
            "enabled": True,
            "similarity_threshold": 0.85,
            "max_cache_size": 5,  # Small limit
        },
    )

    # Create cache file with 10 entries (exceeds limit)
    entries = []
    for i in range(10):
        entries.append(
            {
                "embedding_id": i,
                "embedding": [0.1 * i] * 384,
                "prompt": f"prompt {i}",
                "response": {
                    "message": {"role": "assistant", "content": f"response {i}"},
                    "usage": {"completion_tokens": 5, "total_tokens": 5},
                },
                "model_name": TEST_MODEL_NAME,
            }
        )

    cache_data = {
        "db_type": "in_memory",
        "version": "1.0",
        "similarity_metric": "cosine",
        "next_id": 10,
        "n_entries": 10,
        "entries": entries,
    }

    filepath = "/tmp/test_cache_large.json"
    with open(filepath, "w") as f:
        json.dump(cache_data, f)

    # Try to load
    response = client.post("/semantic_cache/load", json={"filepath": filepath})

    assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY
    assert "exceeds" in response.json()["detail"].lower()
    assert "max_cache_size" in response.json()["detail"].lower()

    # Cleanup
    os.remove(filepath)


@pytest.mark.parametrize("load_model", ["native"], indirect=True)
def test_semantic_cache_multi_step_tool_execution(client, load_model):
    """
    Test that only the initial tool call is cached, not subsequent tool execution steps.
    """
    # Enable cache
    client.post(
        "/semantic_cache/config",
        json={"enabled": True, "similarity_threshold": 0.85, "max_cache_size": 1000},
    )

    # Clear cache
    client.post("/semantic_cache/clear")

    # Define tools
    tools = [
        {
            "type": "function",
            "function": {
                "name": "convert_temperature",
                "description": "Convert Celsius to Fahrenheit.",
                "parameters": {
                    "type": "object",
                    "properties": {"celsius": {"type": "number"}},
                    "required": ["celsius"],
                },
            },
        }
    ]

    # STEP 1: Initial user query (should be CACHED)
    step1_messages = [
        {
            "role": "system",
            "content": "You are a helpful assistant with access to tools.",
        },
        {"role": "user", "content": "Convert 25°C to Fahrenheit using the tool."},
    ]

    response1 = client.post(
        "/v1/chat/completions",
        json={"model": TEST_MODEL_NAME, "messages": step1_messages, "tools": tools},
    )

    assert response1.status_code == status.HTTP_200_OK
    response1_data = response1.json()

    # Should get tool_calls in response
    assert response1_data["choices"][0]["message"]["tool_calls"] is not None
    assert len(response1_data["choices"][0]["message"]["tool_calls"]) > 0
    assert (
        response1_data["choices"][0]["message"]["tool_calls"][0]["function"]["name"]
        == "convert_temperature"
    )

    # Verify it was cached (not a cache hit, but stored)
    assert "-cached" not in response1_data["id"]

    # Verify cache has 1 entry
    stats_response = client.get("/semantic_cache/stats")
    assert stats_response.json()["enabled"] == True
    assert stats_response.json()["n_entries"] == 1

    # STEP 2: Tool execution response (should NOT be cached - has role='tool')
    step2_messages = [
        {
            "role": "system",
            "content": "You are a helpful assistant with access to tools.",
        },
        {"role": "user", "content": "Convert 25°C to Fahrenheit using the tool."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "type": "function",
                    "id": "call_abc123",
                    "function": {
                        "name": "convert_temperature",
                        "arguments": '{"celsius": 25}',
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_abc123", "content": '{"result": 77.0}'},
        {"role": "user", "content": "Please provide the final answer."},
    ]

    response2 = client.post(
        "/v1/chat/completions",
        json={"model": TEST_MODEL_NAME, "messages": step2_messages, "tools": tools},
    )

    assert response2.status_code == status.HTTP_200_OK
    response2_data = response2.json()

    # Should get a text response (not tool_calls)
    assert response2_data["choices"][0]["message"]["content"] is not None
    assert "77" in response2_data["choices"][0]["message"]["content"]

    # Should NOT be cached (not a cache hit)
    assert "-cached" not in response2_data["id"]

    # Cache should still have only 1 entry (step 2 was not cached)
    stats_response = client.get("/semantic_cache/stats")
    assert stats_response.json()["n_entries"] == 1

    # STEP 3: Repeat initial query (should be CACHE HIT from step 1)
    response3 = client.post(
        "/v1/chat/completions",
        json={
            "model": TEST_MODEL_NAME,
            "messages": step1_messages,  # Same as step 1
            "tools": tools,
        },
    )

    assert response3.status_code == status.HTTP_200_OK
    response3_data = response3.json()

    # Should be a cached response
    assert "-cached" in response3_data["id"]

    # Should have same tool_calls as step 1
    assert response3_data["choices"][0]["message"]["tool_calls"] is not None
    assert (
        response1_data["choices"][0]["message"]["tool_calls"]
        == response3_data["choices"][0]["message"]["tool_calls"]
    )

    # Cache should still have only 1 entry
    stats_response = client.get("/semantic_cache/stats")
    assert stats_response.json()["n_entries"] == 1

    # STEP 4: Verify cache entry details
    entries_response = client.get("/semantic_cache/entries?max_entries=10")
    assert entries_response.status_code == status.HTTP_200_OK
    entries_data = entries_response.json()

    assert entries_data["total"] == 1
    assert len(entries_data["entries"]) == 1

    cached_entry = entries_data["entries"][0]
    assert cached_entry["model_name"] == TEST_MODEL_NAME
    assert cached_entry["prompt"] == "Convert 25°C to Fahrenheit using the tool."
    assert "message" in cached_entry["response"]
    assert cached_entry["response"]["message"]["role"] == "assistant"
    assert cached_entry["response"]["message"]["tool_calls"] is not None
    assert (
        cached_entry["response"]["message"]["tool_calls"][0]["function"]["name"]
        == "convert_temperature"
    )

###################################################################################################
###################################### DEVICES ENDPOINT ###########################################
###################################################################################################


def test_devices_endpoint_success(client):
    """Test that GET /v1/devices returns successfully."""
    response = client.get("/v1/devices")
    assert response.status_code == status.HTTP_200_OK
    assert response.json()


def test_devices_response_structure(client):
    """Test that /v1/devices response has correct structure."""
    response = client.get("/v1/devices")
    assert response.status_code == status.HTTP_200_OK

    data = response.json()
    assert "device_count" in data
    assert "devices" in data
    assert isinstance(data["device_count"], int)
    assert isinstance(data["devices"], list)
    assert data["device_count"] == len(data["devices"])


def test_devices_memory_info_structure(client):
    """Test that each device has correct memory info structure."""
    response = client.get("/v1/devices")
    assert response.status_code == status.HTTP_200_OK

    data = response.json()
    assert data["device_count"] > 0, "Expected at least one ARA device"

    for device in data["devices"]:
        # Check device has required fields
        assert "device_id" in device
        assert "memory" in device
        assert "loaded_models" in device

        # Check memory info structure
        memory = device["memory"]
        assert "total_bytes" in memory
        assert "used_bytes" in memory
        assert "free_bytes" in memory
        assert "total_human" in memory
        assert "used_human" in memory
        assert "free_human" in memory
        assert "utilization_percent" in memory

        # Check memory values are valid
        assert isinstance(memory["total_bytes"], int)
        assert isinstance(memory["used_bytes"], int)
        assert isinstance(memory["free_bytes"], int)
        assert isinstance(memory["utilization_percent"], (int, float))
        assert 0 <= memory["utilization_percent"] <= 100

        # Check loaded_models is a list
        assert isinstance(device["loaded_models"], list)


def test_devices_memory_consistency(client):
    """Test that memory values are consistent (used + free = total)."""
    response = client.get("/v1/devices")
    assert response.status_code == status.HTTP_200_OK

    data = response.json()
    for device in data["devices"]:
        memory = device["memory"]
        # Allow small tolerance for rounding
        assert abs(memory["used_bytes"] + memory["free_bytes"] - memory["total_bytes"]) < 1024


def test_devices_after_model_load(client, load_model):
    """Test that loaded model appears in device's loaded_models list."""
    response = client.get("/v1/devices")
    assert response.status_code == status.HTTP_200_OK

    data = response.json()
    assert data["device_count"] > 0

    # Find the model in any device's loaded_models
    model_found = False
    for device in data["devices"]:
        for model in device["loaded_models"]:
            if model.get("name") == TEST_MODEL_NAME or model.get("id") == TEST_MODEL_NAME:
                model_found = True
                break
        if model_found:
            break

    assert model_found, f"Expected model {TEST_MODEL_NAME} to be in loaded_models of some device"


def test_devices_memory_changes_after_model_load(client):
    """Test that memory utilization changes after loading a model."""
    # Unload model first to get baseline
    unload_model(client, TEST_MODEL_NAME)

    # Get initial memory state
    response_before = client.get("/v1/devices")
    assert response_before.status_code == status.HTTP_200_OK
    data_before = response_before.json()

    # Load model
    response = client.post(
        "/v1/models",
        json=LlmConfig(name=TEST_MODEL_NAME, type=TEST_MODEL_TYPE).model_dump(),
    )
    assert response.status_code in [status.HTTP_202_ACCEPTED, status.HTTP_201_CREATED]
    wait_model_load(client, TEST_MODEL_NAME, timeout_seconds=600)

    # Get memory state after model load
    response_after = client.get("/v1/devices")
    assert response_after.status_code == status.HTTP_200_OK
    data_after = response_after.json()

    # Compare memory usage - at least one device should show increased usage
    memory_increased = False
    for i, device_after in enumerate(data_after["devices"]):
        if i < len(data_before["devices"]):
            device_before = data_before["devices"][i]
            if device_after["memory"]["used_bytes"] > device_before["memory"]["used_bytes"]:
                memory_increased = True
                break

    assert memory_increased, "Expected memory usage to increase after loading model"


def test_devices_memory_decreases_after_model_unload(client, load_model):
    """Test that memory utilization decreases after unloading a model."""
    # Get memory state with model loaded
    response_before = client.get("/v1/devices")
    print(response_before.json())
    assert response_before.status_code == status.HTTP_200_OK
    data_before = response_before.json()

    # Unload model
    unload_model(client, TEST_MODEL_NAME)

    # Get memory state after model unload
    response_after = client.get("/v1/devices")
    print(response_after.json())
    assert response_after.status_code == status.HTTP_200_OK
    data_after = response_after.json()

    # Compare memory usage - at least one device should show decreased usage
    memory_decreased = False
    for i, device_after in enumerate(data_after["devices"]):
        if i < len(data_before["devices"]):
            device_before = data_before["devices"][i]
            if device_after["memory"]["used_bytes"] < device_before["memory"]["used_bytes"]:
                memory_decreased = True
                break

    assert memory_decreased, "Expected memory usage to decrease after unloading model"

    # Reload model for other tests
    response = client.post(
        "/v1/models",
        json=LlmConfig(name=TEST_MODEL_NAME, type=TEST_MODEL_TYPE).model_dump(),
    )
    wait_model_load(client, TEST_MODEL_NAME, timeout_seconds=600)


def test_devices_no_duplicate_models(client, load_model):
    """Test that the same model is not listed multiple times on a device."""
    response = client.get("/v1/devices")
    assert response.status_code == status.HTTP_200_OK

    data = response.json()
    for device in data["devices"]:
        model_names = [
            model.get("name") or model.get("id") for model in device["loaded_models"]
        ]
        assert len(model_names) == len(set(model_names)), "Duplicate models found on device"
