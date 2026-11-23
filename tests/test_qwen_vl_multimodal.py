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

"""Shared multimodal tests for Qwen2.5-VL and Qwen3-VL.

A multimodal model accepts both image and video input (one per request), and
is the only QwenVL type that also accepts text-only prompts. Mixed
image+video requests are rejected: the runtime encodes a single media type
per request, so both together would degrade the output.
"""

import asyncio
import json
import threading
import time
from pathlib import Path

import pytest
from fastapi import status
from fastapi.testclient import TestClient
from starlette.types import Message, Scope

import src.eiq_aaf_connector.main as connector_main
from src.eiq_aaf_connector.main import app
from src.eiq_aaf_connector.models.models import LlmConfig

from .common.llm_helpers import (
    count_repeated_ngrams,
    repeated_token_ratio,
    unload_model,
    wait_model_load,
)
from .common.qwen_vl_helpers import (
    extract_content_from_chunks,
    image_to_data_uri,
    parse_sse_response,
    video_to_data_uri,
)
from .common.test_setup import (
    TEST_QWEN_VL_MULTIMODAL_MODEL_NAME,
    TEST_QWEN_VL_MULTIMODAL_MODEL_TYPE,
    TEST_QWEN3_VL_MULTIMODAL_MODEL_NAME,
    TEST_QWEN3_VL_MULTIMODAL_MODEL_TYPE,
)


@pytest.fixture(
    scope="module",
    params=[
        pytest.param(
            (TEST_QWEN_VL_MULTIMODAL_MODEL_NAME, TEST_QWEN_VL_MULTIMODAL_MODEL_TYPE),
            id="qwen2.5",
        ),
        pytest.param(
            (TEST_QWEN3_VL_MULTIMODAL_MODEL_NAME, TEST_QWEN3_VL_MULTIMODAL_MODEL_TYPE),
            id="qwen3",
        ),
    ],
)
def model_config(request):
    """Run the shared tests for each multimodal model configuration."""
    return request.param


@pytest.fixture(scope="module")
def model_name(model_config):
    """Return the current model name."""
    return model_config[0]


@pytest.fixture(scope="module")
def model_type(model_config):
    """Return the current model type."""
    return model_config[1]


@pytest.fixture(scope="module")
def client():
    """Create a TestClient with lifespan context"""
    with TestClient(app) as test_client:
        yield test_client

# Test asset paths - these should be created in the tests/assets directory
ASSETS_DIR = Path(__file__).parent / "assets"
VIDEO_SHORT_PATH = ASSETS_DIR / "fire_bbq_cropped.mp4"  # max 8 second video
VIDEO_CAT_PATH = ASSETS_DIR / "test_video_cat.mp4"  # Video of a cat
VIDEO_DOG_PATH = ASSETS_DIR / "test_video_dog.mp4"  # Video of a dog
IMAGE_PATH = ASSETS_DIR / "test_image.jpg"  # Simple test image
ONE_TIME_IMAGE = ASSETS_DIR / "image.jpg" # use once to avoid caching

###################################################################################################
###################################### FIXTURES ###################################################
###################################################################################################


@pytest.fixture(scope="module")
def check_assets():
    """Check that required test assets exist."""
    required_assets = [
        VIDEO_SHORT_PATH,
        VIDEO_CAT_PATH,
        VIDEO_DOG_PATH,
        IMAGE_PATH,
    ]
    missing_assets = [asset for asset in required_assets if not asset.exists()]

    if missing_assets:
        pytest.skip(f"Missing required test assets: {[str(a) for a in missing_assets]}")

    # Create assets directory if it doesn't exist
    ASSETS_DIR.mkdir(exist_ok=True)


@pytest.fixture(scope="module")
def load_multimodal_model(client, check_assets, model_name, model_type):
    """Load the current model for tests using this fixture."""

    # Load the multimodal model
    response = client.post(
        "/v1/models",
        json=LlmConfig(
            name=model_name,
            type=model_type,
            tool_calling="none",
        ).model_dump(),
    )

    assert response.status_code in [status.HTTP_202_ACCEPTED, status.HTTP_201_CREATED]
    try:
        wait_model_load(client, model_name)
        yield
    finally:
        # Unload the current model before switching configurations.
        unload_model(client, model_name)


@pytest.fixture
def slow_down_tests():
    """Add delay between tests to prevent resource contention."""
    yield
    time.sleep(2)


###################################################################################################
###################################### MODEL LOADING ##############################################
###################################################################################################


def test_multimodal_model_loading(client, check_assets, model_name, model_type):
    """Test that the multimodal model can be loaded successfully."""
    unload_model(client, model_name)

    response = client.post(
        "/v1/models",
        json=LlmConfig(
            name=model_name, type=model_type
        ).model_dump(),
    )

    assert response.status_code == status.HTTP_202_ACCEPTED
    assert response.json()["detail"] == "Loading in progress."

    wait_model_load(client, model_name)

    # Verify model is ready
    response = client.get(f"/v1/models/{model_name}")
    assert response.status_code == status.HTTP_200_OK
    assert response.json()["data"]["ready"] == True


def test_multimodal_model_info(client, load_multimodal_model, model_name):
    """Test retrieving model information."""
    response = client.get(f"/v1/models/{model_name}")

    assert response.status_code == status.HTTP_200_OK
    assert response.json()["data"]["id"] == model_name
    assert response.json()["data"]["ready"] == True


###################################################################################################
###################################### SINGLE MESSAGE TESTS #######################################
###################################################################################################


def test_single_message_image_file_path(client, load_multimodal_model, slow_down_tests, model_name):
    """Test request with single message containing image as file path."""
    response = client.post(
        "/v1/chat/completions/",
        json={
            "model": model_name,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Describe this image."},
                        {"type": "image_url", "image_url": {"url": str(IMAGE_PATH)}},
                    ],
                }
            ],
        },
    )

    assert response.status_code == status.HTTP_200_OK
    assert response.json()["id"]
    content = response.json()["choices"][0]["message"]["content"]
    assert len(content) > 0
    print(f"Image description (file path): {content}")


def test_single_message_image_data_uri(client, load_multimodal_model, slow_down_tests, model_name):
    """Test request with single message containing image as data URI."""
    image_data_uri = image_to_data_uri(IMAGE_PATH)

    response = client.post(
        "/v1/chat/completions/",
        json={
            "model": model_name,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What do you see in this image?"},
                        {"type": "image_url", "image_url": {"url": image_data_uri}},
                    ],
                }
            ],
        },
    )

    assert response.status_code == status.HTTP_200_OK
    assert response.json()["id"]
    content = response.json()["choices"][0]["message"]["content"]
    assert len(content) > 0
    print(f"Image description (data URI): {content}")


def test_single_message_video_file_path(client, load_multimodal_model, slow_down_tests, model_name):
    """Test request with single message containing video as file path."""
    response = client.post(
        "/v1/chat/completions/",
        json={
            "model": model_name,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Describe what is happening in this video."},
                        {
                            "type": "video_url",
                            "video_url": {"url": str(VIDEO_SHORT_PATH)},
                        },
                    ],
                }
            ],
        },
    )

    assert response.status_code == status.HTTP_200_OK
    assert response.json()["id"]
    content = response.json()["choices"][0]["message"]["content"]
    assert len(content) > 0
    print(f"Video description (file path): {content}")


def test_single_message_video_data_uri(client, load_multimodal_model, slow_down_tests, model_name):
    """Test request with single message containing video as data URI."""
    video_data_uri = video_to_data_uri(VIDEO_SHORT_PATH)

    response = client.post(
        "/v1/chat/completions/",
        json={
            "model": model_name,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What do you see in this video?"},
                        {"type": "video_url", "video_url": {"url": video_data_uri}},
                    ],
                }
            ],
        },
    )

    assert response.status_code == status.HTTP_200_OK
    assert response.json()["id"]
    content = response.json()["choices"][0]["message"]["content"]
    assert len(content) > 0
    print(f"Video description (data URI): {content}")


def test_single_message_long_video(client, load_multimodal_model, slow_down_tests, model_name):
    """Test that long videos are preprocessed correctly (should be converted to 8s, 2 FPS, 336x336)."""
    response = client.post(
        "/v1/chat/completions/",
        json={
            "model": model_name,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Summarize this video."},
                        {
                            "type": "video_url",
                            "video_url": {"url": str(VIDEO_CAT_PATH)},
                        },
                    ],
                }
            ],
        },
    )

    assert response.status_code == status.HTTP_200_OK
    assert response.json()["id"]
    content = response.json()["choices"][0]["message"]["content"]
    assert len(content) > 0
    print(f"Long video summary: {content}")


###################################################################################################
###################################### MIXED MEDIA TESTS ##########################################
###################################################################################################
# Mixed image+video requests are rejected for every QwenVL model type: the
# video and image types reject them on the wrong media type, and the
# multimodal type rejects them explicitly because the runtime encodes a
# single media type per request. Message verified against a live connector.


def test_mixed_image_and_video_is_rejected(client, load_multimodal_model, slow_down_tests, model_name):
    """Test that a request with both image and video is rejected.

    The runtime encodes a single media type per request; passing both would
    leave one media's placeholder tokens unreplaced and degrade the output.
    """
    response = client.post(
        "/v1/chat/completions/",
        json={
            "model": model_name,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "discribe the content of image and video"},
                        {"type": "image_url", "image_url": {"url": str(IMAGE_PATH)}},
                        {
                            "type": "video_url",
                            "video_url": {"url": str(VIDEO_SHORT_PATH)},
                        },
                    ],
                }
            ],
        },
    )

    assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY
    assert (
        response.json()["detail"]
        == "Multimodal Model supports either Image or Video input, not both."
    )


###################################################################################################
###################################### MULTI-MESSAGE TESTS ########################################
###################################################################################################


def test_multi_message_conversation_image_in_last(client, load_multimodal_model, slow_down_tests, model_name):
    """Test multi-message conversation with image in the last message."""
    response = client.post(
        "/v1/chat/completions/",
        json={
            "model": model_name,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a helpful image analysis assistant.",
                },
                {"role": "user", "content": "I'm going to show you an image."},
                {
                    "role": "assistant",
                    "content": "Sure, I'm ready to analyze the image.",
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Please describe what you see."},
                        {"type": "image_url", "image_url": {"url": str(IMAGE_PATH)}},
                    ],
                },
            ],
        },
    )

    assert response.status_code == status.HTTP_200_OK
    assert response.json()["id"]
    content = response.json()["choices"][0]["message"]["content"]
    assert len(content) > 0
    print(f"Multi-message image response: {content}")


def test_multi_message_conversation_video_in_last(client, load_multimodal_model, slow_down_tests, model_name):
    """Test multi-message conversation with video in the last message."""
    response = client.post(
        "/v1/chat/completions/",
        json={
            "model": model_name,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a helpful video analysis assistant.",
                },
                {"role": "user", "content": "I'm going to show you a video."},
                {
                    "role": "assistant",
                    "content": "Sure, I'm ready to analyze the video.",
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Please describe what you see."},
                        {
                            "type": "video_url",
                            "video_url": {"url": str(VIDEO_CAT_PATH)},
                        },
                    ],
                },
            ],
        },
    )

    assert response.status_code == status.HTTP_200_OK
    assert response.json()["id"]
    content = response.json()["choices"][0]["message"]["content"]
    assert len(content) > 0
    print(f"Multi-message video response: {content}")


def test_multi_message_video_in_previous_message(client, load_multimodal_model, slow_down_tests, model_name):
    """Test conversation where video was sent in a previous message."""
    response = client.post(
        "/v1/chat/completions/",
        json={
            "model": model_name,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Look at this video."},
                        {
                            "type": "video_url",
                            "video_url": {"url": str(VIDEO_DOG_PATH)},
                        },
                    ],
                },
                {"role": "assistant", "content": "I can see the video."},
                {"role": "user", "content": "What animal is in the video?"},
            ],
        },
    )

    assert response.status_code == status.HTTP_200_OK
    assert response.json()["id"]
    content = response.json()["choices"][0]["message"]["content"]
    assert len(content) > 0
    print(f"Previous video reference response: {content}")


###################################################################################################
############################# POST-PROCESSING STRATEGIES FOR COMPLETION ###########################
###################################################################################################


def test_completion_params_greedy_consistent_output(client, load_multimodal_model, model_name):
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What is this?"},
                {"type": "image_url", "image_url": {"url": str(IMAGE_PATH)}},
            ],
        }
    ]

    response1 = client.post(
        "/v1/chat/completions",
        json={
            "model": model_name,
            "messages": messages,
            "temperature": 0.0,
            "top_k": 0,
            "top_p": 0.0,
        },
    )
    assert response1.status_code == status.HTTP_200_OK

    response2 = client.post(
        "/v1/chat/completions",
        json={
            "model": model_name,
            "messages": messages,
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


def test_completion_params_greedy_strategy_consistent_output(client, load_multimodal_model, model_name):
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What is this?"},
                {"type": "image_url", "image_url": {"url": str(IMAGE_PATH)}},
            ],
        }
    ]

    response1 = client.post(
        "/v1/chat/completions",
        json={
            "model": model_name,
            "messages": messages,
            "post_processing_strategy": "greedy",
        },
    )
    assert response1.status_code == status.HTTP_200_OK

    response2 = client.post(
        "/v1/chat/completions",
        json={
            "model": model_name,
            "messages": messages,
            "post_processing_strategy": "greedy",
        },
    )
    assert response2.status_code == status.HTTP_200_OK

    # Outputs should be identical with greedy strategy
    output1 = response1.json()["choices"][0]["message"]["content"]
    output2 = response2.json()["choices"][0]["message"]["content"]
    assert output1 == output2


@pytest.mark.flaky(reruns=3, reruns_delay=5)
def test_repeat_penalty_effect_with_image(client, load_multimodal_model, slow_down_tests, model_name):
    prompt = (
        "Describe this image as a rhythmic chant. "
        "Deliberately repeat short words and phrases many times."
    )

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": str(IMAGE_PATH)}},
            ],
        }
    ]

    baseline_response = client.post(
        "/v1/chat/completions",
        json={
            "model": model_name,
            "messages": messages,
            "temperature": 0.0,
            "top_k": 0,
            "top_p": 0.0,
            "max_completion_tokens": 96,
            "repeat_penalty": 1.0,
        },
    )
    assert baseline_response.status_code == status.HTTP_200_OK, baseline_response.json()

    penalized_response = client.post(
        "/v1/chat/completions",
        json={
            "model": model_name,
            "messages": messages,
            "temperature": 0.0,
            "top_k": 0,
            "top_p": 0.0,
            "max_completion_tokens": 96,
            "repeat_penalty": 2.0,
        },
    )
    assert penalized_response.status_code == status.HTTP_200_OK, penalized_response.json()

    baseline_output = baseline_response.json()["choices"][0]["message"]["content"]
    penalized_output = penalized_response.json()["choices"][0]["message"]["content"]

    baseline_ratio = repeated_token_ratio(baseline_output)
    penalized_ratio = repeated_token_ratio(penalized_output)

    print(
        f"repeat_penalty(image): repeated_token_ratio baseline={baseline_ratio:.4f}, "
        f"penalized={penalized_ratio:.4f}"
    )
    assert penalized_ratio <= baseline_ratio


@pytest.mark.flaky(reruns=3, reruns_delay=5)
def test_repeat_penalty_effect_with_video(client, load_multimodal_model, slow_down_tests, model_name):
    prompt = (
        "Describe this video as a rhythmic chant. "
        "Deliberately repeat short words and phrases many times."
    )

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "video_url", "video_url": {"url": str(VIDEO_SHORT_PATH)}},
            ],
        }
    ]

    baseline_response = client.post(
        "/v1/chat/completions",
        json={
            "model": model_name,
            "messages": messages,
            "temperature": 0.0,
            "top_k": 0,
            "top_p": 0.0,
            "max_completion_tokens": 96,
            "repeat_penalty": 1.0,
        },
    )
    assert baseline_response.status_code == status.HTTP_200_OK, baseline_response.json()

    penalized_response = client.post(
        "/v1/chat/completions",
        json={
            "model": model_name,
            "messages": messages,
            "temperature": 0.0,
            "top_k": 0,
            "top_p": 0.0,
            "max_completion_tokens": 96,
            "repeat_penalty": 2.0,
        },
    )
    assert penalized_response.status_code == status.HTTP_200_OK, penalized_response.json()

    baseline_output = baseline_response.json()["choices"][0]["message"]["content"]
    penalized_output = penalized_response.json()["choices"][0]["message"]["content"]

    baseline_ratio = repeated_token_ratio(baseline_output)
    penalized_ratio = repeated_token_ratio(penalized_output)

    print(
        f"repeat_penalty(video): repeated_token_ratio baseline={baseline_ratio:.4f}, "
        f"penalized={penalized_ratio:.4f}"
    )
    assert penalized_ratio <= baseline_ratio


@pytest.mark.flaky(reruns=3, reruns_delay=5)
def test_ngram_penalty_effect_with_image(client, load_multimodal_model, slow_down_tests, model_name):
    prompt = (
        "Describe this image with repeated pattern words: "
        "alpha beta gamma alpha beta gamma."
    )

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": str(IMAGE_PATH)}},
            ],
        }
    ]

    baseline_response = client.post(
        "/v1/chat/completions",
        json={
            "model": model_name,
            "messages": messages,
            "temperature": 0.0,
            "top_k": 0,
            "top_p": 0.0,
            "max_completion_tokens": 96,
            "ngram_penalty": 0,
        },
    )
    assert baseline_response.status_code == status.HTTP_200_OK, baseline_response.json()

    penalized_response = client.post(
        "/v1/chat/completions",
        json={
            "model": model_name,
            "messages": messages,
            "temperature": 0.0,
            "top_k": 0,
            "top_p": 0.0,
            "max_completion_tokens": 96,
            "ngram_penalty": 3,
        },
    )
    assert penalized_response.status_code == status.HTTP_200_OK, penalized_response.json()

    baseline_output = baseline_response.json()["choices"][0]["message"]["content"]
    penalized_output = penalized_response.json()["choices"][0]["message"]["content"]

    baseline_repeated_trigrams = count_repeated_ngrams(baseline_output, 3)
    penalized_repeated_trigrams = count_repeated_ngrams(penalized_output, 3)

    print(
        f"ngram_penalty(image): repeated_trigrams baseline={baseline_repeated_trigrams}, "
        f"penalized={penalized_repeated_trigrams}"
    )
    assert penalized_repeated_trigrams <= baseline_repeated_trigrams


@pytest.mark.flaky(reruns=3, reruns_delay=5)
def test_ngram_penalty_effect_with_video(client, load_multimodal_model, slow_down_tests, model_name):
    prompt = (
        "Describe this video with repeated pattern words: "
        "alpha beta gamma alpha beta gamma."
    )

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "video_url", "video_url": {"url": str(VIDEO_SHORT_PATH)}},
            ],
        }
    ]

    baseline_response = client.post(
        "/v1/chat/completions",
        json={
            "model": model_name,
            "messages": messages,
            "temperature": 0.0,
            "top_k": 0,
            "top_p": 0.0,
            "max_completion_tokens": 96,
            "ngram_penalty": 0,
        },
    )
    assert baseline_response.status_code == status.HTTP_200_OK, baseline_response.json()

    penalized_response = client.post(
        "/v1/chat/completions",
        json={
            "model": model_name,
            "messages": messages,
            "temperature": 0.0,
            "top_k": 0,
            "top_p": 0.0,
            "max_completion_tokens": 96,
            "ngram_penalty": 3,
        },
    )
    assert penalized_response.status_code == status.HTTP_200_OK, penalized_response.json()

    baseline_output = baseline_response.json()["choices"][0]["message"]["content"]
    penalized_output = penalized_response.json()["choices"][0]["message"]["content"]

    baseline_repeated_trigrams = count_repeated_ngrams(baseline_output, 3)
    penalized_repeated_trigrams = count_repeated_ngrams(penalized_output, 3)

    print(
        f"ngram_penalty(video): repeated_trigrams baseline={baseline_repeated_trigrams}, "
        f"penalized={penalized_repeated_trigrams}"
    )
    assert penalized_repeated_trigrams <= baseline_repeated_trigrams


###################################################################################################
###################################### STREAMING TESTS ############################################
###################################################################################################


def test_streaming_single_video(client, load_multimodal_model, slow_down_tests, model_name):
    """Test streaming response with video input."""
    response = client.post(
        "/v1/chat/completions/",
        json={
            "model": model_name,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Describe this video briefly."},
                        {
                            "type": "video_url",
                            "video_url": {"url": str(VIDEO_SHORT_PATH)},
                        },
                    ],
                }
            ],
            "stream": True,
        },
    )

    assert response.status_code == status.HTTP_200_OK
    assert "text/event-stream" in response.headers["content-type"]

    chunks = parse_sse_response(response.text)

    # Verify we received multiple chunks
    assert len(chunks) > 1, "Should receive multiple streaming chunks"

    # Verify chunk structure
    first_chunk = chunks[0]
    assert first_chunk["object"] == "chat.completion.chunk"
    assert first_chunk["model"] == model_name
    assert "role" in first_chunk["choices"][0]["delta"]

    # Verify final chunk
    final_chunk = chunks[-1]
    assert final_chunk["choices"][0]["finish_reason"] == "stop"

    # Verify content
    full_content = extract_content_from_chunks(chunks)
    assert len(full_content) > 0
    print(f"Streaming video response: {full_content}")


def test_image_stream_disconnection_handling(
    client, load_multimodal_model, slow_down_tests, model_name
):
    """Verify disconnection handling for text+image inference.

    Without correct disconnect handling, the response generator may close while
    the generation worker is still running. If cleanup removes the worker from
    _active_generations, cancel cannot find or stop that inference. A subsequent
    request can then generate concurrently on the same model and produce
    garbled output.

    To try to reproduce the problem:
      1. Complete a greedy text+image request to obtain output as the baseline.
      2. Repeat the request in streaming mode and disconnect after six nonempty
         text chunks, while the generation worker is still alive.
      3. Send cancel. In the faulty implementation, _active_generations is empty
         even though the worker is still running.
      4. Submit the request again and read its complete output.

    Matching the retry output to the complete, uncancelled baseline verifies
    recovery without garbled output for this sequence. An empty active list is
    a symptom of the faulty implementation, not a required assertion for a
    corrected implementation.
    """
    #min_output_tokens = 128
    cut_after_chunks = 6
    request_body = {
        "model": model_name,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "Describe this image in English in at least 200 words. "
                            "Discuss the visible objects, setting, colors, positions "
                            "and relationships in several detailed paragraphs."
                        ),
                    },
                    {"type": "image_url", "image_url": {"url": str(IMAGE_PATH)}},
                ],
            }
        ],
        "max_completion_tokens": 200,
        "temperature": 0.0,
        "top_k": 0,
        "top_p": 0.0,
    }
    baseline = client.post("/v1/chat/completions", json=request_body)
    assert baseline.status_code == status.HTTP_200_OK, baseline.text
    baseline_data = baseline.json()
    baseline_text = baseline_data["choices"][0]["message"]["content"]
    assert baseline_text.strip(), "The uncancelled baseline must contain text"
    #assert baseline_data["usage"]["completion_tokens"] >= min_output_tokens, (
    #    "The uncancelled baseline must actually generate at least 128 tokens"
    #)

    assert connector_main.model_manager is not None
    model = connector_main.model_manager.models[model_name]
    response_ready = threading.Event()
    disconnected = threading.Event()
    partial_chunks = []
    first_workers: list[threading.Thread] = []
    content_chunks = 0
    response_status = None
    running_at_disconnect = False

    # interrupt_stream simulates a streaming request that gets
    # interrupted after a certain number of content chunks.
    # TestClient buffers SSE; deliver http.disconnect directly on its existing event loop.
    async def interrupt_stream():
        nonlocal content_chunks, response_status, running_at_disconnect
        disconnect_requested = asyncio.Event()
        body_sent = False

        # Return the initial HTTP request with the body containing the streaming request.
        # Then wait for a disconnect request to be triggered by the streaming response.
        async def receive() -> Message:
            nonlocal body_sent
            if not body_sent:
                body_sent = True
                return {
                    "type": "http.request",
                    "body": json.dumps({**request_body, "stream": True}).encode(),
                    "more_body": False,
                }
            await disconnect_requested.wait()
            disconnected.set()
            response_ready.set()
            return {"type": "http.disconnect"}

        # Get response chunks and trigger disconnect after reaching the cut-off.
        async def send(message: Message) -> None:
            nonlocal content_chunks, response_status, running_at_disconnect
            if message["type"] == "http.response.start":
                response_status = message["status"]
            elif message["type"] == "http.response.body" and not disconnect_requested.is_set():
                for chunk in parse_sse_response(message.get("body", b"").decode()):
                    partial_chunks.append(chunk)
                    if extract_content_from_chunks([chunk]):
                        content_chunks += 1
                    if content_chunks == cut_after_chunks:
                        first_workers.extend(model._active_generations)
                        running_at_disconnect = any(
                            worker.is_alive() for worker in first_workers
                        )
                        disconnect_requested.set()
                        break

        scope: Scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/v1/chat/completions",
            "raw_path": b"/v1/chat/completions",
            "query_string": b"",
            "root_path": "",
            "headers": [(b"content-type", b"application/json")],
            "client": ("testclient", 50000),
            "server": ("testserver", 80),
            "state": client.app_state.copy(),
        }
        await app(scope, receive, send)

    assert client.portal is not None
    first_request = client.portal.start_task_soon(interrupt_stream)
    first_request.add_done_callback(lambda future: response_ready.set())
    try:
        assert response_ready.wait(timeout=120), "First streaming request did not respond"
        if not disconnected.is_set():
            first_request.result(timeout=0)
            pytest.fail("First inference finished before the stream could be disconnected")
        assert response_status == status.HTTP_200_OK
        assert content_chunks == cut_after_chunks
        assert running_at_disconnect, "The disconnect must occur while generation is running"
        assert all(
            chunk["choices"][0].get("finish_reason") is None for chunk in partial_chunks
        )

        # Once the first streaming request has been disconnected,
        # send a cancel request to the model. 
        # Since the first request was disconnected, canceling actually does nothing.
        cancelled = client.post(f"/v1/models/{model_name}/cancel")
        assert cancelled.status_code == status.HTTP_200_OK, cancelled.text
        assert cancelled.json()["model"] == model_name
        first_request.result(timeout=120)

        # Send the same request again to verify that the model can still
        # produce a complete response after the previous disconnect.
        # Since the image+text is same as the previous request, and media cache is used,
        # the output should match the baseline.
        retry = client.post(
            "/v1/chat/completions",
            json={**request_body, "stream": True},
        )
        assert retry.status_code == status.HTTP_200_OK, retry.text
        assert "text/event-stream" in retry.headers["content-type"]
        retry_chunks = parse_sse_response(retry.text)
        assert retry_chunks, "The retry must produce streaming chunks"
        assert retry_chunks[-1]["choices"][0]["finish_reason"] == "stop"
        retry_text = extract_content_from_chunks(retry_chunks)
        assert retry_text == baseline_text, (
            f"Retry output differs from the uncancelled greedy baseline: {retry_text!r}"
        )

    finally:
        workers = set(first_workers) | set(model._active_generations)
        if any(worker.is_alive() for worker in workers):
            assert model.model is not None
            model.model.stop()
        for worker in workers:
            worker.join(timeout=120)
            assert not worker.is_alive(), "Generation worker survived test cleanup"
        if not first_request.done():
            first_request.cancel()
        model._cancel_event.clear()


###################################################################################################
###################################### METRICS ####################################################
###################################################################################################


def test_metrics(client, load_multimodal_model, slow_down_tests, model_name):
    """Test request with single message containing image, then retrieve metrics."""

    # Use a new image to avoid caching which makes the vision inference time zero.
    response = client.post(
        "/v1/chat/completions/",
        json={
            "model": model_name,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Describe this image."},
                        {"type": "image_url", "image_url": {"url": str(ONE_TIME_IMAGE)}},
                    ],
                }
            ],
        },
    )
    assert response.status_code == status.HTTP_200_OK

    response = client.get(
        f"/metrics/?model_name={model_name}"
    )
    assert response.status_code == status.HTTP_200_OK

    data = response.json()

    # Verify that the top-level dictionary contains only the requested model name.
    assert isinstance(data, dict)
    assert set(data) == {model_name}

    # Verify that the model metrics contain last and history.
    metrics = data[model_name]
    assert isinstance(metrics, dict)
    assert {"last", "history"} <= metrics.keys()

    # Verify that last contains all required fields.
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

    # No request ID was provided.
    assert last["request_id"] is None

    # Image inference should have a positive vision inference time.
    assert last["vision_inference_time"] > 0

    # Verify that history is a list; an empty list is allowed.
    assert isinstance(metrics["history"], list)


###################################################################################################
###################################### ERROR HANDLING TESTS #######################################
###################################################################################################


def test_request_without_media(client, load_multimodal_model, slow_down_tests, model_name):
    """Test that a text-only request is accepted for the multimodal type."""
    response = client.post(
        "/v1/chat/completions/",
        json={
            "model": model_name,
            "messages": [{"role": "user", "content": "Hello, how are you?"}],
        },
    )

    assert response.status_code == status.HTTP_200_OK
    assert response.json()["id"]
    content = response.json()["choices"][0]["message"]["content"]
    assert len(content) > 0
    print(f"Text-only response: {content}")


def test_request_with_text_only_content_parts(client, load_multimodal_model, slow_down_tests, model_name):
    """Test request with text content parts but no media."""
    response = client.post(
        "/v1/chat/completions/",
        json={
            "model": model_name,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Analyze this."},
                        {"type": "text", "text": "Please provide details."},
                    ],
                }
            ],
        },
    )

    assert response.status_code == status.HTTP_200_OK
    assert response.json()["id"]
    content = response.json()["choices"][0]["message"]["content"]
    assert len(content) > 0
    print(f"Text-only content parts response: {content}")


def test_request_with_invalid_image_path(client, load_multimodal_model, slow_down_tests, model_name):
    """Test request with non-existent image file."""
    response = client.post(
        "/v1/chat/completions/",
        json={
            "model": model_name,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Describe this image."},
                        {"type": "image_url", "image_url": {"url": "/nonexistent/image.jpg"}},
                    ],
                }
            ],
        },
    )

    assert response.status_code == status.HTTP_404_NOT_FOUND


def test_request_with_invalid_video_path(client, load_multimodal_model, slow_down_tests, model_name):
    """Test request with non-existent video file."""
    response = client.post(
        "/v1/chat/completions/",
        json={
            "model": model_name,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Describe this video."},
                        {
                            "type": "video_url",
                            "video_url": {"url": "/nonexistent/video.mp4"},
                        },
                    ],
                }
            ],
        },
    )

    assert response.status_code == status.HTTP_404_NOT_FOUND


def test_request_with_invalid_data_uri(client, load_multimodal_model, slow_down_tests, model_name):
    """Test request with malformed data URI."""
    response = client.post(
        "/v1/chat/completions/",
        json={
            "model": model_name,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Analyze this."},
                        {"type": "video_url", "video_url": {"url": "data:invalid"}},
                    ],
                }
            ],
        },
    )

    assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY


###################################################################################################
###################################### SEMANTIC CACHE TESTS #######################################
###################################################################################################


def test_semantic_cache_not_supported_for_vlm(client, load_multimodal_model, slow_down_tests, model_name):
    """Test that multimodal VLM requests do not use the semantic cache even when enabled."""
    # Enable semantic cache
    enable_response = client.post(
        "/semantic_cache/config",
        json={"enabled": True, "similarity_threshold": 0.85, "max_cache_size": 1000},
    )
    assert enable_response.status_code == status.HTTP_200_OK

    # Clear cache
    clear_response = client.post("/semantic_cache/clear")
    assert clear_response.status_code == status.HTTP_200_OK

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What do you see in this image?"},
                {"type": "image_url", "image_url": {"url": str(IMAGE_PATH)}},
            ],
        }
    ]

    response1 = client.post(
        "/v1/chat/completions/",
        json={"model": model_name, "messages": messages},
    )
    assert response1.status_code == status.HTTP_200_OK
    assert "-cached" not in response1.json()["id"]

    # Verify cache has 0 entries (VLM responses should not be cached)
    stats_response = client.get("/semantic_cache/stats")
    assert stats_response.json()["n_entries"] == 0, "VLM responses should not be cached"

    # Make second identical request
    response2 = client.post(
        "/v1/chat/completions/",
        json={"model": model_name, "messages": messages},
    )
    assert response2.status_code == status.HTTP_200_OK
    assert "-cached" not in response2.json()["id"]

    stats_response = client.get("/semantic_cache/stats")
    assert stats_response.json()["n_entries"] == 0, "VLM responses should not be cached"

    # Disable semantic cache for cleanup
    disable_response = client.post(
        "/semantic_cache/config",
        json={"enabled": False, "similarity_threshold": 0.85, "max_cache_size": 1000},
    )
    assert disable_response.status_code == status.HTTP_200_OK


###################################################################################################
###################################### MAX_PROMPT_SIZE TESTS ######################################
###################################################################################################
# The media block rides on the last turn, so its token footprint (16 frames
# x 72 = 1152 for the normalized clips) is fixed; only the text history can
# be trimmed when max_prompt_size shrinks.

# Should test below test cases after regular test for multimodal model.

def _load_model_with_max_prompt_size(client, max_prompt_size, model_name, model_type):
    """Reload the multimodal model with a specific max_prompt_size."""
    unload_model(client, model_name)
    response = client.post(
        "/v1/models",
        json=LlmConfig(
            name=model_name,
            type=model_type,
            max_prompt_size=max_prompt_size,
        ).model_dump(),
    )
    assert response.status_code in [status.HTTP_202_ACCEPTED, status.HTTP_201_CREATED]
    wait_model_load(client, model_name)


def test_max_prompt_size_default_trims_long_history(client, load_multimodal_model, slow_down_tests, model_name):
    """Default max_prompt_size (2047): a multi-message conversation whose
    prompt exceeds the budget is trimmed (oldest messages dropped) instead of
    rejected, and still answers about the media."""

    long_paragraph = (
        "This filler paragraph exists purely to push the conversation over the "
        "prompt budget so the history trimming path is exercised. "
    ) * 6
    messages = [
        {"role": "system", "content": "You are a helpful video analysis assistant."},
    ]
    for i in range(8):
        messages.append({"role": "user", "content": f"History message {i}: {long_paragraph}"})
        messages.append(
            {
                "role": "assistant",
                "content": f"Acknowledged history message {i}. Ready for the next one.",
            }
        )
    messages.append(
        {
            "role": "user",
            "content": [
                {"type": "video_url", "video_url": {"url": str(VIDEO_CAT_PATH)}},
                {"type": "text", "text": "describe the content of video"},
            ],
        }
    )

    response = client.post(
        "/v1/chat/completions/",
        json={"model": model_name, "messages": messages},
    )

    assert response.status_code == status.HTTP_200_OK
    assert response.json()["id"]
    content = response.json()["choices"][0]["message"]["content"]
    assert len(content) > 0
    print(f"Trimmed-history response: {content}")


def test_max_prompt_size_1000_media_alone_exceeds(client, check_assets, slow_down_tests, model_name, model_type):
    """max_prompt_size=1000: the video alone (16 frames = 1152 tokens) exceeds
    the budget before any text is considered - rejected by the media size
    check, since trimming text cannot help."""

    _load_model_with_max_prompt_size(client, 1000, model_name, model_type)

    response = client.post(
        "/v1/chat/completions/",
        json={
            "model": model_name,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "video_url", "video_url": {"url": str(VIDEO_CAT_PATH)}},
                        {"type": "text", "text": "describe the content of video"},
                    ],
                }
            ],
        },
    )

    assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY
    assert "Media input size" in response.json()["detail"]


def test_max_prompt_size_1300_text_overflows_after_media(client, check_assets, slow_down_tests, model_name, model_type):
    """max_prompt_size=1300: the video (1152 tokens) passes the media check,
    leaving a ~149-token text budget. A >200-token prompt exhausts the trim
    loop and is rejected with the exact token count."""
    _load_model_with_max_prompt_size(client, 1300, model_name, model_type)

    long_text = (
        "The warehouse safety inspection covered forklift operations, pallet stacking heights, "
        "emergency exit accessibility, fire extinguisher placement, loading dock procedures, "
        "worker protective equipment requirements, and incident reporting protocols. "
    ) * 4

    response = client.post(
        "/v1/chat/completions/",
        json={
            "model": model_name,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "video_url", "video_url": {"url": str(VIDEO_CAT_PATH)}},
                        {"type": "text", "text": long_text + " Describe the content of video."},
                    ],
                }
            ],
        },
    )

    assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY
    detail = response.json()["detail"]
    assert "exceeds max_prompt_size" in detail
    assert "trimming" in detail
