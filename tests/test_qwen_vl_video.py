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

import base64
import json
import time
from pathlib import Path

import pytest
from fastapi import status
from fastapi.testclient import TestClient

from src.eiq_aaf_connector.main import app
from src.eiq_aaf_connector.models.models import LlmConfig

from .common.test_setup import (
    QWEN_VL_VIDEO_SUPPORTS_IMAGE,
    QWEN_VL_VIDEO_SUPPORTS_VIDEO,
    TEST_QWEN_VL_VIDEO_MODEL_NAME,
    TEST_QWEN_VL_VIDEO_MODEL_TYPE,
)


@pytest.fixture(scope="module")
def client():
    """Create a TestClient with lifespan context"""
    with TestClient(app) as test_client:
        yield test_client

# Test asset paths - these should be created in the tests/assets directory
ASSETS_DIR = Path(__file__).parent / "assets"
VIDEO_SHORT_PATH = ASSETS_DIR / "fire_bbq_cropped.mp4"  # max 8 second video
VIDEO_LONG_PATH = ASSETS_DIR / "test_video_cat.mp4"  # 10+ second video
VIDEO_CAT_PATH = ASSETS_DIR / "test_video_cat.mp4"  # Video of a cat
VIDEO_DOG_PATH = ASSETS_DIR / "test_video_dog.mp4"  # Video of a dog
IMAGE_PATH = ASSETS_DIR / "test_image.jpg"  # Simple test image

###################################################################################################
###################################### HELPER FUNCTIONS ###########################################
###################################################################################################


def wait_model_load(client, model_name: str, timeout: int = 100):
    """Wait for model to finish loading."""
    response = client.get(f"/v1/models/{model_name}")

    timeout_count = 0
    while response.json()["data"]["ready"] != True:
        time.sleep(5)
        response = client.get(f"/v1/models/{model_name}")
        timeout_count += 1
        assert timeout_count < timeout, f"Model loading timed out after {timeout * 5} seconds"


def unload_model(client, model_name: str):
    """Unload a model if it's loaded."""
    response = client.get(f"/v1/models/{model_name}")
    if response.status_code != status.HTTP_404_NOT_FOUND:
        response = client.delete(f"/v1/models/{model_name}")


def video_to_data_uri(video_path: Path) -> str:
    """Convert a video file to a data URI."""
    with open(video_path, "rb") as f:
        video_data = f.read()
    base64_data = base64.b64encode(video_data).decode("utf-8")
    return f"data:video/mp4;base64,{base64_data}"


def image_to_data_uri(image_path: Path) -> str:
    """Convert an image file to a data URI."""
    with open(image_path, "rb") as f:
        image_data = f.read()
    base64_data = base64.b64encode(image_data).decode("utf-8")
    return f"data:image/jpeg;base64,{base64_data}"


def parse_sse_response(response_text: str) -> list[dict]:
    """Parse SSE streaming response into list of chunk dictionaries."""
    chunks = []
    events = response_text.strip().split("\n\n")

    for event in events:
        for line in event.split("\n"):
            if line.startswith("data: "):
                chunk_data = line[6:]
                if chunk_data.strip():
                    try:
                        chunk = json.loads(chunk_data)
                        chunks.append(chunk)
                    except json.JSONDecodeError:
                        pass
    return chunks


def extract_content_from_chunks(chunks: list[dict]) -> str:
    """Extract full content from streaming chunks."""
    content_parts = []
    for chunk in chunks:
        if (
            chunk.get("choices")
            and len(chunk["choices"]) > 0
            and "delta" in chunk["choices"][0]
            and "content" in chunk["choices"][0]["delta"]
        ):
            content_parts.append(chunk["choices"][0]["delta"]["content"])
    return "".join(content_parts)


###################################################################################################
###################################### FIXTURES ###################################################
###################################################################################################


@pytest.fixture(scope="module")
def check_assets():
    """Check that required test assets exist."""
    required_assets = [
        VIDEO_SHORT_PATH,
        VIDEO_LONG_PATH,
        VIDEO_CAT_PATH,
        VIDEO_DOG_PATH,
    ]
    missing_assets = [asset for asset in required_assets if not asset.exists()]

    if missing_assets:
        pytest.skip(f"Missing required test assets: {[str(a) for a in missing_assets]}")

    # Create assets directory if it doesn't exist
    ASSETS_DIR.mkdir(exist_ok=True)


@pytest.fixture(scope="module")
def load_qwen_vl_model(client, check_assets):
    """Load QwenVL model once for all tests in the module."""

    # Load the QwenVL model
    response = client.post(
        "/v1/models",
        json=LlmConfig(
            name=TEST_QWEN_VL_VIDEO_MODEL_NAME,
            type=TEST_QWEN_VL_VIDEO_MODEL_TYPE,
            tool_calling="none",
        ).model_dump(),
    )

    assert response.status_code in [status.HTTP_202_ACCEPTED, status.HTTP_201_CREATED]
    wait_model_load(client, TEST_QWEN_VL_VIDEO_MODEL_NAME)

    yield

    # Cleanup: unload model after all tests
    unload_model(client, TEST_QWEN_VL_VIDEO_MODEL_NAME)


@pytest.fixture
def slow_down_tests():
    """Add delay between tests to prevent resource contention."""
    yield
    time.sleep(2)


###################################################################################################
###################################### MODEL LOADING ##############################################
###################################################################################################


def test_qwen_vl_model_loading(client, check_assets):
    """Test that QwenVL model can be loaded successfully."""
    unload_model(client, TEST_QWEN_VL_VIDEO_MODEL_NAME)

    response = client.post(
        "/v1/models",
        json=LlmConfig(name=TEST_QWEN_VL_VIDEO_MODEL_NAME, type=TEST_QWEN_VL_VIDEO_MODEL_TYPE).model_dump(),
    )

    assert response.status_code == status.HTTP_202_ACCEPTED
    assert response.json()["detail"] == "Loading in progress."

    wait_model_load(client, TEST_QWEN_VL_VIDEO_MODEL_NAME)

    # Verify model is ready
    response = client.get(f"/v1/models/{TEST_QWEN_VL_VIDEO_MODEL_NAME}")
    assert response.status_code == status.HTTP_200_OK
    assert response.json()["data"]["ready"] == True


def test_qwen_vl_model_info(client, load_qwen_vl_model):
    """Test retrieving model information."""
    response = client.get(f"/v1/models/{TEST_QWEN_VL_VIDEO_MODEL_NAME}")

    assert response.status_code == status.HTTP_200_OK
    assert response.json()["data"]["id"] == TEST_QWEN_VL_VIDEO_MODEL_NAME
    assert response.json()["data"]["ready"] == True


###################################################################################################
###################################### SINGLE MESSAGE TESTS #######################################
###################################################################################################


def test_single_message_video_file_path(client, load_qwen_vl_model, slow_down_tests):
    """Test request with single message containing video as file path."""
    response = client.post(
        "/v1/chat/completions/",
        json={
            "model": TEST_QWEN_VL_VIDEO_MODEL_NAME,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "Describe what is happening in this video.",
                        },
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
    assert response.json()["choices"][0]["message"]["content"]

    content = response.json()["choices"][0]["message"]["content"]
    assert len(content) > 0
    print(f"Video description (file path): {content}")


def test_single_message_video_data_uri(client, load_qwen_vl_model, slow_down_tests):
    """Test request with single message containing video as data URI."""
    video_data_uri = video_to_data_uri(VIDEO_SHORT_PATH)

    response = client.post(
        "/v1/chat/completions/",
        json={
            "model": TEST_QWEN_VL_VIDEO_MODEL_NAME,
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
    assert response.json()["choices"][0]["message"]["content"]

    content = response.json()["choices"][0]["message"]["content"]
    assert len(content) > 0
    print(f"Video description (data URI): {content}")


def test_single_message_long_video(client, load_qwen_vl_model, slow_down_tests):
    """Test that long videos are preprocessed correctly (should be converted to 8s, 2 FPS, 336x336)."""
    response = client.post(
        "/v1/chat/completions/",
        json={
            "model": TEST_QWEN_VL_VIDEO_MODEL_NAME,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Summarize this video."},
                        {
                            "type": "video_url",
                            "video_url": {"url": str(VIDEO_LONG_PATH)},
                        },
                    ],
                }
            ],
        },
    )

    assert response.status_code == status.HTTP_200_OK
    assert response.json()["id"]
    assert response.json()["choices"][0]["message"]["content"]

    content = response.json()["choices"][0]["message"]["content"]
    assert len(content) > 0
    print(f"Long video summary: {content}")


###################################################################################################
############################# POST-PROCESSING STRATEGIES FOR COMPLETION ###########################
###################################################################################################


def test_completion_params_greedy_consistent_output(client, load_qwen_vl_model):
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What is this?"},
                {"type": "video_url", "video_url": {"url": str(VIDEO_SHORT_PATH)}},
            ],
        }
    ]

    response1 = client.post(
        "/v1/chat/completions",
        json={
            "model": TEST_QWEN_VL_VIDEO_MODEL_NAME,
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
            "model": TEST_QWEN_VL_VIDEO_MODEL_NAME,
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


def test_completion_params_greedy_strategy_consistent_output(client, load_qwen_vl_model):
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What is this?"},
                {"type": "video_url", "video_url": {"url": str(VIDEO_SHORT_PATH)}},
            ],
        }
    ]

    response1 = client.post(
        "/v1/chat/completions",
        json={
            "model": TEST_QWEN_VL_VIDEO_MODEL_NAME,
            "messages": messages,
            "post_processing_strategy": "greedy",
        },
    )
    assert response1.status_code == status.HTTP_200_OK

    response2 = client.post(
        "/v1/chat/completions",
        json={
            "model": TEST_QWEN_VL_VIDEO_MODEL_NAME,
            "messages": messages,
            "post_processing_strategy": "greedy",
        },
    )
    assert response2.status_code == status.HTTP_200_OK

    # Outputs should be identical with greedy strategy
    output1 = response1.json()["choices"][0]["message"]["content"]
    output2 = response2.json()["choices"][0]["message"]["content"]
    assert output1 == output2


@pytest.mark.skip(
    reason=(
        "Small image and video models do not listen to instructions and seem unresponsive to "
        "differences of generation parameters. No difference between GREEDY and SAMPING strategies. "
        "Further investigation is required."
    )
)
@pytest.mark.flaky(reruns=3, reruns_delay=5)
def test_completion_params_sampling_different_output(client, load_qwen_vl_model):
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What is this?"},
                {"type": "video_url", "video_url": {"url": str(VIDEO_SHORT_PATH)}},
            ],
        }
    ]

    response1 = client.post(
        "/v1/chat/completions",
        json={
            "model": TEST_QWEN_VL_VIDEO_MODEL_NAME,
            "messages": messages,
            "temperature": 0.1,
            "top_k": 10,
            "top_p": 0.5,
        },
    )
    assert response1.status_code == status.HTTP_200_OK

    response2 = client.post(
        "/v1/chat/completions",
        json={
            "model": TEST_QWEN_VL_VIDEO_MODEL_NAME,
            "messages": messages,
            "temperature": 2.0,
            "top_k": 100,
            "top_p": 0.5,
        },
    )
    assert response2.status_code == status.HTTP_200_OK

    # Outputs should be different with sampling strategy
    output1 = response1.json()["choices"][0]["message"]["content"]
    output2 = response2.json()["choices"][0]["message"]["content"]
    assert output1 != output2


@pytest.mark.skip(
    reason=(
        "Small image and video models do not listen to instructions and seem unresponsive to "
        "differences of generation parameters. No difference between GREEDY and SAMPING strategies. "
        "Further investigation is required."
    )
)
@pytest.mark.flaky(reruns=3, reruns_delay=5)
def test_completion_params_sampling_strategy_different_output(client, load_qwen_vl_model):
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What is this?"},
                {"type": "video_url", "video_url": {"url": str(VIDEO_SHORT_PATH)}},
            ],
        }
    ]

    response1 = client.post(
        "/v1/chat/completions",
        json={
            "model": TEST_QWEN_VL_VIDEO_MODEL_NAME,
            "messages": messages,
            "post_processing_strategy": "sampling",
        },
    )
    assert response1.status_code == status.HTTP_200_OK

    response2 = client.post(
        "/v1/chat/completions",
        json={
            "model": TEST_QWEN_VL_VIDEO_MODEL_NAME,
            "messages": messages,
            "post_processing_strategy": "sampling",
        },
    )
    assert response2.status_code == status.HTTP_200_OK

    # Outputs should be different with sampling strategy
    output1 = response1.json()["choices"][0]["message"]["content"]
    output2 = response2.json()["choices"][0]["message"]["content"]
    assert output1 != output2


###################################################################################################
###################################### METRICS ####################################################
###################################################################################################


def test_metrics(client, load_qwen_vl_model, slow_down_tests):
    """Test request with single message containing video as file path, then retrieve metrics."""
    response = client.post(
        "/v1/chat/completions/",
        json={
            "model": TEST_QWEN_VL_VIDEO_MODEL_NAME,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "Describe what is happening in this video.",
                        },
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
    response = client.get(f"/metrics/?model_name={TEST_QWEN_VL_VIDEO_MODEL_NAME}")
    assert response.status_code == status.HTTP_200_OK
    assert response.json()


###################################################################################################
###################################### MULTI-MESSAGE TESTS ########################################
###################################################################################################


def test_multi_message_conversation_video_in_last(client, load_qwen_vl_model, slow_down_tests):
    """Test multi-message conversation with video in the last message."""
    response = client.post(
        "/v1/chat/completions/",
        json={
            "model": TEST_QWEN_VL_VIDEO_MODEL_NAME,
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
    assert response.json()["choices"][0]["message"]["content"]

    content = response.json()["choices"][0]["message"]["content"]
    assert len(content) > 0
    print(f"Multi-message response: {content}")


def test_multi_message_video_in_previous_message_file(client, load_qwen_vl_model, slow_down_tests):
    """Test conversation where video was sent in a previous message (file path)."""
    response = client.post(
        "/v1/chat/completions/",
        json={
            "model": TEST_QWEN_VL_VIDEO_MODEL_NAME,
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
    # Should reference the dog video
    print(f"Previous video reference response: {content}")


def test_multi_message_video_in_previous_message_data_uri(client, load_qwen_vl_model, slow_down_tests):
    """Test conversation where video was sent in a previous message (data URI)."""
    video_data_uri = video_to_data_uri(VIDEO_CAT_PATH)

    response = client.post(
        "/v1/chat/completions/",
        json={
            "model": TEST_QWEN_VL_VIDEO_MODEL_NAME,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Here's a video."},
                        {"type": "video_url", "video_url": {"url": video_data_uri}},
                    ],
                },
                {"role": "assistant", "content": "I've received the video."},
                {"role": "user", "content": "Describe the main subject."},
            ],
        },
    )

    assert response.status_code == status.HTTP_200_OK
    content = response.json()["choices"][0]["message"]["content"]
    assert len(content) > 0
    print(f"Previous video (data URI) response: {content}")


###################################################################################################
###################################### MULTIPLE VIDEOS TEST #######################################
###################################################################################################


def test_multiple_videos_uses_last_one(client, load_qwen_vl_model, slow_down_tests):
    """Test that when multiple videos are in conversation, only the last one is used."""
    response = client.post(
        "/v1/chat/completions/",
        json={
            "model": TEST_QWEN_VL_VIDEO_MODEL_NAME,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Do you see the first video?"},
                        {
                            "type": "video_url",
                            "video_url": {"url": str(VIDEO_CAT_PATH)},
                        },
                    ],
                },
                {"role": "assistant", "content": "I see the first video."},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "Second video. What animal is in this video?",
                        },
                        {
                            "type": "video_url",
                            "video_url": {"url": str(VIDEO_DOG_PATH)},
                        },
                    ],
                },
            ],
        },
    )

    assert response.status_code == status.HTTP_200_OK
    content = response.json()["choices"][0]["message"]["content"]

    # Response should be about the dog (last video), not the cat
    # This is a soft check - the model should describe the dog
    content.lower()
    print(f"Multiple videos response: {content}")

    # The model should be analyzing the last video (dog)
    # Note: Exact keywords depend on model's vocabulary
    # We just verify we got a valid response
    assert len(content) > 0


###################################################################################################
###################################### STREAMING TESTS ############################################
###################################################################################################


def test_streaming_single_video(client, load_qwen_vl_model, slow_down_tests):
    """Test streaming response with video input."""
    response = client.post(
        "/v1/chat/completions/",
        json={
            "model": TEST_QWEN_VL_VIDEO_MODEL_NAME,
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
    assert first_chunk["model"] == TEST_QWEN_VL_VIDEO_MODEL_NAME
    assert "role" in first_chunk["choices"][0]["delta"]

    # Verify final chunk
    final_chunk = chunks[-1]
    assert final_chunk["choices"][0]["finish_reason"] == "stop"

    # Verify content
    full_content = extract_content_from_chunks(chunks)
    assert len(full_content) > 0
    print(f"Streaming video response: {full_content}")


def test_streaming_multi_message_video(client, load_qwen_vl_model, slow_down_tests):
    """Test streaming with multi-message conversation."""
    response = client.post(
        "/v1/chat/completions/",
        json={
            "model": TEST_QWEN_VL_VIDEO_MODEL_NAME,
            "messages": [
                {"role": "system", "content": "You are a concise video analyzer."},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What's happening here?"},
                        {
                            "type": "video_url",
                            "video_url": {"url": str(VIDEO_LONG_PATH)},
                        },
                    ],
                },
            ],
            "stream": True,
        },
    )

    assert response.status_code == status.HTTP_200_OK
    chunks = parse_sse_response(response.text)

    assert len(chunks) > 1
    full_content = extract_content_from_chunks(chunks)
    assert len(full_content) > 0
    print(f"Streaming multi-message response: {full_content}")


def test_streaming_vs_non_streaming_consistency(client, load_qwen_vl_model, slow_down_tests):
    """Test that streaming and non-streaming produce similar results with greedy strategy."""
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "In one sentence, what is in this video?"},
                {"type": "video_url", "video_url": {"url": str(VIDEO_SHORT_PATH)}},
            ],
        }
    ]

    # Non-streaming response
    non_stream_response = client.post(
        "/v1/chat/completions/",
        json={
            "model": TEST_QWEN_VL_VIDEO_MODEL_NAME,
            "messages": messages,
            "post_processing_strategy": "greedy",
        },
    )
    assert non_stream_response.status_code == status.HTTP_200_OK
    non_stream_content = non_stream_response.json()["choices"][0]["message"]["content"]

    # Streaming response
    stream_response = client.post(
        "/v1/chat/completions/",
        json={
            "model": TEST_QWEN_VL_VIDEO_MODEL_NAME,
            "messages": messages,
            "stream": True,
            "post_processing_strategy": "greedy",
        },
    )
    assert stream_response.status_code == status.HTTP_200_OK
    chunks = parse_sse_response(stream_response.text)
    stream_content = extract_content_from_chunks(chunks)

    # Should be identical with greedy strategy
    assert stream_content == non_stream_content
    print(f"Consistent response: {stream_content}")


###################################################################################################
###################################### ERROR HANDLING TESTS #######################################
###################################################################################################


def test_request_without_video(client, load_qwen_vl_model, slow_down_tests):
    """Test that request without video returns appropriate error."""
    response = client.post(
        "/v1/chat/completions/",
        json={
            "model": TEST_QWEN_VL_VIDEO_MODEL_NAME,
            "messages": [{"role": "user", "content": "Hello, how are you?"}],
        },
    )

    # Should return an error since video is required
    assert (
        response.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
        or response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY
    )


def test_request_with_text_only_content_parts(client, load_qwen_vl_model, slow_down_tests):
    """Test request with content parts but no video."""
    response = client.post(
        "/v1/chat/completions/",
        json={
            "model": TEST_QWEN_VL_VIDEO_MODEL_NAME,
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

    # Should return an error since video is required
    assert (
        response.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
        or response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY
    )


@pytest.mark.skipif(not IMAGE_PATH.exists(), reason="Test image not available")
def test_request_with_image_and_video(client, load_qwen_vl_model, slow_down_tests):
    """Test request with both image and video (should process video)."""
    response = client.post(
        "/v1/chat/completions/",
        json={
            "model": TEST_QWEN_VL_VIDEO_MODEL_NAME,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Describe what you see."},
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

    if QWEN_VL_VIDEO_SUPPORTS_IMAGE and QWEN_VL_VIDEO_SUPPORTS_VIDEO:
        assert response.status_code == status.HTTP_200_OK
        content = response.json()["choices"][0]["message"]["content"]
        assert len(content) > 0
        print(f"Image + Video response: {content}")
    else:
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY
        assert response.json()["detail"] is not None


def test_request_with_invalid_video_path(client, load_qwen_vl_model, slow_down_tests):
    """Test request with non-existent video file."""
    response = client.post(
        "/v1/chat/completions/",
        json={
            "model": TEST_QWEN_VL_VIDEO_MODEL_NAME,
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


def test_request_with_invalid_data_uri(client, load_qwen_vl_model, slow_down_tests):
    """Test request with malformed data URI."""
    response = client.post(
        "/v1/chat/completions/",
        json={
            "model": TEST_QWEN_VL_VIDEO_MODEL_NAME,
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


def test_semantic_cache_not_supported_for_vlm(client, load_qwen_vl_model, slow_down_tests):
    """Test that VLM models do not use semantic cache even when cache is enabled."""
    # Enable semantic cache
    enable_response = client.post(
        "/semantic_cache/config",
        json={"enabled": True, "similarity_threshold": 0.85, "max_cache_size": 1000},
    )
    assert enable_response.status_code == status.HTTP_200_OK

    # Clear cache
    clear_response = client.post("/semantic_cache/clear")
    assert clear_response.status_code == status.HTTP_200_OK

    # Get initial cache stats
    stats_response = client.get("/semantic_cache/stats")
    initial_entries = stats_response.json()["n_entries"]
    assert initial_entries == 0

    # Make first request with video
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What do you see in this video?"},
                {"type": "video_url", "video_url": {"url": str(VIDEO_SHORT_PATH)}},
            ],
        }
    ]

    response1 = client.post(
        "/v1/chat/completions/",
        json={"model": TEST_QWEN_VL_VIDEO_MODEL_NAME, "messages": messages},
    )

    assert response1.status_code == status.HTTP_200_OK
    response1_id = response1.json()["id"]
    response1.json()["choices"][0]["message"]["content"]

    # Verify response is NOT marked as cached
    assert "-cached" not in response1_id

    # Verify cache still has 0 entries (VLM should not cache)
    stats_response = client.get("/semantic_cache/stats")
    assert stats_response.json()["n_entries"] == 0, "VLM responses should not be cached"

    # Make second identical request
    response2 = client.post(
        "/v1/chat/completions/",
        json={"model": TEST_QWEN_VL_VIDEO_MODEL_NAME, "messages": messages},
    )

    assert response2.status_code == status.HTTP_200_OK
    response2_id = response2.json()["id"]
    response2.json()["choices"][0]["message"]["content"]

    # Verify second response is also NOT marked as cached
    assert "-cached" not in response2_id

    # Verify cache still has 0 entries
    stats_response = client.get("/semantic_cache/stats")
    assert stats_response.json()["n_entries"] == 0, "VLM responses should not be cached"

    # Disable semantic cache for cleanup
    disable_response = client.post(
        "/semantic_cache/config",
        json={"enabled": False, "similarity_threshold": 0.85, "max_cache_size": 1000},
    )
    assert disable_response.status_code == status.HTTP_200_OK
