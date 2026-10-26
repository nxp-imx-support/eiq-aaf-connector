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

"""Shared helpers for the QwenVL test suites (video / image / multimodal)."""

import base64
import json
import time
from pathlib import Path

from fastapi import status


def wait_model_load(client, model_name: str, timeout: int = 180):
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
