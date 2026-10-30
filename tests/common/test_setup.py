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

import os

from src.eiq_aaf_connector.models.models import (
    ChatMessage,
    Function,
    Tool,
)

TEST_CONFIG_FILE = "config/server_config.json"

TEST_MODEL_NAME = os.getenv("TEST_MODEL_NAME", "Qwen2.5-7B-Instruct")
TEST_QWEN_VL_VIDEO_MODEL_NAME = os.getenv("TEST_QWEN_VL_VIDEO_MODEL_NAME", "Qwen2.5-VL-3B-Video")
TEST_QWEN_VL_IMAGE_MODEL_NAME = os.getenv("TEST_QWEN_VL_IMAGE_MODEL_NAME", "Qwen2.5-VL-3B-Image")
TEST_QWEN_VL_MULTIMODAL_MODEL_NAME = os.getenv("TEST_QWEN_VL_MULTIMODAL_MODEL_NAME", "Qwen2.5-VL-7B-Instruct")
TEST_QWEN3_VL_MULTIMODAL_MODEL_NAME = os.getenv("TEST_QWEN3_VL_MULTIMODAL_MODEL_NAME", "Qwen3-VL-2B-Instruct")

TEST_TOOL_CALLING_MODES = ["non-native", "native"]
TEST_MODEL_TYPE = "text"

TEST_QWEN_VL_VIDEO_MODEL_TYPE = "qwen_vl_video"
QWEN_VL_VIDEO_SUPPORTS_VIDEO = True
QWEN_VL_VIDEO_SUPPORTS_IMAGE = False

TEST_QWEN_VL_IMAGE_MODEL_TYPE = "qwen_vl_image"
QWEN_VL_IMAGE_SUPPORTS_VIDEO = False
QWEN_VL_IMAGE_SUPPORTS_IMAGE = True

TEST_QWEN_VL_MULTIMODAL_MODEL_TYPE = "qwen_vl_multimodal"
QWEN_VL_MULTIMODAL_SUPPORTS_VIDEO = True
QWEN_VL_MULTIMODAL_SUPPORTS_IMAGE = True

TEST_QWEN3_VL_MULTIMODAL_MODEL_TYPE = "qwen3_vl_multimodal"
QWEN3_VL_MULTIMODAL_SUPPORTS_VIDEO = True
QWEN3_VL_MULTIMODAL_SUPPORTS_IMAGE = True

TEST_TOKENIZER_PATH = f"/usr/share/llm/{TEST_MODEL_NAME}"

TEST_MESSAGE = ChatMessage(role="user", content="Hello")

TEST_TOOL1 = Tool(
    function=Function(
        name="test_tool1",
        description="A test tool for unit testing",
        parameters={
            "type": "object",
            "properties": {"input": {"type": "string"}},
            "required": ["input"],
        },
    )
)

TEST_TOOL = Tool(
    function=Function(
        name="test_tool2",
        description="A different test tool for unit testing",
        parameters={
            "type": "object",
            "properties": {"input": {"type": "string"}},
            "required": ["input"],
        },
    )
)

TEST_TOOL_WEATHER = Tool(
    function=Function(
        name="get_weather",
        description="Get current weather information for a location",
        parameters={
            "type": "object",
            "properties": {"location": {"type": "string"}},
            "required": ["location"],
        },
    )
)

TEST_TOOL_TIME = Tool(
    function=Function(
        name="get_time",
        description="Get current time information for a city",
        parameters={
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    )
)


# Optional: Print configuration for debugging
def print_test_config():
    """Print current test configuration (useful for debugging in CI)"""
    print("Test Configuration:")
    print(f"  TEST_MODEL_NAME: {TEST_MODEL_NAME}")
    print(f"  TEST_QWEN_VL_VIDEO_MODEL_NAME: {TEST_QWEN_VL_VIDEO_MODEL_NAME}")
    print(f"  TEST_QWEN_VL_MULTIMODAL_MODEL_NAME: {TEST_QWEN_VL_MULTIMODAL_MODEL_NAME}")
    print(f"  TEST_QWEN3_VL_MULTIMODAL_MODEL_NAME: {TEST_QWEN3_VL_MULTIMODAL_MODEL_NAME}")
    print(f"  TEST_TOKENIZER_PATH: {TEST_TOKENIZER_PATH}")
