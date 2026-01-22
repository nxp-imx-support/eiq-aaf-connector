from src.eiq_aaf_connector.models.models import *

TEST_CONFIG_FILE        = "config/server_config.json"
TEST_MODEL_NAME         = "qwen2_5-7b"
TEST_TOOL_CALLING_MODES = ["non-native", "native"]
TEST_MODEL_TYPE         = "text"

# Test configuration for QwenVL models
TEST_QWEN_VL_MODEL_NAME = "qwen2_5-vl-3b"  # Update with your actual model name
TEST_QWEN_VL_MODEL_TYPE = "qwen_vl"
SUPPORTS_VIDEO = True
SUPPORTS_IMAGE = False

TEST_TOKENIZER_PATH = "/usr/share/llm/{}/tokenizer".format(TEST_MODEL_NAME)

TEST_MESSAGE = ChatMessage(
    role="user",
    content="Hello"
)

TEST_TOOL1 = Tool(function=Function(
    name="test_tool1",
    description="A test tool for unit testing",
    parameters={
        "type": "object",
        "properties": {
            "input": {"type": "string"}
        },
        "required": ["input"]
    }
))

TEST_TOOL = Tool(function=Function(
    name="test_tool2",
    description="A different test tool for unit testing",
    parameters={
        "type": "object",
        "properties": {
            "input": {"type": "string"}
        },
        "required": ["input"]
    }
))

TEST_TOOL_WEATHER = Tool(function=Function(
    name="get_weather",
    description="Get current weather information for a location",
    parameters={
        "type": "object",
        "properties": {
            "location": {"type": "string"}
        },
        "required": ["location"]
    }
))

TEST_TOOL_TIME = Tool(function=Function(
    name="get_time",
    description="Get current time information for a city",
    parameters={
        "type": "object",
        "properties": {
            "city": {"type": "string"}
        },
        "required": ["city"]
    }
))