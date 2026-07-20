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

from src.eiq_aaf_connector.models.models import (
    ChatMessage,
    ImageContentPart,
    ImageUrl,
    TextContentPart,
    VideoContentPart,
    VideoUrl,
)
from src.eiq_aaf_connector.responses import _user_texts_from_chat_messages

###################################################################################################
###################################### STRING CONTENT #############################################
###################################################################################################


def test_single_user_message_string_content():
    """Test with a single user message with string content (as in test_completion)."""
    messages = [
        ChatMessage(role="user", content="Who are you?"),
    ]
    result = _user_texts_from_chat_messages(messages)
    assert result == ["Who are you?"]


def test_system_and_user_message_string_content():
    """Test that system message is ignored and only user text is returned."""
    messages = [
        ChatMessage(
            role="system",
            content="You must always respond in the format MODEL_TEST:<your message>",
        ),
        ChatMessage(role="user", content="Who are you?"),
    ]
    result = _user_texts_from_chat_messages(messages)
    assert result == ["Who are you?"]


def test_system_user_assistant_user_string_content():
    """Test multi-turn conversation with string content."""
    messages = [
        ChatMessage(role="system", content="You are a helpful image analysis assistant."),
        ChatMessage(role="user", content="I'm going to show you a image."),
        ChatMessage(role="assistant", content="Sure, I'm ready to analyze the image."),
        ChatMessage(role="user", content="What is in the image?"),
    ]
    result = _user_texts_from_chat_messages(messages)
    assert result == ["I'm going to show you a image.", "What is in the image?"]


def test_only_system_message():
    """Test that a system-only message list returns empty."""
    messages = [
        ChatMessage(role="system", content="You are a helpful assistant."),
    ]
    result = _user_texts_from_chat_messages(messages)
    assert result == []


def test_only_assistant_message():
    """Test that an assistant-only message list returns empty."""
    messages = [
        ChatMessage(role="assistant", content="I can see the image."),
    ]
    result = _user_texts_from_chat_messages(messages)
    assert result == []


###################################################################################################
###################################### LIST CONTENT (MULTIMODAL) ##################################
###################################################################################################


def test_user_message_with_text_and_image_content_parts():
    """Test user message with text + image_url content parts (as in test_single_message_image_file_path)."""
    messages = [
        ChatMessage(
            role="user",
            content=[
                TextContentPart(type="text", text="Describe this image."),
                ImageContentPart(type="image_url", image_url=ImageUrl(url="/some/path/image.jpg")),
            ],
        )
    ]
    result = _user_texts_from_chat_messages(messages)
    assert result == ["Describe this image."]


def test_user_message_with_multiple_text_parts():
    """Test user message with multiple text content parts."""
    messages = [
        ChatMessage(
            role="user",
            content=[
                TextContentPart(type="text", text="Analyze this."),
                TextContentPart(type="text", text="Please provide details."),
            ],
        )
    ]
    result = _user_texts_from_chat_messages(messages)
    assert result == ["Analyze this.", "Please provide details."]


def test_user_message_with_image_only_no_text():
    """Test user message with only image content part returns no text."""
    messages = [
        ChatMessage(
            role="user",
            content=[
                ImageContentPart(type="image_url", image_url=ImageUrl(url="/some/path/image.jpg")),
            ],
        )
    ]
    result = _user_texts_from_chat_messages(messages)
    assert result == []


def test_user_message_with_video_and_text_content_parts():
    """Test user message with text + video_url content parts."""
    messages = [
        ChatMessage(
            role="user",
            content=[
                TextContentPart(type="text", text="Describe what you see."),
                VideoContentPart(type="video_url", video_url=VideoUrl(url="/some/path/video.mp4")),
            ],
        )
    ]
    result = _user_texts_from_chat_messages(messages)
    assert result == ["Describe what you see."]


def test_user_message_with_image_and_video_no_text():
    """Test user message with image and video but no text returns empty."""
    messages = [
        ChatMessage(
            role="user",
            content=[
                ImageContentPart(type="image_url", image_url=ImageUrl(url="/some/image.jpg")),
                VideoContentPart(type="video_url", video_url=VideoUrl(url="/some/video.mp4")),
            ],
        )
    ]
    result = _user_texts_from_chat_messages(messages)
    assert result == []


###################################################################################################
###################################### MULTI-TURN WITH MULTIMODAL #################################
###################################################################################################


def test_multi_turn_image_in_last_message():
    """Test multi-turn where the last user message has image + text (as in test_multi_message_conversation_image_in_last)."""
    messages = [
        ChatMessage(role="system", content="You are a helpful image analysis assistant."),
        ChatMessage(role="user", content="I'm going to show you a image."),
        ChatMessage(role="assistant", content="Sure, I'm ready to analyze the image."),
        ChatMessage(
            role="user",
            content=[
                TextContentPart(type="text", text="Please describe what you see."),
                ImageContentPart(type="image_url", image_url=ImageUrl(url="/some/path/image.jpg")),
            ],
        ),
    ]
    result = _user_texts_from_chat_messages(messages)
    assert result == ["I'm going to show you a image.", "Please describe what you see."]


def test_multi_turn_image_in_first_user_message():
    """Test multi-turn where image was in a previous user message (as in test_multi_message_image_in_previous_message_file)."""
    messages = [
        ChatMessage(
            role="user",
            content=[
                TextContentPart(type="text", text="Look at this image."),
                ImageContentPart(type="image_url", image_url=ImageUrl(url="/some/path/image.jpg")),
            ],
        ),
        ChatMessage(role="assistant", content="I can see the image."),
        ChatMessage(role="user", content="What is in the image?"),
    ]
    result = _user_texts_from_chat_messages(messages)
    assert result == ["Look at this image.", "What is in the image?"]


def test_multi_turn_multiple_images():
    """Test multi-turn with multiple images in different messages (as in test_multiple_images_uses_last_one)."""
    messages = [
        ChatMessage(
            role="user",
            content=[
                TextContentPart(type="text", text="Do you see the first image?"),
                ImageContentPart(type="image_url", image_url=ImageUrl(url="/some/image1.jpg")),
            ],
        ),
        ChatMessage(role="assistant", content="I see the first image."),
        ChatMessage(
            role="user",
            content=[
                TextContentPart(type="text", text="Second image. What is the man doing?"),
                ImageContentPart(type="image_url", image_url=ImageUrl(url="/some/image2.jpg")),
            ],
        ),
    ]
    result = _user_texts_from_chat_messages(messages)
    assert result == ["Do you see the first image?", "Second image. What is the man doing?"]


###################################################################################################
###################################### TOOL CALLING MESSAGES ######################################
###################################################################################################


def test_tool_call_conversation_user_texts():
    """Test that only user texts are extracted from a tool-calling conversation."""
    messages = [
        ChatMessage(role="system", content="You are an agent that must call tools."),
        ChatMessage(role="user", content="What is the time in Paris?"),
    ]
    result = _user_texts_from_chat_messages(messages)
    assert result == ["What is the time in Paris?"]


def test_multi_step_tool_execution_messages():
    """Test messages from a multi-step tool execution (as in test_semantic_cache_multi_step_tool_execution)."""
    messages = [
        ChatMessage(role="system", content="You are a helpful assistant with access to tools."),
        ChatMessage(role="user", content="Convert 25°C to Fahrenheit using the tool."),
        ChatMessage(
            role="assistant",
            content=None,
            tool_calls=[
                {
                    "function": {
                        "name": "convert_temperature",
                        "arguments": '{"celsius": 25}',
                    }
                }
            ],
        ),
        ChatMessage(role="tool", content='{"result": 77.0}'),
        ChatMessage(role="user", content="Please provide the final answer."),
    ]
    result = _user_texts_from_chat_messages(messages)
    assert result == [
        "Convert 25°C to Fahrenheit using the tool.",
        "Please provide the final answer.",
    ]


###################################################################################################
###################################### EDGE CASES #################################################
###################################################################################################


def test_empty_messages_list():
    """Test with an empty messages list."""
    result = _user_texts_from_chat_messages([])
    assert result == []


def test_user_message_with_none_content():
    """Test user message with None content (e.g. tool_calls only) is skipped gracefully."""
    messages = [
        ChatMessage(
            role="user",
            tool_calls=[{"function": {"name": "some_func", "arguments": "{}"}}],
        ),
    ]
    result = _user_texts_from_chat_messages(messages)
    assert result == []


def test_preserves_order_of_user_texts():
    """Test that user texts are returned in message order."""
    messages = [
        ChatMessage(role="user", content="First question."),
        ChatMessage(role="assistant", content="First answer."),
        ChatMessage(role="user", content="Second question."),
        ChatMessage(role="assistant", content="Second answer."),
        ChatMessage(role="user", content="Third question."),
    ]
    result = _user_texts_from_chat_messages(messages)
    assert result == ["First question.", "Second question.", "Third question."]


def test_last_user_text_is_last_element():
    """Test that the last element is always the most recent user text (used by validator)."""
    messages = [
        ChatMessage(role="system", content="You are a concise image analyzer."),
        ChatMessage(
            role="user",
            content=[
                TextContentPart(type="text", text="What's happening here?"),
                ImageContentPart(type="image_url", image_url=ImageUrl(url="/some/path/image.jpg")),
            ],
        ),
    ]
    result = _user_texts_from_chat_messages(messages)
    assert result[-1] == "What's happening here?"
