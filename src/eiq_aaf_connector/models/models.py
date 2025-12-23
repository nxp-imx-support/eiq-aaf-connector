# Copyright 2025 NXP
#
# NXP Confidential and Proprietary. This software is owned or controlled by NXP
# and may only be used strictly in accordance with the applicable license terms.
# By expressly accepting such terms or by downloading, installing, activating
# and/or otherwise using the software, you are agreeing that you have read, and
# that you agree to comply with and are bound by, such license terms.
# If you do not agree to be bound by the applicable license terms, then you may
# not retain, install, activate or otherwise use the software.
#

from pydantic import BaseModel, ConfigDict, model_validator, Field, field_validator, ValidationInfo
from typing import Optional, Any, Union, Literal
from abc import ABC

class ModelInfo(BaseModel):
    id: str
    description: str
    ready: bool

# Content part models for multimodal support
class ContentPart(BaseModel, ABC):
    type: str

class TextContentPart(ContentPart):
    type: Literal["text"] = "text" # type: ignore
    text: str

class ImageUrl(BaseModel):
    url: str
    detail: Literal["low", "high", "auto"] = "auto"

class ImageContentPart(ContentPart):
    type: Literal["image_url"] = "image_url" # type: ignore
    image_url: ImageUrl

class VideoUrl(BaseModel):
    url: str

class VideoContentPart(ContentPart):
    type: Literal["video_url"] = "video_url" # type: ignore
    video_url: VideoUrl

# Union type for all content parts
ContentPartType = Union[TextContentPart, ImageContentPart, VideoContentPart]

class ChatMessage(BaseModel):
    role: str
    content: Optional[Union[str, list[ContentPartType]]] = None
    tool_calls: Optional[list[dict]] = None
    
    @model_validator(mode='after')
    def validate_content_exists(self):
        """Ensure at least one of content or tool_calls is provided"""
        if self.content is None and self.tool_calls is None:
            raise ValueError("Message must contain at least one of 'content' or 'tool_calls'")
        return self

class Function(BaseModel):
    name: str
    description: Optional[str] = None
    parameters: Optional[dict[str, Any]] = None

class Tool(BaseModel):
    type: str = "function"
    function: Function

class ChatRequest(BaseModel):
    model: str
    messages: list[ChatMessage]
    tools: Optional[list[Tool]] = None
    stream: Optional[bool] = False

    @field_validator('messages', mode='after')
    @classmethod
    def validate_messages(cls, messages: list[ChatMessage]) -> list[ChatMessage]:
        """
        Validate that at least one message exists
        """
        if len(messages) == 0:
            raise ValueError("At least one message is required in the chat request")
        return messages

    def set_model_context(self, model_info: ModelInfo):
        """Set the model context for validation"""
        self._model_info = model_info
        return self
    
    @model_validator(mode='after')
    def validate_content_modality(self, info: ValidationInfo):
        """Validate content format based on model modality"""
        if isinstance(info.context, dict):

            is_multimodal = info.context.get('modality', "") != "text"

            for message in self.messages:
                if message.content is None:
                    continue
                    
                # For unimodal models, content must be a string
                if not is_multimodal:
                    if not isinstance(message.content, str):
                        raise ValueError(
                            f"Unimodal model '{self.model}' requires message content to be a string, "
                            f"got {type(message.content).__name__}"
                        )
        
        return self

class ChunkDelta(BaseModel):
    role: Optional[str] = None
    content: Optional[str] = None
    tool_calls: Optional[list[dict]] = None

class ChunkChoice(BaseModel):
    index: int
    delta: Optional[ChunkDelta] = None
    finish_reason: Optional[str] = None

class CompletionsChunk(BaseModel):
    id: str
    object: str
    created: float
    model: str
    choices: list[ChunkChoice]

class Choice(BaseModel):
    message: ChatMessage

class ChatResponse(BaseModel):
    id: str
    choices: list[Choice]

class LlmConfig(BaseModel):
    model_config = ConfigDict(strict=True)

    name: str
    description: str = ""
    type: str = "text"
    tool_calling: str = "none"
    enabled: bool = False

    llm_path: str = ""
    tokenizer_path: str = ""

    # Currently can't obtain this from kinara-llm. Default value is the one for the Qwen2.5 model.
    max_prompt_size: int = 2047

class ServerConfig(BaseModel):
    model_config_path: str
    model_tokenizer_path: str
    log_level: str
    use_tool_guided_generation: bool = False
    available_models: list[LlmConfig]
    
class LLMParams(BaseModel):
    model_config = ConfigDict(validate_assignment=True)

    generate_max_tokens: int = 512
    n_ctx: int = 2048
    seed: int = 42
    temperature: float = Field(ge=0.0, le=2.0)
    top_k: int = Field(ge=0)
    top_p: float = Field(ge=0.0, le=1.0)
    repeat_penalty: float = 1.12
    repeat_last_n: int = 32
    n_vocab: int = 152064
    ngram_penalty: int = 10
    target_token_post_mcp: int = Field(default=1, ge=0, le=1)
    target_token_pre_mcp: int = Field(default=1, ge=0, le=1)
    target_prompt_post_mcp: int = Field(default=1, ge=0, le=1)
    target_prompt_pre_mcp: int = Field(default=1, ge=0, le=1)
    is_model_specd: int = 0
    frequency_penalty: float = 1.12
    suppress_penalty: float = 100.0

    def update(self, **new_data):
        for key, value in new_data.items():
            setattr(self, key, value)
    
    @model_validator(mode='after')
    def validate_model(self):
        if self.top_k is not None and self.top_k > self.n_vocab:
            raise ValueError("Top_k must be smaller than vocab_size")
        return self

class LLMParamsRequest(BaseModel):
    """
    Represents a request for LLM parameters modification.
    """
    model_name: str
    post_processing_strategy: Optional[str] = None
    params: Optional[dict[str, int | float | str]] = None

    @model_validator(mode='after')
    def validate_model(self):
        if self.post_processing_strategy is not None and self.params is not None:
            raise ValueError("Only one of 'post_processing_strategy' or 'params' can be provided, not both")
        if self.post_processing_strategy is None and self.params is None:
            raise ValueError("Either 'post_processing_strategy' or 'params' must be provided")
        return self
    
