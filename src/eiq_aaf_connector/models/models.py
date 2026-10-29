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

from abc import ABC
from pathlib import Path
from typing import Any, Literal, Self, Union

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from ..config.LoggerConfig import get_logger
from ..models.llm_params import LLMParams, PostprocessingMode

logger = get_logger(__name__)


class ModelInfo(BaseModel):
    id: str
    description: str
    ready: bool


# Content part models for multimodal support
class ContentPart(BaseModel, ABC):
    type: str


class TextContentPart(ContentPart):
    type: Literal["text"] = "text"
    text: str


class ImageUrl(BaseModel):
    url: str
    detail: Literal["low", "high", "auto"] = "auto"


class ImageContentPart(ContentPart):
    type: Literal["image_url"] = "image_url"
    image_url: ImageUrl


class VideoUrl(BaseModel):
    url: str


class VideoContentPart(ContentPart):
    type: Literal["video_url"] = "video_url"
    video_url: VideoUrl


# Union type for all content parts
ContentPartType = Union[TextContentPart, ImageContentPart, VideoContentPart]


class ChatMessageFunction(BaseModel):
    name: str
    arguments: str


class ChatMessageToolCall(BaseModel):
    # OpenAI-compatible tool call. `id` and `index` are populated when streaming
    # so that clients can reassemble multiple tool calls emitted in one message.
    id: str | None = None
    type: Literal["function"] = "function"
    index: int | None = None
    function: ChatMessageFunction


class ChatMessage(BaseModel):
    role: str
    content: str | list[ContentPartType] | None = None
    tool_calls: list[ChatMessageToolCall] | None = None

    @model_validator(mode="after")
    def validate_content_exists(self):
        """Ensure at least one of content or tool_calls is provided"""
        if self.content is None and self.tool_calls is None:
            raise ValueError("Message must contain at least one of 'content' or 'tool_calls'")
        return self


class Function(BaseModel):
    name: str
    description: str | None = None
    parameters: dict[str, Any] | None = None


class Tool(BaseModel):
    type: str = "function"
    function: Function


class ChatRequest(BaseModel):
    model: str
    messages: list[ChatMessage]
    tools: list[Tool] | None = None
    stream: bool | None = False

    llm_params: dict[str, Any] | None = None
    # llm_params: LLMParams | None = None

    post_processing_strategy: PostprocessingMode | None = Field(
        default=None,
        description="Preset for temperature, top_k and top_p"
    )

    @model_validator(mode="before")
    @classmethod
    def nest_flat_llm_params_into_model(cls, data: Any) -> dict:
        """Extract LLMParams fields from flat dict and nests them under 'llm_params' key.

        This allows receiving the LLM parameters via an OpenAI-API-compliant (i.e. flat) interface
        and then neatly encapsulate them inside LLMParams to satisfy application logic requirements.
        """
        if isinstance(data, dict):
            llm_params_dict = {
                field_name: data.pop(field_name)
                for field_name in LLMParams.model_fields
                if field_name in data
            }
            if llm_params_dict:
                data["llm_params"] = llm_params_dict

        return data

    @model_validator(mode="after")
    def validate_model(self):
        if self.post_processing_strategy is not None and self.llm_params is not None:
            raise ValueError(
                "Only one of 'post_processing_strategy' or 'llm_params' can be provided, not both"
            )
        return self

    @field_validator("messages", mode="after")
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


class ChunkDelta(BaseModel):
    role: str | None = None
    content: str | None = None
    tool_calls: list[ChatMessageToolCall] | None = None


class ChunkChoice(BaseModel):
    index: int
    delta: ChunkDelta | None = None
    finish_reason: str | None = None


class CompletionsChunk(BaseModel):
    id: str
    object: str
    created: float
    model: str
    choices: list[ChunkChoice]


class Choice(BaseModel):
    index: int
    message: ChatMessage


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    prompt_tokens_details: dict[str, Any] | None = None
    completion_tokens_details: dict[str, Any] | None = None
    inference_time_ms: float = 0.0


class ChatResponse(BaseModel):
    id: str
    choices: list[Choice]
    created: int
    model: str
    usage: Usage | None = None
    object: Literal["chat.completion"] = "chat.completion"


class LlmConfig(BaseModel):
    model_config = ConfigDict(strict=True)

    name: str
    description: str = ""
    type: str = "text"
    tool_calling: str = "none"
    enabled: bool = False

    llm_path: str = ""

    # Default value is the one for the Qwen2.5 model.
    max_prompt_size: int = 2047

    ara_endpoint: int | None = None

    # Optional per-model param overrides sent in the POST /v1/models body
    #    "max_completion_tokens": 512,
    #    "seed": 42,
    #    "temperature": 0.0,
    #    "top_k": 0,
    #    "top_p": 0.0,
    #    "repeat_penalty": 1.12,
    #    "repeat_last_n": 32,
    #    "ngram_penalty": 10,
    #    "frequency_penalty": 1.12,
    #    "suppress_penalty": 100.0

    llm_params: dict[str, int | float] | None = None


class SemanticCacheConfig(BaseModel):
    """Configuration for semantic caching."""

    enabled: bool = Field(default=False, description="Enable semantic caching")
    similarity_threshold: float = Field(
        default=0.85,
        ge=0.0,
        le=1.0,
        description="Similarity threshold for cache hits (0.0-1.0)",
    )
    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        description="Model to use for generating embeddings",
    )
    max_cache_size: int = Field(default=1000, ge=1, description="Maximum number of cached entries")
    max_size_percentage_trigger: float = Field(
        default=0.95,
        ge=0.0,
        le=1.0,
        description="Percentage of max_size that triggers eviction",
    )
    eviction_percentage: float = Field(
        default=0.1,
        ge=0.0,
        le=1.0,
        description="Percentage of max_size to evict when max_size_percentage_trigger is reached",
    )
    similarity_metric: str = Field(
        default="cosine",
        description="Similarity metric (cosine, euclidean, dot_product)",
    )

    @field_validator("similarity_metric")
    @classmethod
    def validate_similarity_metric(cls, v: str) -> str:
        """Validate that similarity_metric is one of the allowed values."""
        allowed_metrics = {"cosine", "euclidean", "dot_product"}
        if v not in allowed_metrics:
            raise ValueError(f"similarity_metric must be one of {allowed_metrics}, got '{v}'")
        return v


class CacheFileRequest(BaseModel):
    filepath: str


class ServerConfig(BaseModel):
    model_config_path: str
    log_level: str
    use_tool_guided_generation: bool = False
    available_models: list[LlmConfig]
    semantic_cache: SemanticCacheConfig = Field(
        default_factory=lambda: SemanticCacheConfig(enabled=False),
        description="Semantic cache configuration",
    )
    llm_params: LLMParams = Field(
        description="Default parameters for LLM inference (model-agnostic)",
    )

    @classmethod
    def from_path(cls, path: Path) -> Self:
        try:
            with path.open() as file:
                json_data = file.read()
        except FileNotFoundError as e:
            logger.critical(f"Server configuration file not found at {path}: {e}")
            raise e

        try:
            return cls.model_validate_json(json_data=json_data)
        except ValidationError as e:
            logger.critical(f"Invalid server configuration in {path}: {e}")
            raise

class DeviceModelInfo(BaseModel):
    """Information about a model loaded on a device."""
    name: str
    type: str
    ready: bool


class DeviceMemoryInfo(BaseModel):
    """Memory statistics for an ARA device."""
    total_bytes: int
    used_bytes: int
    free_bytes: int
    total_human: str
    used_human: str
    free_human: str
    utilization_percent: float


class AraDeviceInfo(BaseModel):
    """Information about a single ARA device/endpoint."""
    device_id: int
    memory: DeviceMemoryInfo | None = None
    loaded_models: list[DeviceModelInfo] = Field(default_factory=list)


class DevicesResponse(BaseModel):
    """Response for the /v1/devices endpoint."""
    device_count: int
    devices: list[AraDeviceInfo]

class MetricsResponse(BaseModel):
    """Snapshot of performance stats for a single completed inference."""
    ttft: float = 0.0
    generation_time: float = 0.0
    tps: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    timestamp: float = 0.0
    # Client-supplied X-Request-ID of the inference, used to correlate this
    # snapshot with the caller's own per-call metrics. None when not sent.
    request_id: str | None = None
    # Seconds from request received by the connector to the last token, and
    # from request received to generation start (prompt prep, guided-generation
    # setup). None when the request start time is unknown.
    total_time: float | None = None
    prep_time: float | None = None
    vision_inference_time: float = 0.0
    prefill_time: float = 0.0
    prefill_rate: float = 0.0
    temperature: float = 0.0


class MetricsHistoryResponse(BaseModel):
    """Response for the /metrics endpoint: last inference plus rolling history.

    `last` mirrors the pre-existing MetricsResponse shape so old clients that
    only read that are unaffected; `history` holds up to the collector's
    configured maxlen of past snapshots, newest first.
    """
    last: MetricsResponse | None = None
    history: list[MetricsResponse] = Field(default_factory=list)
