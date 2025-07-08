from pydantic import BaseModel, ConfigDict
from typing import Optional, Any


class ModelInfo(BaseModel):
    id: str
    description: str
    ready: bool

class ChatMessage(BaseModel):
    role: str
    #FIXME: message should contain at least one of the following, but no easy
    # way to show this in pydantic found for now. JSON Schema has this via "anyOf"
    content: Optional[str] = None
    tool_calls: Optional[list[dict]] = None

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

class ServerConfig(BaseModel):
    available_models: list[LlmConfig]