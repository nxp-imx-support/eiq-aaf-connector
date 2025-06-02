import llm_engines.TextLlm
from pydantic import BaseModel, ConfigDict
from typing import Optional, Any
import llm_engines


class ModelInfo(BaseModel):
    id: str
    description: str

class ChatMessage(BaseModel):
    role: str
    content: str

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
    description: str
    type: str
    enabled: bool

    llm_path: str = ""
    tokenizer_path: str = ""

class ServerConfig(BaseModel):
    available_models: list[LlmConfig]