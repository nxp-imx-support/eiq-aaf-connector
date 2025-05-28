# Copyright 2025 NXP
# 
# OpenAI-compatible server for LLMs running on Kinara NPU
#

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uuid
from llm_engines.TextLlm import TextLlm
from llm_engines.Llm import Llm
from config.model_config import *
from config.server_config import *

def initialize_models(available_models: dict) -> list[Llm]:
    model_list = []
    for name, description in AVAILABLE_MODELS.items():
        if description[1] == "text":
            model_list.append(TextLlm(name, description[0]))
        # TODO: Implement multimodal models
        # elif description[1] == "multimodal":
        #     model_list.append(VideoLlm(name))
        else:
            print(f"Model {name} not supported.")
    
    return model_list

def load_models(model_list: list[Llm]) -> None:
    for model in model_list:
        model.load_model()

model_list = initialize_models(AVAILABLE_MODELS)
load_models(model_list)

app = FastAPI(title="OpenAI-compatible Server for LLMs running on Kinara")
print("Up and running\n")

class ModelInfo(BaseModel):
    id: str
    description: str

class ChatMessage(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    model: str
    messages: list[ChatMessage]

class Choice(BaseModel):
    message: ChatMessage

class ChatResponse(BaseModel):
    id: str
    choices: list[Choice]

@app.get("/v1/models")
async def list_models():
    return { "data": [ModelInfo(id=k, description=v[0]) for k, v in AVAILABLE_MODELS.items()] }

@app.post("/v1/chat/completions", response_model=ChatResponse)
async def chat_completions(req: ChatRequest):
    if req.model not in AVAILABLE_MODELS:
        raise HTTPException(status_code=404, detail="Model not found")
    # Flatten messages into a prompt
    prompt = "\n".join(f"{m.role}: {m.content}" for m in req.messages)

    matching_models = [model for model in model_list if model.get_name() == req.model]
    if len(matching_models) != 1:
        raise HTTPException(status_code=500, detail="Internal error")

    result = matching_models[0].get_full_response(prompt)
    text = result.strip()

    return ChatResponse(
        id=f"chatcmpl-{uuid.uuid4()}",
        choices=[Choice(message=ChatMessage(role="assistant", content=text))]
    )
