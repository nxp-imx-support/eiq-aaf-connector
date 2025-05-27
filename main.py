# Copyright 2025 NXP
# 
# OpenAI-compatible server for LLMs running on Kinara NPU
#

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import subprocess, uuid
from llama2Interface import Llama2Interface

llama2 = Llama2Interface()
llama2.load_model()

app = FastAPI(title="OpenAI-compatible Server for LLMs running on Kinara")
print("Up and running\n")

class ModelInfo(BaseModel):
    id: str
    description: str

AVAILABLE_MODELS = {
    "llama2-7b-specd": "Optimized Llama2 7B instance(text only)."
}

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
    return { "data": [ModelInfo(id=k, description=v) for k, v in AVAILABLE_MODELS.items()] }

@app.post("/v1/chat/completions", response_model=ChatResponse)
async def chat_completions(req: ChatRequest):
    if req.model not in AVAILABLE_MODELS:
        raise HTTPException(status_code=404, detail="Model not found")
    # Flatten messages into a prompt

    prompt = "\n".join(f"{m.role}: {m.content}" for m in req.messages)
    # Call your hardware runtime (adjust command as needed)
    
    result = llama2.get_full_response(prompt)
    text = result.strip()

    return ChatResponse(
        id=f"chatcmpl-{uuid.uuid4()}",
        choices=[Choice(message=ChatMessage(role="assistant", content=text))]
    )
