# Copyright 2025 NXP
# 
# OpenAI-compatible server for LLMs running on Kinara NPU
#

from fastapi import FastAPI, HTTPException
from llm_engines import *
import uuid

from config.model_config import *
from config.server_config import *
from models.models import *
from pydantic import ValidationError

# TODO (MAYBE): Make it a command line parameter.
SERVER_CONFIG_PATH = "config/server_config.json"

def load_server_config(path: str) -> Optional[ServerConfig]:
    try:
        with open(path, 'r') as config_file:
            json_data = config_file.read()
            server_config = ServerConfig.model_validate_json(json_data)
            return server_config
    except FileNotFoundError:
        print(f"ERROR: File not found at {path}")
    except ValidationError as e:
        print(e)

def initialize_models(available_models: list[LlmConfig]) -> list[Llm]:
    model_list:list = []
    llmFactory = LlmFactory()
    for model_config in available_models:
        if model_config.enabled:
            params = {"model_name": model_config.name,
                      "model_description": model_config.description,
                      "llm_path": model_config.llm_path,
                      "tokenizer_path": model_config.tokenizer_path}
            llm = llmFactory.create(model_config.type, params)
            if llm:
                model_list.append(llm)
    
    return model_list

def load_models(model_list: list[Llm]) -> None:
    for model in model_list:
        model.load_model()

server_config = load_server_config(SERVER_CONFIG_PATH)
if server_config:
    model_list = initialize_models(server_config.available_models)
    load_models(model_list)
else:
    print("Error initializing server. Stopping.")
    exit()

app = FastAPI(title="OpenAI-compatible Server for LLMs running on Kinara")

@app.get("/v1/models")
async def list_models():
    return { "data": [ModelInfo(id=llm.get_name(), description=llm.get_description()) for llm in model_list] }

@app.post("/v1/chat/completions", response_model=ChatResponse)
async def chat_completions(req: ChatRequest):
    if req.model not in [llm.get_name() for llm in model_list]:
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
