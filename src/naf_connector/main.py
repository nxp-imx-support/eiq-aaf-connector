# Copyright 2025 NXP
# 
# OpenAI-compatible server for LLMs running on Kinara NPU
#

from fastapi import FastAPI, HTTPException, BackgroundTasks, status, Response
from .llm_engines import *
import uuid

from config.model_config import *
from .models.models import *
from .model_manager.ModelManager import *

# TODO (MAYBE): Make it a command line parameter.
SERVER_CONFIG_PATH = "config/server_config.json"

model_manager = ModelManager(SERVER_CONFIG_PATH)

app = FastAPI(title="OpenAI-compatible Server for LLMs running on Kinara")

@app.get("/v1/models")
async def list_models():
    return { "data": [ModelInfo(id=llm.name, description=llm.description, ready=llm.ready)
                      for llm in model_manager.models.values()] }

@app.get("/v1/models/{model_name}")
async def list_model(model_name: str):
    try:
        llm = model_manager.models[model_name]
    except KeyError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                            detail="Model not found.")

    return { "data": ModelInfo(id=llm.name, description=llm.description, ready=llm.ready) }

@app.post("/v1/models", status_code=status.HTTP_202_ACCEPTED)
async def add_model(req: LlmConfig, background_tasks: BackgroundTasks, response: Response):
    ret = model_manager.update_model(req, background_tasks)

    match ret:
        case MMOpStatus.IN_PROGRESS:
            return {"detail": "Loading in progress."}
        case MMOpStatus.INVALID_REQUEST:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                                detail = "Invalid Request")
        case MMOpStatus.MODEL_ALREADY_LOADED:
            response.status_code = status.HTTP_201_CREATED
            return {"detail": "Already loaded."}

@app.delete("/v1/models/{model_name}")
async def remove_model(model_name: str):
    ret = model_manager.remove_model(model_name)

    match ret:
        case MMOpStatus.SUCCESS:
            return
        case MMOpStatus.FAILED:
            raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                                detail="Could not delete model.")
        case MMOpStatus.MODEL_NOT_FOUND:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                                detail="Model not found.")

@app.post("/v1/chat/completions", response_model=ChatResponse)
async def chat_completions(req: ChatRequest):
    try:
        model = model_manager.models[req.model]
    except KeyError:
        raise HTTPException(status_code=404,
                            detail="Model not found.")
    if not model.ready:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                            detail="Model is loading. Try again later.")
    try:
        result = model.get_full_response(req)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                            detail=str(e))

    return ChatResponse(
        id=f"chatcmpl-{uuid.uuid4()}",
        choices=[Choice(message=result)]
    )

@app.get("/metrics/")
async def display_metrics(model_name: str):
    try:
        model = model_manager.models[model_name]
    except KeyError:
        raise HTTPException(status_code=404, detail="Model not found.")
 
    response = model.get_performance()
    
    return {model.name: response}

@app.post("/params")
async def update_model_params(req: LLMParamsRequest):
    try:
        model = model_manager.models[req.model_name]
        if model.update_params(req) != 0:
            raise ValueError("Failed to update model parameters")
    except KeyError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                            detail="Model not found.")
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                            detail=str(e))

@app.get("/params/{model_name}")
async def get_model_params(model_name: str):
    try:
        model = model_manager.models[model_name]
    except KeyError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                            detail="Model not found.")
    
    params = model.llmParams.model_dump()
    params["max_prompt_size"] = model.max_prompt_size

    return params

    
