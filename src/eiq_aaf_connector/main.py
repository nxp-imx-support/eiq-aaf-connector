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


from fastapi import FastAPI, HTTPException, BackgroundTasks, status, Response
from fastapi.responses import StreamingResponse

import uuid
import logging
from datetime import datetime

from .llm_engines import *
from .models.models import *
from .models.function_schema_models import *
from .model_manager.ModelManager import *
from .config.LoggerConfig import LoggerConfig
from .config.ConfigManager import config_manager
from .benchmark.guidedgen_bench import benchmark_guided_generation

# Initialize logging early
LoggerConfig.initialize()

model_manager = ModelManager()
LoggerConfig.set_level(config_manager.get_server_config().log_level)
logger = get_logger(__name__)

app = FastAPI(title="NXP Agentic Framework OpenAI-compatible Connector")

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

    #  Logging request details when logger is set to DEBUG
    if logger.isEnabledFor(logging.DEBUG):
        try:
            with open("latest_response.json", "a") as f:
                f.write(f"\n--- {datetime.now().isoformat()} ---\n")
                f.write(req.model_dump_json())
                logger.debug(f"Request logged for model {req.model}")
        except Exception as e:
            logger.error(f"Failed to log request: {e}")

    try:
        model = model_manager.models[req.model]
    except KeyError:
        raise HTTPException(status_code=404,
                            detail="Model not found.")
    if not model.ready:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                            detail="Model is loading. Try again later.")
    try:
        if req.stream:
            # If streaming is requested, return a streaming response
            return StreamingResponse(
                model.get_response_stream(req),
                media_type="text/event-stream"
            )
        else:
            result = model.get_full_response(req)
            response = ChatResponse(
            id=f"chatcmpl-{uuid.uuid4()}",
            choices=[Choice(message=result)]
        )
    
        #  Logging response details when logger is set to DEBUG
        if logger.isEnabledFor(logging.DEBUG):
            try:
                with open("latest_response.json", "a") as f:
                    f.write(response.model_dump_json())
                    logger.debug(f"Response logged for model {req.model}")
            except Exception as e:
                logger.error(f"Failed to log request: {e}")

    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                            detail=str(e))

    return response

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

@app.post("/bench/guided_gen_perf")
async def test_outlines_perf(req: ChatRequest):
    """
    Test endpoint to measure Outlines guided generation performance. Accepts identical request format as chat completions.
    
    Runs 10 iterations of the benchmark, each performing:
    - Converting OpenAI tools to Outlines schema
    - Creating vocabulary
    - Building regex from schema
    - Creating Index
    - Running 100 guide advances with random tokens
    
    Reports average values across all runs.
    """

    return benchmark_guided_generation(req)
