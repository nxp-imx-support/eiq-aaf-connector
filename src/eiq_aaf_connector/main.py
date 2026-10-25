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

import logging
import time
from contextlib import asynccontextmanager
from datetime import datetime

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request, Response, status
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse

from pydantic import ValidationError

from .ara_endpoints import get_devices_info
from .benchmark.guidedgen_bench import benchmark_guided_generation
from .config.LoggerConfig import LoggerConfig, get_logger
from .dependencies import get_settings
from .model_manager.ModelManager import MMOpStatus, ModelManager
from .models.models import (
    CacheFileRequest,
    ChatRequest,
    ChatResponse,
    DevicesResponse,
    LlmConfig,
    ModelInfo,
    SemanticCacheConfig,
)
from .semantic_caching.cache_orchestrator import semantic_cache_orchestrator

# Global instances - initialized lazily
model_manager: ModelManager | None = None
logger = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model_manager, logger

    server_config = get_settings().server_config
   
   # Initialize logging early
    LoggerConfig.initialize()
    LoggerConfig.set_level(server_config.log_level)
    logger = get_logger(__name__)
    
    logger.debug("FastAPI startup")

    model_manager = ModelManager(server_config)

    # Initialize semantic cache from server config
    if server_config.semantic_cache:
        semantic_cache_orchestrator.initialize(server_config.semantic_cache)
    else:
        # Initialize with disabled cache if not configured
        semantic_cache_orchestrator.initialize(SemanticCacheConfig(enabled=False))

    yield
    logger.debug("FastAPI shutdown")


app = FastAPI(title="NXP Agentic Framework OpenAI-compatible Connector", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def request_validation_exception_handler(request: Request, exc: RequestValidationError):
    """Handle request validation errors with detailed error information."""
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "detail": "Request validation failed",
            "errors": [
                {
                    "field": " -> ".join(str(loc) for loc in error["loc"]),
                    "message": error["msg"],
                    # "input": error.get("input"),
                }
                for error in exc.errors()
            ],
        },
    )


@app.get("/v1/models")
async def list_models():
    return {
        "data": [
            ModelInfo(id=llm.name, description=llm.description, ready=llm.ready)
            for llm in model_manager.models.values()
        ]
    }


@app.get("/v1/models/{model_name}")
async def list_model(model_name: str):
    try:
        llm = model_manager.models[model_name]
    except KeyError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Model not found.")

    return {"data": ModelInfo(id=llm.name, description=llm.description, ready=llm.ready)}


@app.post("/v1/models", status_code=status.HTTP_202_ACCEPTED)
async def add_model(req: LlmConfig, background_tasks: BackgroundTasks, response: Response):

    ret = model_manager.update_model(req, background_tasks)

    match ret:
        case MMOpStatus.IN_PROGRESS:
            return {"detail": "Loading in progress."}
        case MMOpStatus.INVALID_REQUEST:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Invalid Request",
            )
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
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Could not delete model.",
            )
        case MMOpStatus.MODEL_NOT_FOUND:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Model not found.")


@app.post("/v1/chat/completions", response_model=ChatResponse)
async def chat_completions(req: ChatRequest, request: Request):
    start_time = time.time()
    # Optional client correlation id; stored with this inference's metrics.
    request_id = request.headers.get("x-request-id")

    # Logging request details when logger is set to DEBUG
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
        raise HTTPException(status_code=404, detail="Model not found.")
    if not model.ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is loading. Try again later.",
        )

    # Warm-up request (X-Warmup header): build the guided-generation index for
    # this request's tools in a worker thread and return without inference.
    if request.headers.get("x-warmup"):
        warm = getattr(model, "warm_guided_generation", None)
        try:
            _, tools_schema = await run_in_threadpool(model.prepare_input, req)
            if warm is not None and tools_schema:
                await run_in_threadpool(warm, tools_schema)
        except Exception as e:  # noqa: BLE001 - warm-up is best-effort
            logger.warning(f"Warm-up failed for model {req.model}: {e}")
        return JSONResponse(content={"status": "warmed"})

    try:
        llm_params = model.model_llm_params.with_overrides(
            overrides=req.llm_params,
        ).with_postprocessing_mode(
            mode=req.post_processing_strategy,
        )
    except ValidationError as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(e),
        ) from e

    # Attempt to get cached response (in case cache is enabled)
    cached_response = None
    if model.supports_semantic_cache:
        cached_response = semantic_cache_orchestrator.try_get_cached_response(
            messages=req.messages, model_name=req.model, is_streaming=bool(req.stream)
        )
    else:
        logger.debug(
            f"Semantic cache not supported for model {req.model} (VLM or other non-text-only model)"
        )

    if cached_response:
        return cached_response

    # Acquire the per-endpoint lock so that only one generate() call runs on a
    # given NPU module at a time. All models sharing the same ara_endpoint queue
    # here in FIFO order; models on different endpoints run in parallel.
    endpoint_lock = model_manager.get_inference_lock(model.ara_endpoint)
    endpoint_id = model.ara_endpoint if model.ara_endpoint is not None else 0

    try:
        if req.stream:
            # Serialize streaming inference per ARA endpoint too: the lock is
            # held for the whole stream, so concurrent requests on one NPU do
            # not interleave and do not overwrite each other's timing counters.
            # Time spent waiting for the lock is reported as prep_time.
            async def locked_stream():
                logger.debug(
                    f"[INFERENCE QUEUE] Waiting for endpoint {endpoint_id} lock (streaming {req.model})"
                )
                async with endpoint_lock:
                    logger.debug(
                        f"[INFERENCE QUEUE] Endpoint {endpoint_id} lock acquired - streaming {req.model}"
                    )
                    async for chunk in model.get_response_stream(
                        request=req,
                        llm_params=llm_params,
                        request_id=request_id,
                        received_at=start_time,
                    ):
                        yield chunk
                logger.debug(
                    f"[INFERENCE QUEUE] Endpoint {endpoint_id} lock released after streaming {req.model}"
                )

            return StreamingResponse(
                content=locked_stream(),
                media_type="text/event-stream",
            )
        else:
            # Serialize non-streaming inference per ARA endpoint so that only
            # one generate() call runs on a given NPU module at a time.
            logger.debug(
                f"[INFERENCE QUEUE] Waiting for endpoint {endpoint_id} lock (model {req.model})"
            )
            async with endpoint_lock:
                logger.debug(
                    f"[INFERENCE QUEUE] Endpoint {endpoint_id} lock acquired - non-streaming {req.model}"
                )
                inference_start = time.time()
                response = await model.get_full_response(
                    req, llm_params=llm_params, request_id=request_id, received_at=start_time
                )
                inference_time = (time.time() - inference_start) * 1000
            logger.debug(
                f"[INFERENCE QUEUE] Endpoint {endpoint_id} lock released after non-streaming {req.model}"
            )
            total_latency = (time.time() - start_time) * 1000


            if response.usage:
                response.usage.inference_time_ms = inference_time

            # Cache the response (in case cache is enabled)
            if model.supports_semantic_cache:
                semantic_cache_orchestrator.cache_response_if_enabled(
                    messages=req.messages,
                    response=response,
                    inference_time_ms=inference_time,
                    total_latency_ms=total_latency,
                )
            else:
                logger.debug(
                    f"[NO CACHE] Model {req.model} does not support semantic cache. "
                    f"Inference: {inference_time:.2f}ms, Total: {total_latency:.2f}ms"
                )

        #  Logging response details when logger is set to DEBUG
        if logger.isEnabledFor(logging.DEBUG):
            try:
                with open("latest_response.json", "a") as f:
                    f.write(response.model_dump_json())
                    logger.debug(f"Response logged for model {req.model}")
            except Exception as e:
                logger.error(f"Failed to log response: {e}")

    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(e))

    return response

# Cancel a model response with the given model_id
# POST /response/{response_id}/cancel endpoint
@app.post("/v1/models/{model_name}/cancel")
async def cancel_model_inference(model_name: str):
    """
    Cancel all active inference requests for a specific model.
    Args:
        model_name: The name of the model to cancel inference for
    """
    try:
        model = model_manager.models[model_name]
    except KeyError:
        raise HTTPException(status_code=404, detail="Model not found.")

    if not model.ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not ready.",
        )

    # Cancel all active generations for this model
    cancelled_count = model.cancel_all_generations()

    return {
        "detail": f"Cancelled {cancelled_count} active request(s) for model: {model_name}",
        "model": model_name
    }

@app.get("/metrics/")
async def display_metrics(model_name: str):
    """Return the last inference's performance plus rolling history for a model.

    Response shape: {model_name: {"last": MetricsResponse|None, "history": [...]}}.
    Does not trigger a new measurement -- it reports whatever get_performance()
    already recorded after the most recent completed inference.
    """

    try:
        model = model_manager.models[model_name]
    except KeyError:
        raise HTTPException(status_code=404, detail="Model not found.")

    response = model.get_performance_history()

    return {model.name: response}


@app.get("/params/{model_name}")
async def get_model_params(model_name: str):
    try:
        model = model_manager.models[model_name]
    except KeyError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Model not found.",
        ) from e

    return {
        "llm_params": model.model_llm_params.model_dump(),
        "generation_config": model._model_generation_config.to_json_string() if model._model_generation_config else {},
        "max_prompt_size": model.max_prompt_size,
    }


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


@app.post("/semantic_cache/save")
async def save_cache(req: CacheFileRequest):
    """
    Save the current cache to a JSON file.

    The cache will be saved in a portable JSON format that can be loaded later.

    Args:
        filepath: Path where the cache will be saved (e.g., "/tmp/cache.json")
    """
    if not semantic_cache_orchestrator.is_enabled:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Cache is not enabled")

    try:
        result = semantic_cache_orchestrator.save_cache(req.filepath)
        return {"detail": "Cache saved successfully", "stats": result}
    except Exception as e:
        logger.error(f"Failed to save cache: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to save cache: {str(e)}",
        )


@app.post("/semantic_cache/load")
async def load_cache(req: CacheFileRequest):
    """
    Load cache from a JSON file, replacing current cache contents.

    WARNING: This will flush the current cache state and replace it with
    the contents of the file. The file must be compatible with the current
    cache configuration (similarity metric, max_cache_size, etc.).

    Args:
        filepath: Path to the cache file (e.g., "/tmp/cache.json")
    """
    if not semantic_cache_orchestrator.is_enabled:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Cache is not enabled")

    try:
        result = semantic_cache_orchestrator.load_cache(req.filepath)
        return {"detail": "Cache loaded successfully", "stats": result}
    except FileNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(e))
    except Exception as e:
        logger.error(f"Failed to load cache: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to load cache: {str(e)}",
        )


@app.get("/semantic_cache/stats")
async def get_cache_stats():
    """Get cache statistics."""
    return semantic_cache_orchestrator.get_stats()


@app.get("/semantic_cache/config")
async def get_cache_config():
    """Get current cache configuration."""
    if not semantic_cache_orchestrator.config:
        return {"enabled": False}

    return semantic_cache_orchestrator.config.model_dump()


@app.post("/semantic_cache/config")
async def update_cache_config(config: SemanticCacheConfig):
    """Update cache configuration at runtime."""
    try:
        semantic_cache_orchestrator.update_config(config)
        return {
            "detail": "Cache configuration updated successfully",
            "config": config.model_dump(),
        }
    except ValueError as e:
        logger.warning(f"Invalid cache configuration: {e}")
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Invalid cache configuration: {str(e)}",
        )
    except Exception as e:
        logger.error(f"Failed to update cache configuration: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to update cache configuration: {str(e)}",
        )


@app.post("/semantic_cache/clear")
async def clear_cache():
    """Clear all cache entries."""
    if not semantic_cache_orchestrator.is_enabled:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Cache is not enabled")

    semantic_cache_orchestrator.clear()
    return {"detail": "Cache cleared successfully"}


@app.get("/semantic_cache/entries")
async def list_cache_entries(
    offset: int = 0,
    max_entries: int = 100,
    model_name: str | None = None,
    with_embedding: bool = False,
):
    """
    List cache entries with pagination.

    Args:
        offset: Number of entries to skip (default: 0)
        max_entries: Maximum number of entries to return (default: 100, max: 1000)
        model_name: Optional filter by model name
        with_embedding: If True, include embedding vectors (default: False)
    """
    if not semantic_cache_orchestrator.is_enabled:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Cache is not enabled")

    try:
        return semantic_cache_orchestrator.list_cache_entries(
            offset, max_entries, model_name, with_embedding
        )
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(e))


@app.get("/semantic_cache/entries/{entry_id}")
async def get_cache_entry(entry_id: int, with_embedding: bool = False):
    """
    Get a specific cache entry by ID.

    Args:
        entry_id: The ID of the cache entry
        with_embedding: If True, include the embedding vector (default: False)
    """
    if not semantic_cache_orchestrator.is_enabled:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Cache is not enabled")

    entry = semantic_cache_orchestrator.get_cache_entry(entry_id, with_embedding)

    if entry is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Cache entry with ID {entry_id} not found",
        )

    return entry


@app.delete("/semantic_cache/entries/{entry_id}")
async def delete_cache_entry(entry_id: int):
    """
    Delete a specific cache entry by ID.

    Args:
        entry_id: The ID of the cache entry to delete
    """
    if not semantic_cache_orchestrator.is_enabled:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Cache is not enabled")

    success = semantic_cache_orchestrator.delete_cache_entry(entry_id)

    if not success:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Cache entry with ID {entry_id} not found",
        )

    return {"detail": f"Cache entry {entry_id} deleted successfully"}


@app.get("/v1/devices", response_model=DevicesResponse)
async def list_devices():
    """
    List available ARA devices with memory statistics and loaded models.
    
    Returns information about each ARA device/endpoint including:
    - Device ID
    - Memory statistics (total, used, free)
    - List of models currently loaded on the device
    """
    return get_devices_info(model_manager)
