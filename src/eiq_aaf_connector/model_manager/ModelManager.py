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

import asyncio
from enum import Enum

from fastapi import BackgroundTasks

from ..config.LoggerConfig import get_logger
from ..llm_engines import Llm, LlmFactory
from ..models.models import LlmConfig, ServerConfig

logger = get_logger(__name__)


class MMOpStatus(Enum):
    SUCCESS = 1
    MODEL_NOT_FOUND = 2
    FAILED = 3
    INVALID_REQUEST = 4
    IN_PROGRESS = 5
    MODEL_ALREADY_LOADED = 6


class ModelManager:

    def __init__(self, server_config: ServerConfig):
        self._models: dict[str, Llm] = {}
        self.llmFactory = LlmFactory()

        # One asyncio.Lock per ARA endpoint (NPU module).
        self._endpoint_locks: dict[int, asyncio.Lock] = {}

        # Get config manager with optional custom config path
        self.server_config = server_config
        available_models = self.server_config.available_models

        self.initialize_models(
            available_models=available_models,
        )

    def initialize_models(self, available_models: list[LlmConfig]):
        for model_config in available_models:
            if model_config.enabled:
                ret = self.__load_model(model_config)
                if ret != MMOpStatus.SUCCESS:
                    logger.error(f"Couldn't load model {model_config.name}")

    def update_model(
        self, model_config: LlmConfig, background_tasks: BackgroundTasks
    ) -> MMOpStatus:
        if model_config.name not in self.models:
            return self.__load_model(
                model_config=model_config,
                background_tasks=background_tasks,
            )
        else:
            if self.models[model_config.name].ready:
                # Update the tool parser with the one requested
                self.models[model_config.name].set_tool_parser(model_config.tool_calling)
                return MMOpStatus.MODEL_ALREADY_LOADED
            else:
                return MMOpStatus.IN_PROGRESS

    def remove_model(self, model_name: str) -> MMOpStatus:
        try:
            if self.models[model_name].unload_model():
                del self.models[model_name]
                return MMOpStatus.SUCCESS
            else:
                return MMOpStatus.FAILED
        except KeyError:
            return MMOpStatus.MODEL_NOT_FOUND

    def __load_model(self, model_config: LlmConfig, background_tasks: BackgroundTasks | None = None):
        params = {
            "model_name": model_config.name,
            "model_description": model_config.description,
            "max_prompt_size": model_config.max_prompt_size,
            "tool_calling": model_config.tool_calling,
            "llm_path": model_config.llm_path,
            # The intention of this is to let the model class know what type is the model to load (for Qwen VL class to Image or Video)
            "server_config": self.server_config,
            "model_type": model_config.type,
            "ara_endpoint": model_config.ara_endpoint,
            "model_llm_params": model_config.llm_params
        }

        logger.info(f"Loading Model as {model_config}")
        llm = self.llmFactory.create(model_config.type, params)
        if llm:
            self.models[model_config.name] = llm
            if background_tasks:
                background_tasks.add_task(_load_and_warm, llm)
                return MMOpStatus.IN_PROGRESS
            else:
                _load_and_warm(llm)
                return MMOpStatus.SUCCESS
        else:
            return MMOpStatus.INVALID_REQUEST

    def get_inference_lock(self, ara_endpoint: int | None) -> asyncio.Lock:
        """Return the FIFO asyncio.Lock for the given ARA endpoint.

        All models assigned to the same endpoint share one lock, so only one
        generate() call runs on that physical NPU at a time.  Models on
        different endpoints receive independent locks and execute in parallel.

        Args:
            ara_endpoint: The endpoint index from LlmConfig.ara_endpoint.
                          None is treated as endpoint 0 (the default NPU).

        Returns:
            The asyncio.Lock for that endpoint, created on first call.
        """
        key = ara_endpoint if ara_endpoint is not None else 0
        if key not in self._endpoint_locks:
            self._endpoint_locks[key] = asyncio.Lock()
        return self._endpoint_locks[key]

    @property
    def models(self) -> dict[str, Llm]:
        return self._models


def _load_and_warm(llm) -> None:
    """Load the model, then pre-build the setup independent guided-generation
    vocabulary so the first tool request does not pay for it."""
    llm.load_model()
    warm = getattr(llm, "warm_guided_generation", None)
    if warm is None:
        return
    try:
        warm()
    except Exception as e:  # noqa: BLE001 - warm-up is best-effort
        logger.warning(f"Guided generation warm-up failed for {llm.name}: {e}")
