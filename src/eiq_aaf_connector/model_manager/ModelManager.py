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

from enum import Enum

from fastapi import BackgroundTasks

from ..config.LoggerConfig import get_logger
from ..llm_engines import Llm, LlmFactory
from ..models.models import LlmConfig, ServerConfig
from ..models.llm_params import LLMParams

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

        # Get config manager with optional custom config path
        self.server_config = server_config
        available_models = self.server_config.available_models
        self._llm_params = self.server_config.default_llm_params

        self.initialize_models(
            available_models=available_models,
            llm_params=self._llm_params,
        )

    def initialize_models(self, available_models: list[LlmConfig], llm_params: LLMParams):
        for model_config in available_models:
            if model_config.enabled:
                ret = self.__load_model(model_config, llm_params=llm_params)
                if ret != MMOpStatus.SUCCESS:
                    logger.error(f"Couldn't load model {model_config.name}")

    def update_model(
        self, model_config: LlmConfig, background_tasks: BackgroundTasks
    ) -> MMOpStatus:
        if not model_config.name in self.models:
            return self.__load_model(
                model_config=model_config,
                llm_params=self._llm_params,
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

    def __load_model(self, model_config: LlmConfig, llm_params: LLMParams, background_tasks: BackgroundTasks | None = None):
        params = {
            "model_name": model_config.name,
            "model_description": model_config.description,
            "max_prompt_size": model_config.max_prompt_size,
            "tool_calling": model_config.tool_calling,
            "llm_path": model_config.llm_path,
            "tokenizer_path": model_config.tokenizer_path,
            # The intention of this is to let the model class know what type is the model to load (for Qwen VL class to Image or Video)
            "server_config": self.server_config,
            "model_type": model_config.type,
            "llm_params": llm_params,
        }

        logger.info(f"Loading Model as {model_config}")
        llm = self.llmFactory.create(model_config.type, params)
        if llm:
            self.models[model_config.name] = llm
            if background_tasks:
                background_tasks.add_task(llm.load_model)
                return MMOpStatus.IN_PROGRESS
            else:
                llm.load_model()
                return MMOpStatus.SUCCESS
        else:
            return MMOpStatus.INVALID_REQUEST

    @property
    def models(self) -> dict[str, Llm]:
        return self._models
