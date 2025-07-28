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

from pydantic import ValidationError
from ..llm_engines import *
from ..models.models import *
from enum import Enum
from fastapi import BackgroundTasks
from ..config.LoggerConfig import get_logger
from ..config.ConfigManager import config_manager

logger = get_logger(__name__)

class MMOpStatus(Enum):
    SUCCESS              = 1
    MODEL_NOT_FOUND      = 2
    FAILED               = 3
    INVALID_REQUEST      = 4
    IN_PROGRESS          = 5
    MODEL_ALREADY_LOADED = 6

class ModelManager:
    
    def __init__(self):
        self._models: dict[str, Llm] = {}
        self.llmFactory = LlmFactory()
        
        available_models = config_manager.get_server_config().available_models
        self.initialize_models(available_models)

    def __load_server_config(self, path: str) -> Optional[ServerConfig]:
        try:
            with open(path, 'r') as config_file:
                json_data = config_file.read()
                server_config = ServerConfig.model_validate_json(json_data)
                return server_config
        except FileNotFoundError:
            logger.error(f"ERROR: File not found at {path}")
        except ValidationError as e:
            logger.error(e)
    
    def initialize_models(self, available_models: list[LlmConfig]):
        for model_config in available_models:
            if model_config.enabled:
                ret = self.__load_model(model_config)
                if ret != MMOpStatus.SUCCESS:
                    logger.error(f"Couldn't load model {model_config.name}")

    def update_model(self,
                     model_config: LlmConfig,
                     background_tasks: BackgroundTasks) -> MMOpStatus:
        if not model_config.name in self.models:
            return self.__load_model(model_config, background_tasks)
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
        params = {"model_name": model_config.name,
                      "model_description": model_config.description,
                      "max_prompt_size": model_config.max_prompt_size,
                      "tool_calling": model_config.tool_calling,
                      "llm_path": model_config.llm_path,
                      "tokenizer_path": model_config.tokenizer_path}
            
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
