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

from abc import ABC, abstractmethod
from typing import Generator

from ..models.models import *
from .ToolParsers import ToolParserFactory, ToolParser
from .Tokenizer import Tokenizer
from ..config.ConfigManager import config_manager

from ..kinara_wrapper import kinara_llm

class Llm(ABC):

    def __init__(self,
                 model_name: str,
                 model_description: str,
                 max_prompt_size: int,
                 tool_calling: str = "no",
                 llm_path: str = "",
                 tokenizer_path: str = ""):

        server_config = config_manager.get_server_config()
        if llm_path == "":
            llm_path = server_config.model_config_path.format(model_name)
        if tokenizer_path == "":
            tokenizer_path = server_config.model_tokenizer_path.format(model_name)

        self.llm = kinara_llm.ApiInterface(llm_path)
        self.tokenizer = Tokenizer(tokenizer_path, True)
        self._name = model_name
        self._description = model_description
        self.set_tool_parser(tool_calling)
        self.max_prompt_size = max_prompt_size
        self.llmParams: LLMParams
        self._ready = False

    def set_tool_parser(self, tool_calling:str):
        tool_parser_factory = ToolParserFactory()
        self.tool_parser = tool_parser_factory.create(tool_calling)

    @abstractmethod
    def update_params(self, request: LLMParamsRequest) -> int:
        pass
    
    @abstractmethod
    def get_performance(self) -> dict:
        pass

    @abstractmethod
    def load_model(self):
        pass

    @abstractmethod
    def unload_model(self) -> bool:
        pass
    
    @abstractmethod
    def get_response_stream(self, request: ChatRequest) -> Generator[str, Any, None]:
        pass

    @abstractmethod
    def get_full_response(self, request: ChatRequest) -> ChatMessage:
        pass

    @abstractmethod
    def get_default_params(self, post_processing_approach: str) -> LLMParams:
        pass

    @property
    def ready(self) -> bool:
        return self._ready

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return self._description