from pydantic import ValidationError
from ..llm_engines import *
from ..models.models import *
from enum import Enum
from fastapi import BackgroundTasks

class MMOpStatus(Enum):
    SUCCESS              = 1
    MODEL_NOT_FOUND      = 2
    FAILED               = 3
    INVALID_REQUEST      = 4
    IN_PROGRESS          = 5
    MODEL_ALREADY_LOADED = 6

class ModelManager:
    
    def __init__(self, server_config_path: str):
        self._models: dict[str, Llm] = {}
        self.llmFactory = LlmFactory()

        server_config = self.__load_server_config(server_config_path)
        if server_config:
            self.initialize_models(server_config.available_models)
        else:
            print("Error initializing server. Stopping.")
            exit()

    def __load_server_config(self, path: str) -> Optional[ServerConfig]:
        try:
            with open(path, 'r') as config_file:
                json_data = config_file.read()
                server_config = ServerConfig.model_validate_json(json_data)
                return server_config
        except FileNotFoundError:
            print(f"ERROR: File not found at {path}")
        except ValidationError as e:
            print(e)
    
    def initialize_models(self, available_models: list[LlmConfig]):
        for model_config in available_models:
            if model_config.enabled:
                ret = self.__load_model(model_config)
                if ret != MMOpStatus.SUCCESS:
                    print(f"Couldn't load model {model_config.name}")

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
