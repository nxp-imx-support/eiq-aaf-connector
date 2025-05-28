from abc import ABC, abstractmethod
from config.model_config import *

import kinara_llm_wrapper as kinara_llm

class Llm(ABC):

    def __init__(self,
                 model_name: str,
                 model_description: str,
                 llm_path: str = "",
                 tokenizer_path: str = ""):

        if llm_path == "":
            llm_path = DEFAULT_CONFIG_PATH.format(model_name)
        if tokenizer_path == "":
            tokenizer_path = DEFAULT_TOKENIZER_PATH.format(model_name)

        self.llm = kinara_llm.ApiInterface(llm_path)
        self.tokenizer = kinara_llm.TokenizerPy(tokenizer_path)
        self.name = model_name
        self.description = model_description
        self.ready = False

    @abstractmethod
    def load_model(self,):
        pass
    
    @abstractmethod
    def get_full_response(self, prompt: str) -> str:
        pass

    def is_ready(self):
        return self.ready
    
    def get_name(self) -> str:
        return self.name

    def get_description(self) -> str:
        return self.description