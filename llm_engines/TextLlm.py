# Copyright 2025 NXP
# 
# OpenAI-compatible server for LLMs running on Kinara NPU
#

import kinara_llm_wrapper as kinara_llm
from llm_engines.Llm import Llm
from config.model_config import *
from typing import override

class TextLlm(Llm):
    
    @override
    def load_model(self) -> None:
        self.llm.api_set_tokenizer(self.tokenizer)

        self.llm.api_loadmodel()
        
        llmParams = kinara_llm.getParams()
        self.llm.set_params(llmParams)
        self.ready = True
    
    @override
    def get_full_response(self, prompt: str) -> str:
        print(prompt)
        self.llm.api_generate_stream(prompt)
        
        response = ""
        TTFT = ""
        firstTokenFlag = 1

        while True:
            try:
                outputToken = self.llm.api_get_generated_token()
            except UnicodeDecodeError as e:
                continue

            if len(outputToken) > 0:
                if firstTokenFlag == 1:
                    if outputToken == "\n":
                        outputToken = ""
                    TTFT = self.llm.get_time_first_token()
                    firstTokenFlag = 0
            
                output_stats = "Time to first token: " + str(TTFT) + " | Tokens/Second: " + str(self.llm.get_time_token_sec())
                
                response += outputToken

            if self.llm.api_generate_status() != kinara_llm.GenerateStatus.Generating and len(outputToken) == 0:
                print()
                break
        
        return response
