# Copyright 2025 NXP
# 
# OpenAI-compatible server for LLMs running on Kinara NPU
#

import kinara_llm_wrapper as kinara_llm
from .Llm import Llm
from config.model_config import *
from typing import override
from models.models import *

class TextLlm(Llm):
    
    @override
    def load_model(self) -> None:
        self.llm.api_set_tokenizer(self.tokenizer)

        self.llm.api_loadmodel()
        
        #FIXME: We need to move this function from C++ into the python code.
        llmParams = kinara_llm.getParams()
        self.llm.set_params(llmParams)
        self._ready = True

    @override
    def unload_model(self) -> bool:
        return self.llm.api_unloadmodel()

    @override
    def get_full_response(self,  request: ChatRequest) -> ChatMessage:
        if self.tool_parser:
            request = self.tool_parser.parse_request(request)
        
        if request.messages[0].content and request.messages[0].role == "system":
            self.tokenizer.set_system_prompt(request.messages[0].content)
            request.messages.pop(0)

        prompt = "\n".join(f"{m.role}: {m.content}" for m in request.messages if m.content)

        #TODO: This is currently here for debugging, replace with logging before release 
        print("========================================================")
        print(prompt)
        print("========================================================")
        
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
        
        if self.tool_parser:
            response = self.tool_parser.parse_response(response)
        else:
            response = ChatMessage(role = "assistant", content = response)

        return response
