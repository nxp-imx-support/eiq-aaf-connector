# Copyright 2025 NXP
# 
# OpenAI-compatible server for LLMs running on Kinara NPU
#

import kinara_llm_wrapper as kinara_llm

LLM_CONFIG_PATH = "/usr/share/llm/llama2-7b-specd/config/kinara_llm_config.json"
TOKENIZER_PATH  = "/usr/share/llm/llama2-7b-specd/tokenizer"

class Llama2Interface:
    def __init__(self):
        self.llm = kinara_llm.ApiInterface(LLM_CONFIG_PATH)
        self.ready = False

    
    def load_model(self):
        self.tokenizer = kinara_llm.TokenizerPy(TOKENIZER_PATH)
        self.llm.api_set_tokenizer(self.tokenizer)

        self.llm.api_loadmodel()
        
        llmParams = kinara_llm.getParams()
        self.llm.set_params(llmParams)
        self.ready = True
    
    def get_full_response(self, prompt: str):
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
        
    def is_ready(self):
        return self.ready
