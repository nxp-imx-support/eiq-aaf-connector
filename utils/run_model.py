# Copyright 2025 NXP
# 
# Basic Text Prompt-Response loop for llama2 running on Kinara NPU
#

import src.eiq_aaf_connector.kinara_wrapper.kinara_llm_wrapper as kinara_llm

LLM_CONFIG_PATH = "/usr/share/llm/llama2-7b-specd/config/kinara_llm_config.json"
TOKENIZER_PATH  = "/usr/share/llm/llama2-7b-specd/tokenizer"

llm = kinara_llm.ApiInterface(LLM_CONFIG_PATH)

tokenizer = kinara_llm.TokenizerPy(TOKENIZER_PATH)

llm.api_set_tokenizer(tokenizer)
llm.api_loadmodel()
llmParams = kinara_llm.getParams()
llm.set_params(llmParams)

while True:
    print("Preparing to get input")
    print(":>", end="")
    prompt = input()
    print("Prompt is:" + prompt)
    llm.api_generate_stream(prompt)
    print("Generated Stream!")

    firstTokenFlag = 1
    with open("test.txt", "w") as f:
        while True:
            # Model tends to print undecodable characters,
            # so we ignore them
            try:
                outputToken = llm.api_get_generated_token()
            except UnicodeDecodeError as e:
                continue

            if len(outputToken) > 0:
                if firstTokenFlag == 1:
                    if outputToken == "\n":
                        outputToken = ""
                    TTFT = llm.get_time_first_token()
                    firstTokenFlag = 0
            
                output_stats = "Time to first token: " + str(TTFT) + " | Tokens/Second: " + str(llm.get_time_token_sec())
                
                print(outputToken, end="", flush=True)
                f.write(outputToken)

            if llm.api_generate_status() != kinara_llm.GenerateStatus.Generating and len(outputToken) == 0:
                print()
                break
    
    print(output_stats)
