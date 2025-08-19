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


from transformers import AutoTokenizer
import os

from ..models.models import ChatMessage, Tool
from ..config.LoggerConfig import get_logger

logger = get_logger(__name__)

class Tokenizer():
    def __init__(self, tokenizer_path, use_chat_template) -> None:
        logger.info("__init__ called!")

        if (os.path.exists(tokenizer_path)):
            logger.info("Using tokenizer assets from %s", tokenizer_path)
            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True, add_prefix_space=True)
        else:
            logger.error("Failed to access tokenizer path")
            raise ValueError(" Invalid Tokenizer Path : ", tokenizer_path)
        
        self.use_chat_template = use_chat_template
        self.token_cache = []
        self.print_len = 0
        self.processor = None
        self.skip_token_ids = [0, 1, 2]
        self.messages = []

    def set_system_prompt(self, sys_prompt: str): 
        self.messages[0] = {"role": "system", "content": sys_prompt}

    def encode_chat(self, messages: list[ChatMessage], tools: list[Tool] | None = []) -> list[int]:

        text = self.tokenizer.apply_chat_template(
            [message.model_dump(exclude_none=True) for message in messages],
            tokenize=False,
            add_generation_prompt=True,
            tools=[tool.model_dump() for tool in tools] if tools else None
            )
        
        logger.debug("Request with chat template: \n" + text)

        ip_tokens = self.tokenizer([text], return_tensors="np")
        
        # convert torch tensor to a list
        ip_ids = ip_tokens['input_ids'].squeeze().tolist()

        # hack, encode called for new prompt only, flush cached tokens
        self.token_cache = []
        self.print_len = 0
        return ip_ids

    def encode(self, ip_str):
        # add chat template

        messages = [
            self.messages[0] if len(self.messages) > 0 else {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": ip_str}
        ]
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
            )
        
        if not self.use_chat_template:
            text = ip_str

        # tokenize
        ip_tokens = self.tokenizer([text], return_tensors="np")

        # convert torch tensor to a list
        ip_ids = ip_tokens['input_ids'].squeeze().tolist()

        # hack, encode called for new prompt only, flush cached tokens
        self.token_cache = []
        self.print_len = 0
        return ip_ids
    
    def skip_token_id(self, token_id):
        if token_id in self.skip_token_ids:
            return True
        return False
    
    def apply_chat_template(self, messages, add_generation_prompt):
        # Simple concatenation of messages
        text = ""
        for msg in messages:
            text += f"{msg.role}: {msg.content}\n"
        return self.encode(text)
    
    def batch_decode(self, token_ids):
        # Simple decoding - in a real implementation, you would use a proper tokenizer
        return self.decode(token_ids)
    
    def decode(self, token_id: int | str) -> str:
        ''' Returns output string form tokens array
        '''

        if (isinstance(token_id, int)):
            self.token_cache.append(token_id)
        elif (isinstance(token_id, list)):
            self.token_cache.extend(token_id)
        else:
            raise ValueError("Input must be either an integer or a list of token IDs")
    
        detokenized_out = self.tokenizer.decode(self.token_cache)
        printable_text = "overwrite"

        # following logic is required for llama2, without it there is no space between words.
        if detokenized_out.endswith("\n"):
            printable_text = detokenized_out[self.print_len :]
            self.token_cache = []
            self.print_len = 0
        else:
            printable_text = detokenized_out[self.print_len :]
            self.print_len += len(printable_text)
        return printable_text
    
    def get_pixels(self, image_path):
        # This would be implemented for LLAVA models
        return []
