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

import json

import numpy as np
import torch
from outlines_core import Guide, Index, Vocabulary
from outlines_core.json_schema import build_regex_from_schema

from ...optimum.ara import CustomLogitsProcessor
from ...config.LoggerConfig import get_logger

logger = get_logger(__name__)

class ToolsLogitsProcessor(CustomLogitsProcessor):
            def __init__(self, tool_call_tag: str, tokenizer, tool_call_schema="{}"):
                super().__init__()
                self.tool_call_tag = tool_call_tag
                self.tool_call_schema = tool_call_schema
                dict_schema = json.loads(tool_call_schema)
                regex = build_regex_from_schema(json.dumps(dict_schema))
                
                self.tokenizer = tokenizer
                vocab = tokenizer.get_vocab()
                vocab.pop(tokenizer.eos_token, None)
                vocab = {k: [v] for k, v in vocab.items()}
                
                self.eos_token_id = tokenizer.eos_token_id
                self.vocabulary = Vocabulary(self.eos_token_id, vocab)
                self.index = Index(regex, self.vocabulary)
                self.guide = Guide(self.index)
                self.is_active = False
                self.allowed_tokens = self.guide.get_tokens()
            
            def __call__(self, input_ids: torch.LongTensor, scores: np.ndarray, new_prompt: bool = False, **kwargs) -> np.ndarray:
                if new_prompt:
                    self.guide.reset()
                    self.allowed_tokens = self.guide.get_tokens()
                    self.is_active = False
                if not self.is_active:
                    token = np.argmax(scores, axis=-1, keepdims=True).astype("int32")

                    if self.tokenizer.decode(token[0]) == self.tool_call_tag:
                        logger.debug("Got start tag!")
                        self.is_active = True
                    return token
                
                if self.guide.is_finished():
                    self.is_active = False
                    return np.array([self.tokenizer.encode("</tool_call>")])
                
                masked_scores = np.array([-np.inf] * len(scores))
                for token_id in self.allowed_tokens:
                    masked_scores[token_id] = scores[token_id]
                
                scores = masked_scores
                token = np.argmax(scores, axis=-1, keepdims=True).astype("int32")
                self.allowed_tokens = self.guide.advance(token[0])
                
                logger.debug("TC:" + self.tokenizer.decode(token[0]))
                
                return token