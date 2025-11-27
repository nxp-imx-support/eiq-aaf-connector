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
from typing import override

import numpy as np
import torch

from .OutlinesLogitsProcessor import OutlinesLogitsProcessor
from ...config.LoggerConfig import get_logger

logger = get_logger(__name__)

class ToolsLogitsProcessor(OutlinesLogitsProcessor):
            def __init__(self, tool_call_tag: str, tokenizer, tool_call_schema="{}"):
                super().__init__(tokenizer=tokenizer, schema=tool_call_schema)

                self.tool_call_tag = tool_call_tag
                self.tool_call_schema = tool_call_schema
                self.is_active = False
            
            @override
            def reset_guide(self):
                 self.is_active = False
                 return super().reset_guide()

            @override
            def __call__(self, input_ids: torch.LongTensor, scores: np.ndarray, new_prompt: bool = False, **kwargs) -> np.ndarray:
                if new_prompt:
                    self.reset_guide()

                if not self.is_active:
                    token = np.argmax(scores, axis=-1, keepdims=True).astype("int32")

                    if self.tokenizer.decode(token[0]) == self.tool_call_tag:
                        logger.debug("Got start tag!")
                        self.is_active = True
                    return token
                
                if self.guide.is_finished():
                    self.is_active = False
                    return np.array([self.tokenizer.encode("</tool_call>")])
                
                masked_scores = self.apply_mask(scores)

                return self.select_token(masked_scores)