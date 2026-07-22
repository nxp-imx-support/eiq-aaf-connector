# Copyright 2025-2026 NXP
#
# NXP Proprietary. This software is owned or controlled by NXP
# and may only be used strictly in accordance with the applicable license terms.
# By expressly accepting such terms or by downloading, installing, activating
# and/or otherwise using the software, you are agreeing that you have read, and
# that you agree to comply with and are bound by, such license terms.
# If you do not agree to be bound by the applicable license terms, then you may
# not retain, install, activate or otherwise use the software.
#

from typing import override

import numpy as np
import torch

from ...config.LoggerConfig import get_logger
from .OutlinesLogitsProcessor import OutlinesLogitsProcessor

logger = get_logger(__name__)


class ToolsLogitsProcessor(OutlinesLogitsProcessor):
    def __init__(self, tool_call_tag: str, tokenizer, tool_call_schema="{}"):
        super().__init__(tokenizer=tokenizer, schema=tool_call_schema)

        self.tool_call_tag = tool_call_tag
        self.tool_call_schema = tool_call_schema
        self.is_active = False
        # Rolling buffer used to detect multi-token start tags
        self._token_buffer = ""

    @override
    def reset_guide(self):
        self.is_active = False
        self._token_buffer = ""
        return super().reset_guide()

    @override
    def __call__(
        self,
        input_ids: torch.LongTensor,
        scores: np.ndarray,
        new_prompt: bool = False,
        **kwargs,
    ) -> np.ndarray:
        if new_prompt:
            self.reset_guide()

        if not self.is_active:
            token = np.argmax(scores, axis=-1, keepdims=True).astype("int32")

            # Accumulate tokens to detect multi-token start tags
            self._token_buffer += self.tokenizer.decode(token[0])

            # Keep the buffer bounded to the tag length
            tag_len = len(self.tool_call_tag)
            if len(self._token_buffer) > tag_len * 2:
                self._token_buffer = self._token_buffer[-tag_len:]

            if self._token_buffer.endswith(self.tool_call_tag):
                logger.debug("Got start tag!")
                self.is_active = True
                self._token_buffer = ""
                super().reset_guide()

            return token

        if self.guide.is_finished():
            self.is_active = False
            end_tag_ids = self.tokenizer.encode("</tool_call>", add_special_tokens=False)
            return np.array(end_tag_ids[:1], dtype="int32")

        masked_scores = self.apply_mask(scores)

        return self.select_token(masked_scores)
