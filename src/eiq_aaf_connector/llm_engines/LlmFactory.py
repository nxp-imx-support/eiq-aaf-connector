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

from .TextLlm import TextLlm
from .HfLlm import HfLlm
from .Llm import Llm
from .QwenVL import QwenVL

from ..config.LoggerConfig import get_logger

logger = get_logger(__name__)

class LlmFactory:
    __typesMapping: dict[str, type[Llm]] = {
        # Currently only supports text model
        "text": TextLlm,
        "hf": HfLlm,
        "qwen_vl": QwenVL,
    }

    @staticmethod
    def create(type: str, params : dict) -> Llm | None:
        creator = LlmFactory.__typesMapping[type]
        if creator:
            try:
                return creator(**params)
            except Exception as e:
                logger.error(f'''Error instantiating object for model
                             with params {params} and error {e}.
                             ''')
                return None
        return None
