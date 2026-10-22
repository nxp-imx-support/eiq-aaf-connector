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

from ..config.LoggerConfig import get_logger
from .HfLlm import HfLlm
from .Llm import Llm
from .QwenVL import QwenVL
from .Qwen3VL import Qwen3VL

logger = get_logger(__name__)


class LlmFactory:
    __typesMapping: dict[str, type[Llm]] = {
        # Currently only supports text model
        "text": HfLlm,
        # The difference would be inside the class, class will check its own type to know if load image or vl processor
        "qwen_vl_video": QwenVL,
        "qwen_vl_image": QwenVL, 
        "qwen_vl_multimodal": QwenVL,
        "qwen3_vl_video": Qwen3VL,
        "qwen3_vl_image": Qwen3VL,
        "qwen3_vl_multimodal": Qwen3VL, 
    }

    @staticmethod
    def create(type: str, params: dict) -> Llm | None:
        creator = LlmFactory.__typesMapping.get(type)
        if creator:
            try:
                return creator(**params)
            except Exception as e:
                logger.error(f'''Error instantiating object for model
                             with params {params} and error {e}.
                             ''')
                return None
        return None
