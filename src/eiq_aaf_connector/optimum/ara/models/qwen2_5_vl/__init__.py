# Copyright (c) 2025, Kinara, Inc. All rights reserved.

from transformers import AutoConfig, AutoModelForImageTextToText, AutoModelForVision2Seq

from .configuration_qwen2_5_vl import AraQwen2_5VLConfig
from .modeling_qwen2_5_vl import AraQwen2_5_VLForConditionalGeneration
from .processing_qwen2_5_vl import QwenVLProcessor

# Register with transformers library for seamless HF integration
AutoConfig.register("ara_qwen_vl", AraQwen2_5VLConfig)
AutoModelForImageTextToText.register(AraQwen2_5VLConfig, AraQwen2_5_VLForConditionalGeneration)
AutoModelForVision2Seq.register(AraQwen2_5VLConfig, AraQwen2_5_VLForConditionalGeneration)

__all__ = [
    "AraQwen2_5VLConfig",
    "AraQwen2_5_VLForConditionalGeneration",
    "QwenVLProcessor",
] 