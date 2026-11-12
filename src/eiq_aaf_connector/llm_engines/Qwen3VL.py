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

from .QwenVL import QwenVL


class Qwen3VL(QwenVL):
    """Engine for Qwen3-VL DVMs.

    Qwen3-VL vision front-end:
      - the vision encoder consumes a quantized input plus a vision position
        table and its scale (no separate input scale file),
      - the visual patch size is 16 (not 28), so media must be resized to
        384x384 instead of 336x336,
      - the vision encoder emits deepstack features (ds0/ds1/ds2) in addition
        to the token embeddings.
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.resized_dim: int = 384
        self.multimodal_type: str = "qwen3_vl_multimodal"
        self.video_type: str = "qwen3_vl_video"
        self.image_type: str = "qwen3_vl_image"
        self.image_patch_size = 16
        self.use_video_metadata = True
