# Copyright 2025-2026 NXP
#
# NXP Confidential and Proprietary. This software is owned or controlled by NXP
# and may only be used strictly in accordance with the applicable license terms.
# By expressly accepting such terms or by downloading, installing, activating
# and/or otherwise using the software, you are agreeing that you have read, and
# that you agree to comply with and are bound by, such license terms.
# If you do not agree to be bound by the applicable license terms, then you may
# not retain, install, activate or otherwise use the software.
#

import functools

from eiq_aaf_connector.config.LoggerConfig import get_logger
from eiq_aaf_connector.config.settings import Settings

logger = get_logger(__name__)


@functools.cache
def get_settings() -> Settings:
    return Settings()
