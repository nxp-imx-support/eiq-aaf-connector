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
from eiq_aaf_connector.models.models import ServerConfig

logger = get_logger(__name__)


@functools.cache
def get_settings() -> Settings:
    return Settings()


@functools.cache
def get_server_config() -> ServerConfig:
    settings = get_settings()

    try:
        with open(settings.server_config_path) as file:
            json_data = file.read()
    except FileNotFoundError as e:
        logger.critical("Server configuration file not found.")
        raise e
    else:
        return ServerConfig.model_validate_json(
            json_data=json_data,
        )
