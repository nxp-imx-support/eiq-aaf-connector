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
from pathlib import Path
from typing import Self

from pydantic import AliasChoices, Field, computed_field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from ..models.models import ServerConfig


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="EIQ_CONNECTOR_",
    )

    dv_tgt_root: Path = Field(
        default=Path("/usr/share/rt-sdk-ara240/"),
        description="Path to ARA SDK root",
        validation_alias=AliasChoices(
            "DV_TGT_ROOT",
        ),
    )

    server_config_path: Path = Field(
        default=Path("./config/server_config.json"),
        description="Path to custom server configuration JSON",
    )

    server_config_path_installed: Path = Field(
        default=Path("/usr/share/eiq/aaf-connector/server_config.json"),
        description="Path to installed server configuration JSON",
    )

    @model_validator(mode="after")
    def validate_paths(self) -> Self:
        if not self.dv_tgt_root.exists():
            raise ValueError(f"Path to ARA SDK root does not exist: {self.dv_tgt_root}")

        if not self.server_config_path.exists() and not self.server_config_path_installed.exists():
            raise ValueError(
                f"Server config file not found at any: {self.server_config_path}, {self.server_config_path_installed}"
            )

        return self

    @computed_field
    @functools.cached_property
    def server_config(self) -> ServerConfig:
        if self.server_config_path.exists():
            return ServerConfig.from_path(
                path=self.server_config_path,
            )
        else:
            return ServerConfig.from_path(
                path=self.server_config_path_installed,
            )
