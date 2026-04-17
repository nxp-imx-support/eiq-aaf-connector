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

from __future__ import annotations

import abc
from typing import Self, TypeVar

from pydantic import BaseModel

from ..config.LoggerConfig import get_logger

logger = get_logger(__name__)


T = TypeVar("T", bound=BaseModel)


class OverridableBaseModel(abc.ABC, BaseModel):
    """Base model class that provides override functionality for Pydantic models."""

    def with_overrides(self, overrides: dict[str, str | int | float] | None) -> Self:
        if overrides is None:
            return self
        else:
            return type(self).model_validate(self.model_dump() | overrides)

    def with_overrides_model(self, overrides_model: Self | None) -> Self:
        """Return a copy of self with overridden attributes from a secondary model of the same type.

        Note: From the secondary model, only the attributes that were explicitly set during its
        instantiation will be used as overrides. Attributes with default values ("unset") will be
        ignored. This allows to use the secondary object from a partial instantiation, e.g. from API
        request parameters.
        """
        if overrides_model is None:
            return self
        else:
            return self.with_overrides(
                overrides=overrides_model.model_dump(exclude_unset=True),
            )
