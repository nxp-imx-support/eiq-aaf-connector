from __future__ import annotations

from enum import StrEnum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator

from ..config.LoggerConfig import get_logger
from ..models.helpers import OverridableBaseModel

logger = get_logger(__name__)


class PostprocessingMode(StrEnum):
    SAMPLING = "sampling"
    GREEDY = "greedy"


class LLMParams(OverridableBaseModel):
    """
    Parameters for LLM output generation
    """

    model_config = ConfigDict(validate_assignment=True, frozen=True)

    generate_max_tokens: int = 512
    seed: int = 42
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_k: int = Field(default=0, ge=0)
    top_p: float = Field(default=0.0, ge=0.0, le=1.0)
    repeat_penalty: float = 1.12
    repeat_last_n: int = 32
    ngram_penalty: int = 10
    target_token_post_mcp: int = Field(default=1, ge=0, le=1)
    target_token_pre_mcp: int = Field(default=1, ge=0, le=1)
    target_prompt_post_mcp: int = Field(default=1, ge=0, le=1)
    target_prompt_pre_mcp: int = Field(default=1, ge=0, le=1)
    is_model_specd: int = 0
    frequency_penalty: float = 1.12
    suppress_penalty: float = 100.0

    @computed_field
    @property
    def do_sample(self) -> bool:
        """Return whether post-processing mode "sampling" is intended.

        This intention is assumed when any of post-processing parameters is not set to its default value.

        NOTE: Technically, this assumption is not correct. There are various combinations of
        post-processing parameter values that imply a non-greedy strategy,
        i.e. temp > 0 && (top_k > 1 || top_p > 0).
        """

        return not (self.temperature == self.top_p == self.top_k == 0)

    def with_postprocessing_mode(
        self,
        mode: PostprocessingMode | None,
    ) -> LLMParams:
        match mode:
            case None:
                return self
            case  PostprocessingMode.GREEDY:
                return self.with_overrides(
                    overrides={
                        "temperature": 0.0,
                        "top_k": 0,
                        "top_p": 0.0,
                    }
                )
            case PostprocessingMode.SAMPLING:
                return self.with_overrides(
                    overrides={
                        "temperature": 0.2,
                        "top_k": 40,
                        "top_p": 0.9,
                    }
                )
            case _:
                raise NotImplementedError(f"Postprocessing mode not implemented: {mode}")


class LLMParamsRequest(BaseModel):
    """
    Represents a request for LLM parameters modification.
    """

    model_name: str
    post_processing_strategy: PostprocessingMode | None = None
    params: Optional[dict[str, int | float | str]] = None

    @model_validator(mode="after")
    def validate_model(self):
        if self.post_processing_strategy is not None and self.params is not None:
            raise ValueError(
                "Only one of 'post_processing_strategy' or 'params' can be provided, not both"
            )
        if self.post_processing_strategy is None and self.params is None:
            raise ValueError("Either 'post_processing_strategy' or 'params' must be provided")
        return self
