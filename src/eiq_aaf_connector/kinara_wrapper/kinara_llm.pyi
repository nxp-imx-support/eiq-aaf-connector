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
"""
Python bindings for Kinara LLM library
"""
from __future__ import annotations

import typing

__all__ = ['Abort', 'ApiInterface', 'Error', 'GenerateStatus', 'Generating', 'Init', 'KinaraLLMEvent', 'KinaraLLMState', 'KinaraParams', 'Message', 'Model_Loaded', 'Model_Loaded_Tokenizer_Set', 'Model_Unloaded', 'PerformanceStatistic', 'Proxy_Connected', 'Proxy_Disconnected', 'Running_Prompt', 'Stopped', 'Stopping_Prompt', 'TokenizerInterface', 'TokenizerPy', 'Tokenizer_Set', 'Tokenizer_Unset']
class ApiInterface:
    def __init__(self, arg0: str) -> None:
        ...
    def api_generate(self, arg0: str) -> str:
        ...
    def api_generate_status(self) -> GenerateStatus:
        ...
    @typing.overload
    def api_generate_stream(self, arg0: str) -> int:
        ...
    @typing.overload
    def api_generate_stream(self, arg0: str, arg1: str, arg2: str, arg3: bool) -> int:
        ...
    @typing.overload
    def api_generate_stream(self, arg0: str, arg1: str, arg2: str, arg3: bool) -> int:
        ...
    @typing.overload
    def api_generate_stream(self, arg0: list[int]) -> int:
        ...
    def api_get_generated_token(self) -> str:
        ...
    def api_get_generated_token_ids(self) -> int:
        ...
    def api_get_tokenizer(self) -> TokenizerInterface:
        ...
    @typing.overload
    def api_loadmodel(self, arg0: str) -> int:
        ...
    @typing.overload
    def api_loadmodel(self, arg0: str, arg1: str) -> int:
        ...
    @typing.overload
    def api_loadmodel(self, arg0: str, arg1: str, arg2: str) -> int:
        ...
    @typing.overload
    def api_loadmodel(self) -> int:
        ...
    def api_reset(self) -> None:
        ...
    def api_set_tokenizer(self, tokenizer: TokenizerInterface | None) -> int:
        ...
    def api_stop(self) -> bool:
        ...
    def api_unloadmodel(self) -> bool:
        ...
    def display_performance_statistic(self) -> None:
        ...
    def get_kinara_llm_state(self) -> KinaraLLMState:
        ...
    def get_performance_statistics(self) -> PerformanceStatistic:
        ...
    def get_time_first_token(self) -> str:
        ...
    def get_time_token_sec(self) -> float:
        ...
    def get_version(self) -> str:
        ...
    def is_endpoint_usable(self) -> bool:
        ...
    def reset_performance_statistics(self) -> None:
        ...
    @typing.overload
    def set_image_embeddings(self, arg0: str, arg1: str) -> int:
        ...
    @typing.overload
    def set_image_embeddings(self, arg0: str, arg1: str) -> int:
        ...
    def set_params(self, arg0: dict[str, int | float | float | str]) -> int:
        ...
class GenerateStatus:
    """
    Members:
    
      Generating
    
      Stopped
    
      Error
    
      Abort
    """
    Abort: typing.ClassVar[GenerateStatus]  # value = <GenerateStatus.Abort: 3>
    Error: typing.ClassVar[GenerateStatus]  # value = <GenerateStatus.Error: 2>
    Generating: typing.ClassVar[GenerateStatus]  # value = <GenerateStatus.Generating: 0>
    Stopped: typing.ClassVar[GenerateStatus]  # value = <GenerateStatus.Stopped: 1>
    __members__: typing.ClassVar[dict[str, GenerateStatus]]  # value = {'Generating': <GenerateStatus.Generating: 0>, 'Stopped': <GenerateStatus.Stopped: 1>, 'Error': <GenerateStatus.Error: 2>, 'Abort': <GenerateStatus.Abort: 3>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: int) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: int) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class KinaraLLMEvent:
    """
    Members:
    
      Proxy_Connected
    
      Proxy_Disconnected
    
      Model_Loaded
    
      Model_Unloaded
    
      Tokenizer_Set
    
      Tokenizer_Unset
    
      Running_Prompt
    
      Stopping_Prompt
    """
    Model_Loaded: typing.ClassVar[KinaraLLMEvent]  # value = <KinaraLLMEvent.Model_Loaded: 2>
    Model_Unloaded: typing.ClassVar[KinaraLLMEvent]  # value = <KinaraLLMEvent.Model_Unloaded: 3>
    Proxy_Connected: typing.ClassVar[KinaraLLMEvent]  # value = <KinaraLLMEvent.Proxy_Connected: 0>
    Proxy_Disconnected: typing.ClassVar[KinaraLLMEvent]  # value = <KinaraLLMEvent.Proxy_Disconnected: 1>
    Running_Prompt: typing.ClassVar[KinaraLLMEvent]  # value = <KinaraLLMEvent.Running_Prompt: 6>
    Stopping_Prompt: typing.ClassVar[KinaraLLMEvent]  # value = <KinaraLLMEvent.Stopping_Prompt: 7>
    Tokenizer_Set: typing.ClassVar[KinaraLLMEvent]  # value = <KinaraLLMEvent.Tokenizer_Set: 4>
    Tokenizer_Unset: typing.ClassVar[KinaraLLMEvent]  # value = <KinaraLLMEvent.Tokenizer_Unset: 5>
    __members__: typing.ClassVar[dict[str, KinaraLLMEvent]]  # value = {'Proxy_Connected': <KinaraLLMEvent.Proxy_Connected: 0>, 'Proxy_Disconnected': <KinaraLLMEvent.Proxy_Disconnected: 1>, 'Model_Loaded': <KinaraLLMEvent.Model_Loaded: 2>, 'Model_Unloaded': <KinaraLLMEvent.Model_Unloaded: 3>, 'Tokenizer_Set': <KinaraLLMEvent.Tokenizer_Set: 4>, 'Tokenizer_Unset': <KinaraLLMEvent.Tokenizer_Unset: 5>, 'Running_Prompt': <KinaraLLMEvent.Running_Prompt: 6>, 'Stopping_Prompt': <KinaraLLMEvent.Stopping_Prompt: 7>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: int) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: int) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class KinaraLLMState:
    """
    Members:
    
      Init
    
      Proxy_Connected
    
      Model_Loaded
    
      Tokenizer_Set
    
      Model_Loaded_Tokenizer_Set
    
      Running_Prompt
    """
    Init: typing.ClassVar[KinaraLLMState]  # value = <KinaraLLMState.Init: 0>
    Model_Loaded: typing.ClassVar[KinaraLLMState]  # value = <KinaraLLMState.Model_Loaded: 2>
    Model_Loaded_Tokenizer_Set: typing.ClassVar[KinaraLLMState]  # value = <KinaraLLMState.Model_Loaded_Tokenizer_Set: 4>
    Proxy_Connected: typing.ClassVar[KinaraLLMState]  # value = <KinaraLLMState.Proxy_Connected: 1>
    Running_Prompt: typing.ClassVar[KinaraLLMState]  # value = <KinaraLLMState.Running_Prompt: 5>
    Tokenizer_Set: typing.ClassVar[KinaraLLMState]  # value = <KinaraLLMState.Tokenizer_Set: 3>
    __members__: typing.ClassVar[dict[str, KinaraLLMState]]  # value = {'Init': <KinaraLLMState.Init: 0>, 'Proxy_Connected': <KinaraLLMState.Proxy_Connected: 1>, 'Model_Loaded': <KinaraLLMState.Model_Loaded: 2>, 'Tokenizer_Set': <KinaraLLMState.Tokenizer_Set: 3>, 'Model_Loaded_Tokenizer_Set': <KinaraLLMState.Model_Loaded_Tokenizer_Set: 4>, 'Running_Prompt': <KinaraLLMState.Running_Prompt: 5>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: int) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: int) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class KinaraParams:
    frequency_penalty: float
    generate_max_tokens: int
    is_model_specd: int
    log_mask: str
    model: str
    n_ctx: int
    n_vocab: int
    ngram_penalty: int
    repeat_last_n: int
    repeat_penalty: float
    seed: int
    suppress_penalty: float
    suppress_token_type: str
    target_prompt_post_mcp: int
    target_prompt_pre_mcp: int
    target_token_post_mcp: int
    target_token_pre_mcp: int
    temperature: float
    top_k: int
    top_p: float
    def __init__(self) -> None:
        ...
class Message:
    content: str
    role: str
    @typing.overload
    def __init__(self) -> None:
        ...
    @typing.overload
    def __init__(self, arg0: str, arg1: str) -> None:
        ...
class PerformanceStatistic:
    generated_token_num: int
    input_token_num: int
    llm_average_token_per_second: float
    llm_cancel_duration: int
    llm_first_infer_duration: int
    llm_generate_next_token_duration: int
    llm_load_duration: int
    llm_prompt_evaluation_duration: int
    llm_token_generation_time: int
    llm_unload_duration: int
    tokenizer_load_duration: int
class TokenizerInterface:
    def __init__(self) -> None:
        ...
    def apply_chat_template(self, arg0: list[Message], arg1: bool) -> list[int]:
        ...
    def batch_decode(self, arg0: list[int]) -> list[str]:
        ...
    def decode(self, arg0: int) -> str:
        ...
    def encode(self, arg0: str) -> list[int]:
        ...
    def get_eos_token_id(self) -> int:
        ...
    def get_pad_token_id(self) -> int:
        ...
    def get_pixels(self, arg0: str) -> list[int]:
        ...
    def get_vocab_size(self) -> int:
        ...
    def skip_token_id(self, arg0: int) -> bool:
        ...
    def terminating_token_id(self, arg0: int) -> bool:
        ...
class TokenizerPy(TokenizerInterface):
    def __init__(self, arg0: str) -> None:
        ...
    def set_system_prompt(self, arg0: str) -> None:
        ...
Abort: GenerateStatus  # value = <GenerateStatus.Abort: 3>
Error: GenerateStatus  # value = <GenerateStatus.Error: 2>
Generating: GenerateStatus  # value = <GenerateStatus.Generating: 0>
Init: KinaraLLMState  # value = <KinaraLLMState.Init: 0>
Model_Loaded: KinaraLLMEvent  # value = <KinaraLLMEvent.Model_Loaded: 2>
Model_Loaded_Tokenizer_Set: KinaraLLMState  # value = <KinaraLLMState.Model_Loaded_Tokenizer_Set: 4>
Model_Unloaded: KinaraLLMEvent  # value = <KinaraLLMEvent.Model_Unloaded: 3>
Proxy_Connected: KinaraLLMEvent  # value = <KinaraLLMEvent.Proxy_Connected: 0>
Proxy_Disconnected: KinaraLLMEvent  # value = <KinaraLLMEvent.Proxy_Disconnected: 1>
Running_Prompt: KinaraLLMEvent  # value = <KinaraLLMEvent.Running_Prompt: 6>
Stopped: GenerateStatus  # value = <GenerateStatus.Stopped: 1>
Stopping_Prompt: KinaraLLMEvent  # value = <KinaraLLMEvent.Stopping_Prompt: 7>
Tokenizer_Set: KinaraLLMEvent  # value = <KinaraLLMEvent.Tokenizer_Set: 4>
Tokenizer_Unset: KinaraLLMEvent  # value = <KinaraLLMEvent.Tokenizer_Unset: 5>
