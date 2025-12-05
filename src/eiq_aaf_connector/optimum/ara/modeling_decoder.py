# Copyright (c) 2025, Kinara, Inc. All rights reserved.

import os
from copy import deepcopy
from pathlib import Path
from typing import Optional, Union
import torch
import numpy as np
# import ctypes as c
from transformers import AutoModelForCausalLM
from transformers.generation import GenerationMixin, GenerationMode, LogitsProcessorList, StoppingCriteriaList
from transformers.generation.streamers import BaseStreamer
import time

from .api import dvapi
from .api.dvapi import DVModel, DVSession, dv_status_code
from .api.exceptions import DvApiException
from .configuration_utils import AraPretrainedConfig
from .generation.configuration_utils import AraGenerationConfig, AraHostConfig
from .generation import CustomLogitsProcessor
from .modeling_base import AraModel
from .utils.constants import DEFAULT_GENERATION_CONFIG_NAME
from .utils.file_utils import find_files_matching_pattern
from .utils.utils import get_logits_processor, get_stopping_criteria


class AraModelForCausalLM(AraModel, GenerationMixin):
    """
    AraModelForCausalLM is a wrapper for causal language modeling using Ara models.
    """

    auto_model_class = AutoModelForCausalLM
    main_input_name = "input_ids"
    stateful = False
    pad_token_id = 0
    _token_generation_time = 0
    _num_input_tokens: torch.Tensor = None
    _ttft = 0
    _generated_tokens_count = 0

    def __init__(
        self,
        session,
        model,
        endpoint,
        model_path: Union[Path, str],
        config: "AraPretrainedConfig",
        preprocessors: Optional[list] = None,
        use_cache: Optional[bool] = True,
        **kwargs,
    ):
        """
        Initialize the AraModelForCausalLM.

        Args:
            session: DVSession object for model execution.
            model: DVModel object representing the loaded model.
            endpoint: Endpoint for model inference.
            model_path (Union[Path, str]): Path to the model file.
            config (AraPretrainedConfig): Model configuration.
            preprocessors (Optional[list]): List of preprocessors.
            use_cache (Optional[bool]): Whether to use KV caching.
            **kwargs: Additional keyword arguments.
        """
        super().__init__(
            session=session,
            model=model,
            endpoint=endpoint,
            model_path=model_path,
            config=config,
            preprocessors=preprocessors,
        )
        self.normalized_config = None
        self.num_pkv = 2
        self.use_cache = use_cache
        self.next_token_idx = 0

        self.dvm_path = self.model_path
        self.model_type = self.config.model_type

        self.key_value_input_names = []
        self.key_value_output_names = []

        self.use_merged = False
        self.use_fp16 = False

    @classmethod
    def _load_model(
        cls,
        model_path: Union[str, Path],
        session: DVSession,
        endpoint: dvapi.dv_endpoint,
    ) -> DVModel:
        """
        Loads a DVM model from file with the specified options and updates its generation config.

        Args:
            model_path (Union[str, Path]): Path to the model file.
            config (AraConfig): Model configuration.
            session (DVSession): DVSession object.
            endpoint (dvapi.dv_endpoint): Endpoint for inference.

        Returns:
            DVModel: Loaded model object.
        """
        if isinstance(model_path, Path):
            model_path = str(model_path)

        model_load_options: dvapi.DVModelLoadOptions = (
            dvapi.DVModelLoadOptions.model_load_option(
                model_name="llm_model",
                priority=dvapi.dv_model_priority_level.DV_MODEL_PRIORITY_LEVEL_DEFAULT,
                cache=False,
                model_async=False,
                model_type=dvapi.dv_model_type.DV_MODEL_TYPE_ARA2_LLM_DYN_V2,
            )
        )
        ret, model = session.load_model_from_file_with_options(
            endpoint, model_path, options=model_load_options
        )
        if ret != dvapi.dv_status_code.DV_SUCCESS:
            raise DvApiException(
                f"Could not load model: {dvapi.dv_stringify_status_code(ret)}"
            )

        assert model is not None
        return model

    def prepare_past_key_values(
        self,
        input_ids: np.ndarray,
        past_key_values: Union[None, tuple[tuple[np.ndarray]]],
        use_torch: bool = False,
    ):
        sequence_length = input_ids.shape[1]

        constructor = np  # only want to support numpy arrays
        # might need to change to support custom array wrapper

        # should probably not be needed
        if self.use_merged:
            # Uses without/with branch of a merged decoder depending
            # on whether real past key values are passed
            use_cache_branch = constructor.full((1,), past_key_values is not None)
        else:
            # Uses separate decoders
            use_cache_branch = None

        pkv_output_shape = {}

        # Generate dummy past for the first forward if uses a merged decoder
        if past_key_values is None:
            batch_size = input_ids.shape[0]
            embed_size_per_head = (
                self.config.hidden_size // self.config.num_attention_heads
            )

            # I removed handling of models other than Llama for now
            # will need to add back conditions for model type later

            dtype = constructor.float16 if self.use_fp16 else constructor.float32

            #! I removed control flow for specific model classes (like BloomForCausalLM)
            #! will need to add back later

            num_key_value_heads = self.config.num_key_value_heads

            shape = (batch_size, num_key_value_heads, 0, embed_size_per_head)
            key_or_value = constructor.zeros(shape, dtype=dtype)

            # can't do a KV-cache because can't get the input names from compiled
            # dvm file. Hence making this code unreachable for now
            if False:
                past_key_values = tuple(
                    key_or_value for _ in range(len(self.key_value_input_names))
                )

                for name, value in zip(self.key_value_output_names, past_key_values):
                    shape = [*value.shape]
                    shape[2] += sequence_length
                    pkv_output_shape[name] = shape

        return use_cache_branch, past_key_values, pkv_output_shape

    def prepare_inputs_for_generation(
        self, input_ids: np.ndarray, generation_config: AraGenerationConfig
    ) -> dict[str, np.ndarray]:
        """
        Prepares input and output arrays for generation.

        Args:
            input_ids (np.ndarray): Input token IDs.
            generation_config (AraGenerationConfig): Generation configuration.

        Returns:
            dict: Dictionary with input and output arrays.
        """

        llm_params_obj = self.model._model.llm_params.contents

        vocab_size = llm_params_obj.vocab_size
        num_max_tokens = llm_params_obj.max_num_tokens
        pad_token_id = llm_params_obj.pad_token_id
        is_speculative = llm_params_obj.is_speculative

        # Backward Compatibility before r1.3.1
        if hasattr(llm_params_obj, 'is_host_specd'):
            is_host_specd = llm_params_obj.is_host_specd
        else:
            is_host_specd = False  # or some default value
            print("Warning: 'is_host_specd' attribute not found in dv_model_llm_params")

        if generation_config.ara.target_prompt_post_mcp == 1:
            # post processing on device
            if is_speculative:
                output_size = 4
            else:
                output_size = 1
        else:
            if is_speculative:
                output_size = 4*vocab_size
            else:
                output_size = vocab_size

        if is_host_specd == 1:
            output_size = 4*vocab_size

        # print("output_size : ", output_size)

        output_array = np.zeros(output_size, dtype=np.int32)

        num_tokens = input_ids.size
        padded = np.full(num_max_tokens, pad_token_id, dtype=np.int32)
        padded[:num_tokens] = input_ids
        input_array = padded

        return {
            "input_array": input_array,
            "output_array": output_array,
        }

    def _generate_first_token(
        self,
        input_array: np.ndarray,
        output_array: np.ndarray,
        num_valid_tokens: int,
        num_active_tokens: int,
        generation_config: Optional[AraGenerationConfig] = None,
        **kwargs,
    ) -> dv_status_code:
        """
        Generates the first token using prompt processing.

        Args:
            input_array (np.ndarray): Input array.
            output_array (np.ndarray): Output array.
            num_tokens (int): Number of tokens in the prompt.

        Returns:
            dv_status_code: Status code of the inference.
        """

        skp_tokns = kwargs.pop('tokens_to_skip', 0)
        self.logits_processor = get_logits_processor(generation_config)
        debug_dir = "/home/nxg01053/optimum-ara/debug_assets"
        os.makedirs(debug_dir, exist_ok=True)
        if not generation_config.ara.target_prompt_pre_mcp:  # mcp = 0 means processing on host.
            input_array_block = input_array.view(np.int32)

            input_ids_torch = torch.as_tensor(input_array_block, dtype=torch.int32, device=self.embedding.weight.device)
            # print(input_ids_torch[:10])
            output = self.embedding(input_ids_torch)
            debug_file_path = os.path.join(debug_dir, "input_embeddings.bin")
            output.to(torch.uint8).numpy().tofile(debug_file_path)
            print("Converted output to int8:", output)
            output_scale = self.embedding_scales(input_ids_torch)
            output_scale.numpy().tofile(os.path.join(debug_dir, "input_embedding_scales.bin"))

            print("output dtype:", output.dtype)
            input_array = np.concatenate((input_array.view(np.int8), output.detach().flatten().numpy(), output_scale.detach().flatten().numpy()), axis=0)
            debug_file_path = os.path.join(debug_dir, "total_inputs_first_token.bin")
            input_array.tofile(debug_file_path)
            print(f"Debug file saved at: {debug_file_path}")
            print("embedding output shape:", output.shape)
            print("embedding scale shape:", output_scale.shape)
            print("input_array shape:", input_array.shape)
            print("input_array dtype:", input_array.dtype)

        status, _, _ = self.forward(
            input_array,
            output_array,
            infer_type=dvapi.dv_infer_type.DV_INFER_TYPE_LLM_PROMPT_PROCESSING,
            active_tokens=num_active_tokens,
            valid_tokens=num_valid_tokens,
            tokens_to_skip=skp_tokns
        )
        if not generation_config.ara.target_prompt_post_mcp:
            # Apply MCP on the output logits
            logits_torch = torch.from_numpy(output_array).float().unsqueeze(0).unsqueeze(0)
            input_ids_torch = torch.tensor(self._num_input_tokens).long().unsqueeze(0)

            # Apply processors
            processed_logits = self.logits_processor(input_ids_torch, logits_torch.squeeze(0))
            processed_logits = processed_logits.to(torch.int32).squeeze(0).squeeze(0).numpy()
            # output_array.tofile(os.path.join(debug_dir, "logits_vector_first_token.bin"))
            # print("processed_logits dtype:", output_array.dtype)
            # print(f"Logits vector saved to: {os.path.join(debug_dir, 'logits_vector_first_token.bin')}")

        return status

    def _generate_next_token(
        self,
        input_array: np.ndarray,
        output_array: np.ndarray,
        num_valid_tokens: int,
        num_active_tokens: int,
        generation_config: Optional[AraGenerationConfig] = None,
    ):
        """
        Generates the next token(s) using token generation inference.

        Args:
            input_array (np.ndarray): Input array.
            output_array (np.ndarray): Output array.
            num_valid_tokens (int): Number of valid tokens.
            active_tokens (int): Index for the next token.

        Returns:
            Tuple of status code and inference request object.
        """
        if generation_config.ara.target_token_pre_mcp == 0:
            input_ids_torch = torch.as_tensor(input_array, dtype=torch.long, device=self.embedding.weight.device)
            # print(input_ids_torch[:10])
            output = self.embedding(input_ids_torch)
            output_scale = self.embedding_scales(input_ids_torch)
            input_array = np.concatenate((input_array, output.detach().flatten().numpy().astype(np.int8), output_scale.detach().flatten().numpy().astype(np.int8)), axis=0)

        status, inf_req_obj, infer_time = self.forward(
            input_array,
            output_array,
            infer_type=dvapi.dv_infer_type.DV_INFER_TYPE_LLM_TOKEN_GENERATION,
            active_tokens=num_active_tokens,
            valid_tokens=num_valid_tokens,
            tokens_to_skip=0,
        )

        if not generation_config.ara.target_token_post_mcp:
            # Apply MCP on the output logits
            logits_torch = torch.from_numpy(output_array).float().unsqueeze(0).unsqueeze(0)
            input_ids_torch = torch.tensor(self._num_input_tokens).long().unsqueeze(0)

            # Apply processors
            processed_logits = self.logits_processor(input_ids_torch, logits_torch.squeeze(0))
            processed_logits = processed_logits.to(torch.int32).squeeze(0).squeeze(0).numpy()

        return status, inf_req_obj, infer_time

    def _prepare_generation_config(
        self,
        generation_config: Optional[AraGenerationConfig],
        use_model_defaults=True,
        **kwargs,
    ) -> tuple[AraGenerationConfig, dict]:
        """
        Updates the generation configuration according to generation config or kwargs sent by the user

        Args:
            generation_config (Optional[AraGenerationConfig]): Generation configuration.
            **kwargs: Additional generation parameters.

        Returns:
            AraGenerationConfig: Updated generation configuration.
        """
        gen_config = deepcopy(generation_config)
        if generation_config:
            for key, value in generation_config.to_dict().items():
                setattr(gen_config, key, value)

        for key, value in kwargs.items():
            if key in AraHostConfig.model_fields.keys():
                setattr(gen_config.ara, key, value)
            elif key in gen_config.__dict__.keys():
                setattr(gen_config, key, value)
        return gen_config, kwargs

    def _extract_next_tokens(
        self,
        output_array: np.ndarray,
        input_ids: np.ndarray,
        generation_config: "AraGenerationConfig",
        num_valid_tokens: Optional[int] = 1,
        is_first_token: bool = False,
    ) -> np.ndarray:
        """
        Extract the next tokens depending on MCP mode.
        
        - For first token: If target_prompt_post_mcp = 0 → device returned logits → apply local processors.
        - For first token: If target_prompt_post_mcp = 1 → device returned token IDs → read from output_array.
        - For next tokens: If target_token_post_mcp = 0 → device returned logits → apply local processors.
        - For next tokens: If target_token_post_mcp = 1 → device returned token IDs → read from output_array.

        Args:
            output_array (np.ndarray): Raw device output buffer.
            input_ids (np.ndarray): Current input IDs (for processors).
            generation_config (AraGenerationConfig): Current gen config.
            num_valid_tokens (int): Number of valid tokens when MCP=1.
            is_first_token (bool): Whether this is the first token generation.
        
        Returns:
            np.ndarray: Next tokens as int32 (shape: [num_tokens]).
        """
        vocab_size = self.model._model.llm_params.contents.vocab_size
        if is_first_token:
            # For first token, check target_prompt_post_mcp
            if generation_config.ara.target_prompt_post_mcp == 0:
                # Case: device returned logits
                raw_logits = output_array[:vocab_size].copy()
                processed_logits = self._apply_logit_processing(input_ids, raw_logits)
                next_tokens = np.argmax(processed_logits, axis=-1, keepdims=True).astype(np.int32)
                return next_tokens
            else:
                # Case: device returned tokens
                return output_array[:num_valid_tokens].copy().astype(np.int32)
        else:
            # For next tokens, check target_token_post_mcp
            if generation_config.ara.target_token_post_mcp == 0:
                # Case: device returned logits
                raw_logits = output_array[:vocab_size].copy()
                processed_logits = self._apply_logit_processing(input_ids, raw_logits)
                next_tokens = np.argmax(processed_logits, axis=-1, keepdims=True).astype(np.int32)
                return next_tokens
            else:
                # Case: device returned tokens
                return output_array[:num_valid_tokens].copy().astype(np.int32)
    def _ensure_generation_operators(self, generation_config: Optional[AraGenerationConfig] = None) -> None:
        """
        Ensure self.logits_processor and self.stopping_criteria are set up
        according to the (possibly updated) generation configuration.
        """
        gc = generation_config
        # These two helpers mirror HF's design: a list of score processors and optional stopping rules.
        self.logits_processor = get_logits_processor(gc)
        self.stopping_criteria = get_stopping_criteria(gc)

    def _apply_logit_processing(
        self,
        input_ids: Union[np.ndarray, torch.Tensor],
        raw_logits: np.ndarray,
    ) -> np.ndarray:
        """
        Apply the configured logits processors to raw logits (shape: [vocab_size])
        using the provided input_ids (shape: [1, seq_len]). Returns a numpy array
        with the same shape as raw_logits.

        This centralizes 'local' logit processing so both LLMs and VLMs can use it
        when mcp=0 (i.e., the device returns raw logits and we must process locally).
        """
        # If no processors are configured, return raw logits as-is.
        if not hasattr(self, "logits_processor") or self.logits_processor is None:
            return raw_logits

        # Normalize input_ids to a torch.LongTensor of shape [1, seq_len]
        if isinstance(input_ids, np.ndarray):
            input_ids_torch = torch.from_numpy(input_ids).long()
        else:
            input_ids_torch = input_ids.long()
        if input_ids_torch.dim() == 1:
            input_ids_torch = input_ids_torch.unsqueeze(0)

        # Normalize logits to a torch.FloatTensor of shape [1, vocab_size]
        # (HF LogitsProcessorList expects (batch, vocab))
        logits_torch = torch.from_numpy(raw_logits).float()
        if logits_torch.dim() == 1:
            logits_torch = logits_torch.unsqueeze(0)

        # Apply the processors (e.g., repetition penalty, temperature/top-k/top-p, etc.)
        processed = self.logits_processor(input_ids_torch, logits_torch)

        # Return back to numpy 1D (vocab_size)
        return processed.squeeze(0).detach().cpu().numpy()

    def _update_llm_params(self, generation_config: AraGenerationConfig) -> None:
        """
        Updates the DV model's parameters according to the generation config.

        Args:
            generation_config (AraGenerationConfig): Generation configuration.
        """
        llm_cfg_update: dvapi.DVLLMModelCfgUpdateParams = (
            dvapi.DVLLMModelCfgUpdateParams.llm_model_cfg_options(
                top_k=generation_config.top_k,
                top_p=generation_config.top_p,
                temperature=generation_config.temperature,
                repetition_penalty=generation_config.repetition_penalty,
                target_token_post_mcp=generation_config.ara.target_token_post_mcp,
                target_token_pre_mcp=generation_config.ara.target_token_pre_mcp,
                target_prompt_post_mcp=generation_config.ara.target_prompt_post_mcp,
                target_prompt_pre_mcp=generation_config.ara.target_prompt_pre_mcp,
            )
        )  # the option values to be passed are same as default values of ip args
        ret = dvapi.dv_model_set_llm_cfg_params(
            session=self.session._session,
            endpoint=self.endpoint._endpoint,
            model=self.model._model,
            llm_cfg_update=llm_cfg_update._llm_config_options,
        )
        if ret != dvapi.dv_status_code.DV_SUCCESS:
            raise DvApiException(
                f"Could not load LLM params to DV model: {dvapi.dv_stringify_status_code(ret)}"
            )

    def get_device_temperature(self) -> float:
        model = self.model
        try:
            status, ep_stats, ep_count = dvapi.dv_endpoint_get_statistics(
                self.session._session,
                self.endpoint._endpoint
            )
            
            if status != dvapi.dv_status_code.DV_SUCCESS:
                print(f"Warning: Failed to get device temperature: {dvapi.dv_stringify_status_code(status)}")
                return 0.0
            
            if ep_count.value > 0:
                temperature = ep_stats[0].ep_temp
                return temperature
            else:
                print("Warning: No endpoints found for temperature reading")
                return 0.0
                
        except Exception as e:
            print(f"Warning: Error getting device temperature: {e}")
            return 0.0
        finally:
            if 'ep_stats' in locals() and 'ep_count' in locals() and ep_count.value > 0:
                try:
                    dvapi.dv_endpoint_free_statistics(ep_stats, ep_count.value)
                except:
                    pass
    
    def _handle_host_specd(
        self,
        inputs: Optional[np.ndarray] = None,
        generation_config: Optional[AraGenerationConfig] = None,
        streamer: Optional["BaseStreamer"] = None,
        custom_logits_processor: Optional[CustomLogitsProcessor] = None,
        **kwargs,
    ):
        pad_token_id = self.model._model.llm_params.contents.pad_token_id
        eos_token_id = self.model._model.llm_params.contents.eos_token_id
        num_max_tokens = self.model._model.llm_params.contents.max_num_tokens
        vocab_size = self.model._model.llm_params.contents.vocab_size

        #logits_processor = logits_processor if logits_processor is not None else LogitsProcessorList()

        numpy_inputs = inputs
        input_ids = numpy_inputs.tolist()
        eos_token_ls = (
            generation_config.eos_token_id
            if isinstance(generation_config.eos_token_id, list)
            else [generation_config.eos_token_id]
        )
        eos_token_ls.append(eos_token_id)

        prepared_inputs = self.prepare_inputs_for_generation(
            numpy_inputs, generation_config
        )
        input_array = prepared_inputs["input_array"]
        output_array = prepared_inputs["output_array"]

        num_tokens = numpy_inputs.size     
        generated_list = []
        active_tokens = num_tokens
        num_valid_tokens = num_tokens
        self._token_generation_time = 0
        self._generated_tokens_count = 0
        self._ttft = 0

        ttft_start = time.time()
        status = self._generate_first_token(input_array, output_array, active_tokens, num_valid_tokens, generation_config)
        ttft = time.time() - ttft_start

        # Store TTFT for later access
        self._ttft = ttft

        if status != dv_status_code.DV_SUCCESS:
            raise DvApiException(
                "Failed to generate first token",
                f"{dvapi.dv_stringify_status_code(status)}",
            )

        if generation_config.ara.target_prompt_post_mcp:
            print("Info : This model.dvm requires post processing on Host, ignoring target_prompt_post_mcp coming from generation config")
 
        if custom_logits_processor:
            selected_tokens, candidate_tokens = custom_logits_processor(torch.tensor([input_ids], dtype=torch.long), output_array.reshape(4, vocab_size)[:1])
        else:
            candidate_tokens = np.array([])
            selected_tokens = np.argmax(output_array.reshape(4, vocab_size), axis=-1)
            
        generated_list += selected_tokens[:1].flatten().tolist()
        input_ids += selected_tokens.flatten().tolist()

        if streamer:
            streamer.put(selected_tokens[:1])
        
        num_valid_tokens = candidate_tokens.size + 1

        while True:
            if (
                len(generated_list) + numpy_inputs.size >= num_max_tokens
                or any(token in eos_token_ls for token in selected_tokens)
            ):
                break

            input_array = np.full(4, pad_token_id)
            input_array[0] = selected_tokens[-1]
            for i in range(0, min(candidate_tokens.size, input_array.size - 1)):
                input_array[i+1] = candidate_tokens[i]

            num_active_tokens = (numpy_inputs.size + len(generated_list)) - 1
            num_valid_tokens = 1 + candidate_tokens.size

            input_array = input_array.astype(np.int32)

            status, inf_req, infer_time = self._generate_next_token(
                input_array=input_array,
                output_array=output_array,
                num_valid_tokens=num_valid_tokens,
                num_active_tokens=num_active_tokens,
                generation_config=generation_config
            )
            self._token_generation_time += infer_time

            if status != dv_status_code.DV_SUCCESS or inf_req is None:
                raise DvApiException("Next token generation failed", f"{dvapi.dv_stringify_status_code(status)}",)

            if custom_logits_processor:
                selected_tokens, candidate_tokens = custom_logits_processor(torch.tensor([input_ids], dtype=torch.long), output_array.reshape(4, vocab_size))
            else:
                candidate_tokens = np.array([])
                selected_tokens = np.argmax(output_array, axis=-1, keepdims=True)
            
            if streamer:
                streamer.put(selected_tokens)

            for token in selected_tokens:
                if token in eos_token_ls:
                    if streamer:
                        streamer.end()
                    break
                generated_list.append(token)
                input_ids += token.flatten().tolist()

        # plus one for EOS token
        self._generated_tokens_count = len(generated_list) + 1

        return generated_list

    def generate(
        self,
        inputs: Optional[torch.Tensor] = None,
        generation_config: Optional[AraGenerationConfig] = None,
        input_ids: Optional[Union[torch.Tensor, list]] = None,
        # assistant_model: Optional["AraPreTrainedModel"] = None,
        streamer: Optional["BaseStreamer"] = None,
        logits_processor: Optional[LogitsProcessorList] = None,
        custom_logits_processor: Optional[CustomLogitsProcessor] = None,
        **kwargs,
    ):
        """
        Generates text sequences given input tokens.

        Args:
            inputs (Optional[torch.Tensor]): Input tensor.
            generation_config (Optional[AraGenerationConfig]): Generation configuration.
            input_ids (Optional[Union[torch.Tensor, list]]): Input IDs.
            streamer (Optional[BaseStreamer]): Streamer for output tokens.
            **kwargs: Additional generation parameters.

        Returns:
            torch.Tensor: Generated token IDs.
        """
        if input_ids is not None:
            inputs = input_ids

        if isinstance(inputs, torch.Tensor):
            numpy_inputs = inputs.detach().numpy()
        elif isinstance(inputs, list):
            numpy_inputs = np.array(inputs)
        else:
            numpy_inputs = inputs

        self._num_input_tokens = numpy_inputs

        if numpy_inputs is None or numpy_inputs.size == 0:
            print("Error: input is empty")
            return []

        # updates generation variables according to the generation config sent or kwargs
        generation_config, _ = self._prepare_generation_config(
            generation_config, **kwargs
        )

        self._update_llm_params(generation_config)

        if self.embedding is None and self.embedding_scales is None:
            if not generation_config.ara.target_prompt_pre_mcp and not generation_config.ara.target_token_pre_mcp:
                self._load_embedding_table(self.dvm_path, self.model)

        print(self.model._model.llm_params.contents)
        pad_token_id = self.model._model.llm_params.contents.pad_token_id
        eos_token_id = self.model._model.llm_params.contents.eos_token_id
        is_speculative = self.model._model.llm_params.contents.is_speculative
        num_max_tokens = self.model._model.llm_params.contents.max_num_tokens

        # Backward Compatible with releases before r1.3.1
        if hasattr(self.model._model.llm_params.contents, 'is_host_specd'):
            is_host_specd = self.model._model.llm_params.contents.is_host_specd
        else:
            is_host_specd = False  # or some default value
            print("Warning: 'is_host_specd' attribute not found in dv_model_llm_params")

        if (numpy_inputs.size >= num_max_tokens):
            print(f"input length is greater than or equal to max token length {num_max_tokens}")
            return []

        if is_host_specd:
            print("Info: is host specd is True")
            result = self._handle_host_specd(
                inputs=numpy_inputs,
                generation_config=generation_config,
                streamer=streamer,
                custom_logits_processor=custom_logits_processor,
                logits_processor=logits_processor,
                kwargs=kwargs
            )
            return result
        
        eos_token_ls = (
            generation_config.eos_token_id
            if isinstance(generation_config.eos_token_id, list)
            else [generation_config.eos_token_id]
        )
        eos_token_ls.append(eos_token_id)

        prepared_inputs = self.prepare_inputs_for_generation(
            numpy_inputs, generation_config
        )

        num_tokens = numpy_inputs.size
        next_token_index = num_tokens
        
        input_array = prepared_inputs["input_array"]
        output_array = prepared_inputs["output_array"]

        generated_list = []
        active_tokens = num_tokens
        num_valid_tokens = num_tokens

        # Measure Time to First Token (TTFT)
        ttft_start = time.time()
        status = self._generate_first_token(input_array, output_array, active_tokens, num_valid_tokens, generation_config)
        ttft = time.time() - ttft_start

        # Store TTFT for later access
        self._ttft = ttft
        self._token_generation_time = 0

        if status != dv_status_code.DV_SUCCESS:
            raise DvApiException(
                "Failed to generate first token",
                f"{dvapi.dv_stringify_status_code(status)}",
            )

        if generation_config.ara.target_prompt_post_mcp:
            valid_tokens = output_array[:1].copy().astype("int32")
        else:
            if custom_logits_processor:
                valid_tokens = custom_logits_processor(input_ids=[], scores=output_array, new_prompt=True)
            else:
                valid_tokens = np.argmax(output_array, axis=-1, keepdims=True).astype("int32")
            
        generated_list += valid_tokens[:1].flatten().tolist()
        # # Extract first token using _extract_next_tokens
        # valid_tokens = self._extract_next_tokens(
        #     output_array, 
        #     numpy_inputs, 
        #     generation_config, 
        #     num_valid_tokens=1,
        #     is_first_token=True
        # )
        # generated_list += valid_tokens.flatten().tolist()

        next_token_index += 1
        # First Inference always generate only 1 valid token
        num_valid_tokens = 1

        if streamer:
            streamer.put(valid_tokens)

        while True:
            if (
                len(generated_list) + numpy_inputs.size >= num_max_tokens
                or any(token in eos_token_ls for token in valid_tokens)
            ):
                break

            if is_speculative:
                input_array = np.pad(
                    valid_tokens,
                    (0, 4 - len(valid_tokens)),
                    "constant",
                    constant_values=pad_token_id,
                )
            else:
                input_array = valid_tokens

            status, inf_req, infer_time = self._generate_next_token(
                input_array=input_array,
                output_array=output_array,
                num_valid_tokens=num_valid_tokens,
                num_active_tokens=next_token_index - num_valid_tokens,
                generation_config=generation_config
            )
            self._token_generation_time += infer_time

            if status != dv_status_code.DV_SUCCESS:
                raise DvApiException(
                    "Next token generation failed",
                    f"{dvapi.dv_stringify_status_code(status)}",
                )

            assert inf_req is not None

            num_valid_tokens = (
                inf_req.contents.llm_infer_info.contents.llm_infer_resp_num_valid_tokens
            )
            
            # Check if we got any valid tokens
            if num_valid_tokens == 0:
                # No more tokens generated, break the loop
                print("Error : No more valid token generated!")
                break

            if generation_config.ara.target_token_post_mcp:
                valid_tokens = output_array[:num_valid_tokens]  
            else:
                if custom_logits_processor:
                    valid_tokens = custom_logits_processor(input_ids=[], scores=output_array)
                else:
                    valid_tokens = np.argmax(output_array, axis=-1, keepdims=True)
            # # Extract next tokens using _extract_next_tokens
            # # For MCP=1, we need to get num_valid_tokens first
            # if generation_config.ara.target_token_post_mcp == 1:
            #     num_valid_tokens = (
            #         inf_req.contents.llm_infer_info.contents.llm_infer_resp_num_valid_tokens
            #     )
            #     if num_valid_tokens == 0:
            #         # No more tokens generated, break the loop
            #         break
            # else:
            #     num_valid_tokens = 1  # MCP=0 case, will be handled by _extract_next_tokens

            # valid_tokens = self._extract_next_tokens(
            #     output_array, 
            #     numpy_inputs, 
            #     generation_config, 
            #     num_valid_tokens=num_valid_tokens,
            #     is_first_token=False
            # )
            next_token_index += len(valid_tokens)

            if streamer is not None:
                streamer.put(valid_tokens)

            for token in valid_tokens:
                if token in eos_token_ls:
                    if streamer is not None:
                        streamer.end()
                    break
                generated_list.append(token)

        # plus one for EOS token
        self._generated_tokens_count = len(generated_list)+1

        # generated_list = numpy_inputs.flatten().tolist() + generated_list
        # generated_list = torch.Tensor(generated_list).to(torch.int32).view(1, -1)
        return generated_list

    def _reorder_cache(self, past_key_values, beam_idx):
        raise NotImplementedError

    def get_generation_timing(self):
        """
        Get timing information from the last generation.

        Returns:
            dict: Dictionary containing ttft, total_time, and calculated token_rate
        """
        if not hasattr(self, '_ttft') or not hasattr(self, '_subsequent_start'):
            return None

        return {
            'ttft': self._ttft,
            'total_time': self._token_generation_time + self._ttft,
            'subsequent_time': self._token_generation_time
        }

    def display_perf_statistics(self):
        """
        print performance statistics

        Returns:
            None
        """         
        token_rate = 0
        if self._token_generation_time > 0:
            token_rate = (self._generated_tokens_count - 1)/self._token_generation_time

        print('############### Performance Statistics #################')
        print('Time to first token (TTFT)     :', str(round(self._ttft, 2)) + ' sec')
        print('Generation time (without TTFT) :', str(round(self._token_generation_time, 2)) + ' sec')
        print('Number of input tokens         :', str(round(self._num_input_tokens.size, 2)) + ' tokens')
        print('Number of tokens generated     :', str(round(self._generated_tokens_count, 2)) + ' tokens')
        print('token rate                     :', str(round(token_rate, 2)) + ' tokens/sec' )
        print('temperature                    :', str(round(self.get_device_temperature(), 2)) + " C")
        print('\n')

    @classmethod
    def _get_llm_dvm_path(
        cls,
        pretrained_model_name_or_path: Union[str, Path],
        config: Optional["AraPretrainedConfig"] = None,
        file_name: Optional[str] = None,
        subfolder: str = "",
    ):
        dvm_file = ""
        if file_name:
            if os.path.exists(file_name) and file_name.endswith(".dvm"):
                dvm_file = Path(file_name)
            else:
                print("Warn: file_name provided should be path to *.dvm file")

        if dvm_file == "" and config: 
            if "ara" in config:
                if os.path.exists(config.ara.dvm_path) and str(config.ara.dvm_path).endswith(".dvm"):
                    dvm_file = Path(config.ara.dvm_path)
                else:
                    print("Warn: incorrect dvm file path provided in config : ", config.ara.dvm_path)
                    print("Warn: dvm_path should is a path to *.dvm file")
            else:
                print("Warn: 'ara' is not present in config object")
  
        if dvm_file == "" and os.path.exists(pretrained_model_name_or_path):
            if str(pretrained_model_name_or_path).endswith(".dvm"):
                dvm_file = Path(pretrained_model_name_or_path)
            else:
                # If it's a directory, search for .dvm files (legacy behavior)
                print("Info: Searching for DVM file in Dir :", pretrained_model_name_or_path)
                dvm_files = find_files_matching_pattern(
                    pretrained_model_name_or_path,
                    r".*\.dvm",
                    glob_pattern="**/*.dvm",
                    subfolder=subfolder,
                )
                if len(dvm_files) > 1:
                    print("Warn: Found more than one DVM file in Dir :", pretrained_model_name_or_path)
                if len(dvm_files) < 1:
                    print("Warn: Didn't found any DVM file in Dir :", pretrained_model_name_or_path)
                if len(dvm_files) == 1:
                    dvm_file = dvm_files[0]
                
        if dvm_file == "":
            raise FileNotFoundError("Could not find any DVM model file")
        else:
            print("Info: Found dvm_file, ", dvm_file)
        
        dvm_file = dvm_file.resolve()
        return dvm_file

    @classmethod
    def _get_config(
        cls,
        pretrained_model_name_or_path: Union[str, Path],
        config: Optional["AraPretrainedConfig"] = None,
    ):
        if not config:
            if os.path.isdir(pretrained_model_name_or_path):
                if isinstance(pretrained_model_name_or_path, str):
                    config_path = pretrained_model_name_or_path + '/config.json'
                elif isinstance(pretrained_model_name_or_path, Path):
                    config_path = pretrained_model_name_or_path / 'config.json'
                if os.path.exists(config_path):
                    config = AraPretrainedConfig.from_pretrained(config_path)
                else:
                    print("Warn: Failed to find config.json file in provided directory path, ", pretrained_model_name_or_path)
            else:
                print("Warn: Failed to load config, provided str is not a directory path, ", pretrained_model_name_or_path)
        
        if not config:
            if not os.path.exists(pretrained_model_name_or_path):
                print("Info: Try downloading config.json from hugging_face hub for model_id,", pretrained_model_name_or_path)
                config = AraPretrainedConfig.from_pretrained(pretrained_model_name_or_path)
            else:
                print("Info: create default config object")
                config = AraPretrainedConfig(AraPretrainedConfig.make_ara_config())
        
        return config
        
    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: Union[str, Path],
        config: Optional["AraPretrainedConfig"] = None,
        token: Optional[Union[bool, str]] = None,
        # revision: Optional[str] = None,
        force_download: bool = False,
        # cache_dir: str = HUGGINGFACE_HUB_CACHE,
        file_name: Optional[str] = None,
        subfolder: str = "",
        use_cache: bool = True,
        local_files_only: bool = False,
        use_merged: Optional[bool] = None,
        # provider: str = "CPUExecutionProvider",
        # session_options: Optional[onnxruntime.SessionOptions] = None,
        # provider_options: Optional[Dict[str, Any]] = None,
        # use_io_binding: Optional[bool] = None,
        # model_save_dir: Optional[Union[str, Path, TemporaryDirectory]] = None,
        **kwargs,
    ) -> "AraModelForCausalLM":
        """
        Loads a pretrained AraModelForCausalLM from disk.

        Args:
            pretrained_model_name_or_path (Union[str, Path]): Model identifier or path containig config.json and generation_config.json.
            config (Optional[AraPretrainedConfig]): Model configuration.
            token (Optional[Union[bool, str]]): Token for authentication.
            file_name (Optional[str]): Specific model file name.
            subfolder (str): Subfolder containing the model.
            use_cache (bool): Whether to use KV caching.
            use_merged (Optional[bool]): Use merged decoder.
            **kwargs: Additional arguments.

        Returns:
            AraModelForCausalLM: Loaded model instance.
        """
        
        config = cls._get_config(
                        pretrained_model_name_or_path,
                        config
                    )
        
        dvm_file = cls._get_llm_dvm_path(
                        pretrained_model_name_or_path,
                        config,
                        file_name
                    )
   
        session, endpoint, model = cls.load_model(
            dvm_file, config.ara
        )

        init_cls = cls
        return init_cls(
            session=session,
            model=model,
            endpoint=endpoint,
            model_path=dvm_file,
            config=config,
            use_cache=use_cache,
            kwargs=kwargs,
        )

    @classmethod
    def from_config(cls, config: AraPretrainedConfig, **kwargs):
        """
        Instantiates the model from a model configuration object.

        Args:
            config (AraPretrainedConfig): Model configuration.
            **kwargs: Additional arguments.

        Returns:
            AraModelForCausalLM: Loaded model instance.
        """
        pretrained_model_name_or_path = config.ara.dvm_path
        return cls.from_pretrained(pretrained_model_name_or_path, config=config, **kwargs)

    @classmethod
    def _from_config(cls, config: AraPretrainedConfig, **kwargs):
        """
        Required for AutoConfig Integration
        """
        return cls.from_config(config, **kwargs)

    def save_config(self, save_directory):
        """
        Saves the model configuration to the specified directory.

        Args:
            save_directory (str): Directory to save the configuration.
        """
        os.makedirs(save_directory, exist_ok=True)

        self.config.save_pretrained(save_directory)
        # TODO Add gen config saving option here as well
