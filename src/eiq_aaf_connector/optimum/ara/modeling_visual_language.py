# Copyright (c) 2025, Kinara, Inc. All rights reserved.

import os
import logging
import time
from pathlib import Path
from typing import Optional, Union
from time import perf_counter

import numpy as np
import torch
from transformers import GenerationConfig
from transformers.utils.generic import ModelOutput
from transformers.generation.streamers import BaseStreamer

from .api import dvapi
from .api.dvapi import DVSession, dv_status_code
from .api.exceptions import DvApiException
from .configuration_utils import AraConfig, AraPretrainedConfig, InterfaceType
from .generation.configuration_utils import AraGenerationConfig
from .modeling_decoder import AraModelForCausalLM
from .utils.logger import get_logger
from .utils.constants import DEFAULT_GENERATION_CONFIG_NAME
from .utils.utils import dequantize, quantize

# Configure logging
logging.getLogger("urllib3").setLevel(logging.WARNING)
logging.getLogger("transformers").setLevel(logging.WARNING)
logging.getLogger("huggingface_hub").setLevel(logging.WARNING)
logging.getLogger("qwen_vl_utils").setLevel(logging.WARNING)
logging.getLogger("PIL").setLevel(logging.WARNING)
logging.getLogger("torchvision").setLevel(logging.WARNING)
logging.getLogger().setLevel(logging.WARNING)

logger = get_logger(__name__)


class AraModelForVisualCausalLM(AraModelForCausalLM):
    """
    Base class for visual language models (LLaVA, Qwen-VL, etc.).

    Provides common functionality for vision-language models including:
    - Image processing and feature extraction
    - Vision-language fusion
    - Quantization utilities
    """

    def __init__(
        self,
        session,
        model,
        endpoint,
        model_path: Union[Path, str],
        config,
        vision_model: bool = None,
        **kwargs,
    ):
        """
        Initialize visual language model.

        Args:
            session: Session for model management (LLaVASession, etc.)
            model_path: Path to the model directory
            config: Model configuration
            **kwargs: Additional arguments
        """
        self.vision_model = vision_model
        super().__init__(
            session=session,
            model=model,
            endpoint=endpoint,
            model_path=model_path,
            config=config,
            kwargs=kwargs,
        )

        # Load components
        self._load_quantization_constants()
        self._load_embedding_table1()

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: Union[str, Path],
        config: Optional["AraPretrainedConfig"] = None,
        file_name: Optional[str] = None,
        use_cache: bool = True,
        use_merged: Optional[bool] = None,
        **kwargs,
    ) -> "AraModelForVisualCausalLM":
        """
        VLM-specific from_pretrained that loads both LLM and vision models.
        """        

        # Load config using parent class method
        config = cls._get_config(
            pretrained_model_name_or_path,
            config
        )
        
        # Get LLM DVM path using parent class method
        llm_path = cls._get_llm_dvm_path(
            pretrained_model_name_or_path,
            config,
            file_name
        )
        
        # Get vision DVM path using new method
        vision_path = cls._get_vision_dvm_path(config)
        
        # VLM-specific: Load both LLM and vision models
        session, endpoint, llm_model = cls.load_model(
            llm_path, config.ara
        )
        # Load vision model
        vision_model = cls._load_vision_model(str(vision_path), session, endpoint)

        # Create VLM instance
        return cls(
            session=session,
            model=llm_model,
            endpoint=endpoint,
            model_path=llm_path,
            config=config,
            use_cache=use_cache,
            vision_model=vision_model,
            **kwargs
        )

    @classmethod
    def _get_vision_dvm_path(
        cls,
        config: "AraPretrainedConfig"
    ):
        vision_path = ""
        if config: 
            if "ara" in config:
                if os.path.exists(config.ara.vision_model_path) and str(config.ara.vision_model_path).endswith(".dvm"):
                    vision_path = Path(config.ara.vision_model_path)
                else:
                    print("Warn: incorrect vision model dvm file path provided in config : ", config.ara.vision_model_path)
                    print("Warn: vision_model_path should is a path to *.dvm file")
            else:
                print("Warn: 'ara' is not present in config object")
        
        if vision_path == "":
            raise ValueError("Failed to find vision model dvm path")
        
        print("Info: Found vision dvm_file, ", vision_path)
        return vision_path.resolve()

    @classmethod
    def _load_vision_model(cls, model_path: str, session, endpoint):
        """Load vision model from file."""
        ret, model = session.load_model_from_file(endpoint, model_path)

        if (ret != dvapi.dv_status_code.DV_SUCCESS):
            logger.error("Could not load vision model")

        return model

    def _load_quantization_constants(self):
        """Load quantization constants if available."""
        # This will be implemented by subclasses if needed
        pass

    def _load_embedding_table1(self):
        """Load the embedding table for token lookups."""
        # This will be implemented by subclasses if needed
        pass

    def _get_num_image_tokens(self, pixel_values):
        """Get the number of image tokens for the given pixel values."""
        # This will be implemented by subclasses
        raise NotImplementedError

    def process(
        self, image, conversation: list, new_image: bool = True, **kwargs
    ):
        """
        Process image and conversation for inference.

        Args:
            image: PIL Image to process
            conversation: Conversation turns for chat template
            new_image: Whether this is a new image
            **kwargs: Additional processing arguments
        """
        # This will be implemented by subclasses
        raise NotImplementedError

    def encode(self):
        """Encode the processed inputs."""
        # This will be implemented by subclasses
        raise NotImplementedError

    def _get_image_features(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """
        Extract image features using the vision model.

        Args:
            pixel_values: Image pixel values

        Returns:
            Image features tensor
        """
        # This will be implemented by subclasses
        raise NotImplementedError

    def _merge_input_image_embeds(
        self, image_features: torch.Tensor, inputs_embeds: torch.Tensor
    ) -> torch.Tensor:
        """
        Merge image features with input embeddings.

        Args:
            image_features: Image features tensor
            inputs_embeds: Input embeddings tensor

        Returns:
            Merged embeddings tensor
        """
        # This will be implemented by subclasses
        raise NotImplementedError

    def get_embeddings(self, ids: torch.LongTensor) -> torch.Tensor:
        """Get embeddings for token IDs."""
        # This will be implemented by subclasses
        raise NotImplementedError

    def forward(
        self,
        input_ids: np.ndarray,
        output_ids: np.ndarray,
        active_tokens: int,
        valid_tokens: int,
        infer_type,
        tokens_to_skip: int = 0,
        **kwargs,
    ) -> tuple[dv_status_code, Optional[ModelOutput], any]:
        """
        VLM-specific forward method that processes logits.
        Overrides the generic base class method to handle logits processing.
        """
        # Call the parent's forward method to get the raw inference
        status, inf_req, infer_time = super().forward(
            input_ids=input_ids,
            output_ids=output_ids,
            active_tokens=active_tokens,
            valid_tokens=valid_tokens,
            infer_type=infer_type,
            tokens_to_skip=tokens_to_skip,
            **kwargs
        )
        
        if status == dv_status_code.DV_SUCCESS:
            # VLM-specific: Process logits from output array
            vocab_size =  self.model._model.llm_params.contents.vocab_size
            logits = output_ids[:vocab_size]  
            logits_reshaped = logits.reshape(1, 1, -1)      
            return status, ModelOutput(logits=torch.from_numpy(logits_reshaped.astype(np.float32))), infer_time
        else:
            return status, inf_req, infer_time

    def _generate_first_token(
        self,
        input_array: np.ndarray,
        output_array: np.ndarray,
        num_valid_tokens: int,
        next_token_index: int,
        generation_config: Optional[GenerationConfig] = None,
        **kwargs,
    ) -> dv_status_code:
        """
        Generates the first token using prompt processing.
        VLM-specific implementation with tokens_to_skip calculation.

        Args:
            input_array (np.ndarray): Input array.
            output_array (np.ndarray): Output array.
            num_tokens (int): Number of tokens in the prompt.

        Returns:
            dv_status_code: Status code of the inference.
        """
        
        # VLM-specific tokens_to_skip calculation
        # This should be overridden by specific VLM implementations
        tokens_to_skip = kwargs.pop('tokens_to_skip', 0)
        
        status, inf_req_obj, infer_time = self.forward(
            input_array,
            output_array,
            infer_type=dvapi.dv_infer_type.DV_INFER_TYPE_LLM_PROMPT_PROCESSING,
            active_tokens=next_token_index,
            valid_tokens=num_valid_tokens,
            tokens_to_skip=tokens_to_skip
        )

        return status, inf_req_obj, infer_time


    def generate(
        self,
        inputs: Optional[torch.Tensor] = None,
        generation_config: Optional[AraGenerationConfig] = None,
        input_ids: Optional[Union[torch.Tensor, list]] = None,
        streamer: Optional[BaseStreamer] = None,
        pixel_values_videos = None,
        **kwargs
    ):
        """
        Generate text based on video and/or text input using custom generation loop.

        Args:
            inputs (Optional[torch.Tensor]): Input tensor.
            generation_config (Optional[AraGenerationConfig]): Generation configuration.
            input_ids (Optional[Union[torch.Tensor, list]]): Input IDs.
            streamer (Optional[BaseStreamer]): Streamer for output tokens.
            pixel_values_videos: Video pixel values
            **kwargs: Additional generation arguments

        Returns:
            torch.Tensor: Generated sequences including input tokens, shape (batch_size, sequence_length)
        """
        if input_ids is not None:
            inputs = input_ids
        elif inputs is not None:
            input_ids = inputs
        else:
            raise ValueError("Either inputs or input_ids must be provided")

        # Validate inputs
        if input_ids is None:
            raise ValueError("input_ids must be provided")

        # Update generation config with user parameters BEFORE setting up processors
        generation_config, _ = self._prepare_generation_config(
            generation_config, **kwargs
        )
        self._update_llm_params(generation_config)
        self._ensure_generation_operators(generation_config)

        start_time = perf_counter()

        # VLM-specific preprocessing
        if isinstance(input_ids, list):
            input_ids = torch.tensor(input_ids, dtype=torch.long)
        elif isinstance(input_ids, np.ndarray):
            input_ids = torch.from_numpy(input_ids).long()

        numpy_inputs = input_ids.detach().cpu().numpy().astype(np.int64)
        self._num_input_tokens = numpy_inputs
        num_max_tokens = self.model._model.llm_params.contents.max_num_tokens
        eos_token_ls = (
            generation_config.eos_token_id
            if isinstance(generation_config.eos_token_id, list)
            else [generation_config.eos_token_id]
        )
        input_embeds = self.embedding(input_ids)
        video_features = self.vision_inference(pixel_values_videos)
        input_embeds = self.merge_multi_modal_features(input_ids, video_features, input_embeds)
        prepared_inputs = self.prepare_inputs_for_generation(input_embeds, generation_config)
        self.input_token_ids = numpy_inputs.flatten().astype(np.int64).copy()

        # Initialize generation variables
        input_array = prepared_inputs["input_array"]
        output_array = prepared_inputs["output_array"]

        generated_list = []
        num_tokens = numpy_inputs.size
        next_token_index = num_tokens
        active_tokens = num_tokens
        num_valid_tokens = num_tokens

        self._update_llm_params(generation_config)
        # Measure Time to First Token (TTFT)

        # First token generation using parent class method
        status,_ , self._ttft = self._generate_first_token(
            input_array, output_array, active_tokens, num_valid_tokens
        )

        self._subsequent_start = time.time()

        if status != dv_status_code.DV_SUCCESS:
            raise DvApiException("Failed to generate first token", f"{dvapi.dv_stringify_status_code(status)}")

        # Generate first token using _extract_next_tokens
        input_ids_torch = torch.from_numpy(self.input_token_ids).long().unsqueeze(0)
        next_tokens = self._extract_next_tokens(
            output_array, 
            self.input_token_ids, 
            generation_config, 
            num_valid_tokens=1,
            is_first_token=True
        )
        
        # Apply unfinished sequences logic
        unfinished_sequences = np.ones(1, dtype=np.float32)
        next_tokens = (
            next_tokens * unfinished_sequences
            + generation_config.pad_token_id * (1 - unfinished_sequences)
        )
        # Update input token IDs for next iteration
        next_tokens = next_tokens.astype(np.int64)

        self.input_token_ids = np.concatenate([
            self.input_token_ids.astype(np.int64),
            next_tokens.flatten().astype(np.int64)
        ])
        generated_list.append(next_tokens[0])
        
        if streamer is not None:
            streamer.put(next_tokens)

        while True:
            if (
                len(generated_list) + numpy_inputs.size >= num_max_tokens
                or any(token in eos_token_ls for token in next_tokens)
            ):
                if streamer is not None:
                    streamer.end()
                break
            next_tokens_tensor = torch.from_numpy(next_tokens[:, None]).long()
            new_token_embeds = self.embedding(next_tokens_tensor)
            single_token_embeds = new_token_embeds.to(torch.float32).detach().cpu().numpy()
            embedding, embedding_scales = quantize(torch.from_numpy(single_token_embeds))
            token_ids = np.ones((4), dtype=np.int8)
            input_array = np.concatenate((token_ids, embedding, embedding_scales))

            status, model_output, infer_time = self.forward(
                input_ids=input_array,
                output_ids=output_array,
                active_tokens=1,
                valid_tokens=1,
                infer_type=4,
                tokens_to_skip=0,
            )

            self._token_generation_time += infer_time

            if status != dv_status_code.DV_SUCCESS:
                raise DvApiException("Next token generation failed", f"{dvapi.dv_stringify_status_code(status)}")

            # Extract next tokens using _extract_next_tokens
            next_tokens = self._extract_next_tokens(
                output_array, 
                self.input_token_ids, 
                generation_config, 
                num_valid_tokens=1,
                is_first_token=False
            )

            self.input_token_ids = np.concatenate([self.input_token_ids, next_tokens.flatten()])
            generated_list.append(next_tokens[0])
            
            if streamer is not None:
                streamer.put(next_tokens)

        generated_list = torch.tensor(generated_list, dtype=torch.int32)

        # Plus one for EOS token
        self._generated_tokens_count = len(generated_list)+1

        return generated_list
