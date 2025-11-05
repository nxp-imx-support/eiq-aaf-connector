# Copyright (c) 2025, Kinara, Inc. All rights reserved.

import logging
from abc import ABC
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import time
import os

import numpy as np
from .utils.logger import get_logger
import torch as t
import ctypes as c

from transformers import AutoConfig, AutoModel
from transformers.generation import GenerationMixin

from .api import dvapi
from .api.dvapi import DVEndpoint, DVModel, DVSession, dv_status_code
from .api.exceptions import DvApiException
from .configuration_utils import AraConfig, AraPretrainedConfig, InterfaceType
from .generation.configuration_utils import AraGenerationConfig
from .utils.utils import QEmbedding
import logging

logger = get_logger(__name__)
logging.basicConfig(level=logging.DEBUG)

np.set_printoptions(threshold=5000)


class PreTrainedModel(ABC):
    """
    Abstract base class for all pre-trained models in the Ara framework.
    Used for compatibility with HuggingFace pipelines.
    """
    pass


class AraModel(PreTrainedModel):
    """
    Base class for all Ara models.

    This class provides the core logic for session and endpoint management,
    and utility functions for inference and generation. It is designed to be extended
    by specific model implementations (e.g., AraModelForCausalLM).
    """

    model_type = "ara_model"
    auto_model_class = AutoModel
    config_class = AutoConfig

    def __init__(
        self,
        session: DVSession,
        model: DVModel,
        endpoint: dvapi.dv_endpoint,
        model_path: Union[Path, str],
        config: "AraPretrainedConfig",
        preprocessors: Optional[List] = None,
    ):
        """
        Initialize the AraModel.

        Args:
            session (DVSession): The DVSession object for model execution.
            model (DVModel): The loaded DVModel object.
            endpoint (dvapi.dv_endpoint): The endpoint for inference.
            model_path (Union[Path, str]): Path to the model file.
            config (AraPretrainedConfig): Model configuration.
            preprocessors (Optional[List]): List of preprocessors to apply.
        """
        super().__init__()
        self.config = config
        self.session = session
        self.model = model
        self.endpoint = endpoint
        self.preprocessors = preprocessors

        self.num_outputs = model.num_outputs
        self.num_inputs = model.num_inputs

        self.model_path = (
            Path(model_path) if isinstance(model_path, str) else model_path
        )
        self.model_name = self.model_path.name
        self.embedding: QEmbedding = None
        self.embedding_scales: QEmbedding = None
        self.device = "cpu"

    def __call__(self, *args, **kwargs):
        self.forward(*args, **kwargs)

    def __del__(self):
        assert self.session is not None
        assert self.model is not None
        if self.model is not None:
            self.model.__del__()
        if self.session is not None:
            self.session.__del__()

    def forward(
        self,
        input_ids: np.ndarray,
        output_ids: np.ndarray,
        active_tokens: int,
        valid_tokens: int,
        infer_type,
        **kwargs,
    ) -> tuple[dv_status_code, Optional[c.POINTER(dvapi.dv_infer_request)], any]:
        endpoint = self.endpoint

        # client lib works with int32
        # input_ids = input_ids.astype(np.int32)
        # output_ids = output_ids.astype(np.int32)

        input_tensors = [dvapi.DVTensor(input_ids, params=None)]
        output_tensors = [dvapi.DVTensor(output_ids, params=None)]

        infer_options: dvapi.DVInferOptions = dvapi.DVInferOptions.dv_infer_options(
            enable_stats=True,
            infer_type=infer_type,
            active_tokens=active_tokens,
            valid_tokens=valid_tokens,
            tokens_to_skip=0,
        )

        start_time = time.time()
        status, inf_req = self.model.infer_sync_with_options(
            input_tensors=input_tensors,
            output_tensors=output_tensors,
            endpoint=endpoint._endpoint,
            timeout_ms=20000,
            infer_options=infer_options,
        )
        infer_time = time.time() - start_time
        return status, inf_req, infer_time

    @classmethod
    def from_pretrained(
        cls,
        *args,
        **kwargs,
    ) -> "AraModel":
        raise NotImplementedError

    def _prepare_output_buffer(self, model, output_shape: Tuple[int], output_name: str):
        raise NotImplementedError

    def _output_shape_inference(
        self, axis_name: Union[str, int], dimensions: Dict[str, int]
    ) -> Union[str, int]:
        raise NotImplementedError

    def can_generate(self) -> bool:
        """
        Returns whether this model can generate sequences with `.generate()`.
        """
        return isinstance(self, GenerationMixin)

    @classmethod
    def _load_model(
        cls,
        model_path: Union[str, Path],
        config: AraConfig,
        session: DVSession,
        endpoint: dvapi.dv_endpoint,
    ) -> DVModel:
        """
        Loads a model from file using the provided session and endpoint.

        Args:
            model_path (Union[str, Path]): Path to the model file.
            config (AraConfig): Model configuration.
            session (DVSession): DVSession object.
            endpoint (dvapi.dv_endpoint): Endpoint for inference.

        Returns:
            DVModel: Loaded model object.

        Raises:
            DvApiException: If model loading fails.
        """
        if isinstance(model_path, Path):
            model_path = str(model_path)

        ret, model = session.load_model_from_file(endpoint, model_path)
        if ret != dvapi.dv_status_code.DV_SUCCESS:
            raise DvApiException(
                f"Could not load model: {dvapi.dv_stringify_status_code(ret)}"
            )

        assert model is not None
        return model

    @classmethod
    def load_model(
        cls,
        path: Union[str, Path],
        config: AraConfig,
    ) -> tuple[DVSession, DVEndpoint, DVModel]:
        """
        Instantiates an Ara inference session and loads a model using a .dvm file.

        Args:
            path (Union[str, Path]): Path to the model file.
            config (AraConfig): Model configuration.

        Returns:
            tuple[DVSession, DVEndpoint, DVModel]: The session, endpoint, and loaded model.

        Raises:
            ValueError: If the interface type is unsupported.
            DvApiException: If session or endpoint creation fails.
        """
        #TODO: Add code for creating session with named_pipe here.
        if config.interface_type == InterfaceType.SOCKET:
            ret, session = DVSession.create_via_unix_socket(
                config.interface_socket_file
            )
        elif config.interface_type == InterfaceType.IPV4:
            ip = config.interface_ip_address
            port = config.interface_port
            ret, session = DVSession.create_via_tcp_ipv4_socket(ip, port)
        else:
            raise ValueError(f"Unsupported interface type: {config.interface_type}")

        if ret != dvapi.dv_status_code.DV_SUCCESS:
            logging.error("could not establish session")
            raise DvApiException(
                f"Could not create session: {dvapi.dv_stringify_status_code(ret)}"
            )

        assert session is not None

        # get endpoint list
        ret, eplist = session.get_endpoint_list()

        if ret != dv_status_code.DV_SUCCESS:
            logging.error("could not get eplist")
            raise DvApiException(
                f"Could not load endpoints: {dvapi.dv_stringify_status_code(ret)}"
            )

        assert eplist is not None
        endpoint = eplist[0]

        model = cls._load_model(path, session, endpoint)

        return session, endpoint, model

    def to(self, device):
        """
        Workaround to bypass setting model device in pipeline
        """
        return self

    @classmethod
    def _load_embedding_table(cls, dvm_path: Union[str, Path], model: DVModel):
        """Load embedding table from DVM file using file-based approach (counterpart to C++ code)"""
        # Get the DVM file path from config
        if not dvm_path:
            raise RuntimeError("DVM file path not found in config")
        
        # Get LLM parameters from the loaded DVAPI model (we need this for the correct values)
        if not model._model.llm_params:
            raise RuntimeError("No LLM parameters found in loaded model")

        llm_params_obj = model._model.llm_params.contents
        llm_params = {
            'vocab_size': llm_params_obj.vocab_size,
            'embedding_size': llm_params_obj.embedding_size,
            'embedding_lookup_addr': llm_params_obj.embedding_lookup_addr,
            'embedding_lookup_scale_addr': getattr(llm_params_obj, 'embedding_lookup_scale_addr', 0),
            'input_precision': getattr(llm_params_obj, 'input_precision', 1)
        }
        
        # Create embedding table
        # cls.embedding = t.nn.Embedding(
        #     llm_params['vocab_size'], llm_params['embedding_size']
        # )

        # Load embedding data from DVM file (counterpart to C++ load_embedding_lookup_from_model_dvm)
        cls._load_embedding_lookup_from_model_dvm(dvm_path, llm_params)

    @classmethod
    def _load_embedding_lookup_from_model_dvm(cls, dvm_path, llm_params):
        """Load embedding lookup from model DVM file (counterpart to C++ function)"""
        import numpy as np
        import os
        
        # Convert device memory address to file offset by subtracting DVM_DDR_BASE_ADDR
        # This matches the C++ code: embedding_lookup_addr = llm_params->embedding_lookup_addr - AraCore::DVM_DDR_BASE_ADDR
        DVM_DDR_BASE_ADDR = 0x90000000
        embedding_lookup_addr = llm_params['embedding_lookup_addr'] - DVM_DDR_BASE_ADDR
        scale_lookup_addr = llm_params['embedding_lookup_scale_addr'] - DVM_DDR_BASE_ADDR
        
        # Calculate table size: vocab_size * embedding_size * bytes_per_element
        # input_precision is in bits, so divide by 8 to get bytes per element
        bytes_per_element = llm_params.get('input_precision', 8) // 8
        table_size_bytes = llm_params['vocab_size'] * llm_params['embedding_size'] * bytes_per_element
        
        # Calculate scales size: (vocab_size * embedding_size) / 64
        # Scales are one int8 value per group of 64 elements
        scale_size_bytes = (llm_params['vocab_size'] * llm_params['embedding_size']) // 64
        
        print(f"Loading embedding table: addr={embedding_lookup_addr}, size={table_size_bytes}")
        print(f"Loading embedding scales: addr={scale_lookup_addr}, size={scale_size_bytes}")
        print(f"LLM params: vocab_size={llm_params['vocab_size']}, embedding_size={llm_params['embedding_size']}, input_precision={llm_params.get('input_precision', 8)}")
        print(f"Raw LLM params: embedding_lookup_addr={llm_params['embedding_lookup_addr']}, embedding_lookup_scale_addr={llm_params['embedding_lookup_scale_addr']}")
        
        # Check file size 
        file_size = os.path.getsize(dvm_path)
        print(f"DVM file size: {file_size} bytes")
        print(f"Requested table offset: {embedding_lookup_addr}, size: {table_size_bytes}")
        print(f"Requested scales offset: {scale_lookup_addr}, size: {scale_size_bytes}")
        
        # Load embedding table from file
        table_raw = cls._load_from_file_with_offset_size(dvm_path, embedding_lookup_addr, table_size_bytes)
        if table_raw is None:
            raise RuntimeError("Failed to read embedding data from DVM file")
        
        # Load embedding scales from file
        scales_raw = cls._load_from_file_with_offset_size(dvm_path, scale_lookup_addr, scale_size_bytes)
        if scales_raw is None:
            raise RuntimeError("Failed to read embedding scales from DVM file")
        
        # Keep raw quantized table and scales for get_embeddings
        embedding_lookup_quantized = t.frombuffer(table_raw.copy(), dtype=t.int8)
        embedding_lookup_scales = t.frombuffer(scales_raw.copy(), dtype=t.int8)

        # Convert quantized embedding lookup to torch tensor and reshape
        embedding_data = embedding_lookup_quantized.reshape(
            llm_params['vocab_size'], llm_params['embedding_size']
        )
        embedding_scales_data = embedding_lookup_scales.reshape(
            llm_params['vocab_size'], llm_params['embedding_size'] // 64
        )

        cls.embedding = QEmbedding(
            embedding_data
        )

        cls.embedding_scales = QEmbedding(
            embedding_scales_data
        )

        

    @classmethod
    def _load_from_file_with_offset_size(cls, file_path, offset, read_size):
        """Load from file with offset and size (counterpart to C++ function)"""
        
        # Open file in binary mode
        try:
            with open(file_path, 'rb') as in_file:
                # Get file size
                in_file.seek(0, os.SEEK_END)
                file_size = in_file.tell()
                
                # Handle read_size = -1 (read entire file)
                if read_size == -1:
                    read_size = file_size
                
                # Check bounds
                if file_size < offset + read_size:
                    logger.error(f"Error: Provided file {file_path} doesn't have embedding lookup of size {read_size} from position {offset}")
                    return None
                
                # Seek to offset
                in_file.seek(offset, os.SEEK_SET)
                
                # Read data
                buffer = bytearray(in_file.read(read_size))
                
                return buffer
                
        except Exception as e:
            logger.error(f"Error reading file {file_path}: {e}")
            return None
    
    def get_max_length(self):
        max_length = 0
        try:
            # Check if model exists and is not None
            if not (hasattr(self, 'model') and self.model is not None):
                logger.error("Model is not loaded!")
                return max_length

            # Check if _model exists
            if not hasattr(self.model, '_model') or self.model._model is None:
                logger.error("Model._model is not available!")
                return max_length

            # Check if llm_params exists
            if not hasattr(self.model._model, 'llm_params') or self.model._model.llm_params is None:
                logger.error("Model._model.llm_params is not available!")
                return max_length

            # Check if contents exists
            if not hasattr(self.model._model.llm_params, 'contents') or self.model._model.llm_params.contents is None:
                logger.error("Model._model.llm_params.contents is not available!")
                return max_length
 
            # Finally check for max_num_tokens
            if hasattr(self.model._model.llm_params.contents, 'max_num_tokens'):
                max_length = self.model._model.llm_params.contents.max_num_tokens
            else:
                logger.error("llm_params.contents doesn't have max_num_tokens!")

        except Exception as e:
            logger.error(f"Failed to get max_length: {e}")
  
        return max_length
