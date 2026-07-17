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

import json
from typing import cast, override

from optimum.ara import AraGenerationConfig, AraModelForCausalLM

from ..config.LoggerConfig import get_logger
from ..models.function_schema_models import FunctionSchemaCollection
from ..models.models import ChatRequest, TextContentPart
from .Llm import Llm, ShapedTensor

logger = get_logger(__name__)


class HfLlm(Llm):
    @override
    def load_model(self) -> None:
        """Load the HuggingFace model and set up generation config."""
        try:
            self.model = AraModelForCausalLM.from_pretrained(self.model_path, device_map=self.ara_endpoint)
            self.generation_config = AraGenerationConfig.from_pretrained(self.model_path)
            # self.llmParams = self.get_default_params("sampling")
            # self._update_generation_config()
            self._ready = True
            self.supports_semantic_cache = True
            logger.info(f"Model {self._name} loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load model {self._name}: {e}")
            raise

    @override
    def pre_parse_request(self, request: ChatRequest) -> ChatRequest:
        """Pre-parse messages. Squash part-based content into text.
        and ignore unsupported content types.
        """
        request = super().pre_parse_request(request)

        parsed_messages = []
        for msg in request.messages:
            if isinstance(msg.content, str):
                parsed_messages.append(msg)
            elif isinstance(msg.content, list):
                # Handle content blocks (text, image, etc.)
                text_content = ""
                for part in msg.content:
                    if isinstance(part, TextContentPart):
                        text_content += part.text + "\n"
                    else:
                        logger.warning(f"Unsupported content type in message: {part.type}")
                if text_content:
                    msg.content = text_content
                    parsed_messages.append(msg)
            else:
                parsed_messages.append(msg)
        request.messages = parsed_messages

        return request

    def chat_template_size(self) -> int:
        return cast(
            ShapedTensor,
            self.tokenizer.apply_chat_template(
                conversation=[{"role": "user", "content": ""}],
                add_generation_prompt=True,
                tokenize=True,
                return_tensors="pt",
                return_dict=False,
            ),
        ).shape[1]

    @override
    def prepare_input(self, request: ChatRequest) -> tuple:
        """
        Prepare prompt and truncate messages to fit within model's context limit.

        Args:
            request (ChatRequest): The chat request to prepare

        Returns:
            tuple: (inputs dict, tools_schema str or None) ready for generation
        """
        request = self.pre_parse_request(request)

        # Convert tools to OpenAI format if present
        tools_json = None
        tools_schema = None
        if request.tools:
            tools_json = (
                json.loads(request.tools) if isinstance(request.tools, str) else request.tools
            )
            function_collection = FunctionSchemaCollection.from_openai_format(tools_json)
            tools_schema = function_collection.to_json_schema()

        # Apply chat template
        prompt = self.tokenizer.apply_chat_template(
            conversation=[msg.model_dump(exclude_none=True) for msg in request.messages],
            tokenize=False,
            add_generation_prompt=True,
            tools=[tool.model_dump() for tool in request.tools] if request.tools else []
        )

        # Print full prompt with template applied for debugging
        logger.debug(prompt)

        # Tokenize and check length
        inputs = self.tokenizer(prompt, return_tensors="pt")
        truncated = False

        while inputs["input_ids"].shape[1] > self.max_prompt_size:
            truncated = False
            if request.messages:
                # Preserve system message if it exists
                if request.messages[0].role == "system":
                    if len(request.messages) > 2:
                        request.messages.pop(1)
                        truncated = True
                elif len(request.messages) > 1:
                    request.messages.pop(0)
                    truncated = True

                # Re-apply chat template with truncated messages
                # FIXME: This should work with tokenize=True
                prompt = self.tokenizer.apply_chat_template(
                    conversation=[msg.model_dump(exclude_none=True) for msg in request.messages],
                    tokenize=False,
                    add_generation_prompt=True,
                    tools=[tool.model_dump() for tool in request.tools] if request.tools else [],
                )
                inputs = self.tokenizer(prompt, return_tensors="pt")

            if not truncated:
                raise ValueError("Prompt cannot fit in context window")

        if truncated:
            logger.warning("Prompt truncated to fit context window")

        return inputs, tools_schema
