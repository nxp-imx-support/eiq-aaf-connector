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

import base64
import json
import os
import tempfile
import platform
import requests
from typing import override, cast
import time
import re
from urllib.parse import urlparse

from fastapi import HTTPException, status
from optimum.ara import (
    AraGenerationConfig,
    AraQwen2_5_ImageForConditionalGeneration,
    AraQwen2_5_VLForConditionalGeneration,
    QwenVLProcessor,
    AraQwen2_5MultiModalConfig,
    AraQwen2_5_MultiModalForConditionalGeneration
)
from PIL import Image
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor

from ..config.LoggerConfig import get_logger
from ..models.function_schema_models import FunctionSchemaCollection
from ..models.models import (
    ChatRequest,
    ImageContentPart,
    TextContentPart,
    VideoContentPart,
)
from .Llm import Llm, ShapedTensor
from ..model_utils.video_processing import execute_gst_pipeline

logger = get_logger(__name__)


class QwenVL(Llm):
    # Constants for media download and processing
    # 100 MB for single file
    MAX_DOWNLOAD_BYTES = 100 * 1024 * 1024
    # timeout for establishing the connection or reading data (seconds)
    CONNECT_TIMEOUT = 30
    # Timeout for whole download operation (seconds)
    TOTAL_TIMEOUT = 300            

    @override
    def set_tool_parser(self, tool_calling: str):
        parser = super().set_tool_parser(tool_calling)
        if parser is not None:
            logger.warning(
                f"Tool calling is not supported for model {self._name}. Set 'tool_calling' to 'no' to supress this warning."
            )

        self.tool_parser = None

    @override
    def load_model(self) -> None:
        """Load the HuggingFace model and set up generation config."""
        try:
            # Load the multimodal model config explicitly and pass it to
            # from_pretrained. If config= is omitted, HF auto-resolves the
            # config to AraQwen2_5VLConfig, which does not define
            # sys_pad_token_id and breaks the multimodal generate path.
            if self.model_type in ("qwen_vl_video", "qwen_vl_image", "qwen_vl_multimodal"):
                model_config = AraQwen2_5MultiModalConfig.from_pretrained(
                    f"{self.model_path}/config.json"
                )
                self.model = AraQwen2_5_MultiModalForConditionalGeneration.from_pretrained(
                    self.model_path,
                    config=model_config,
                    device_map=self.ara_endpoint,
                )

            if self.model_path:
                self.processor = QwenVLProcessor(model_id=self.model_path)
            else:
                logger.warning("No model_path provided, defaulting to whichever vision model the class inits itself with")
                self.processor = QwenVLProcessor()

            self.ImageProcessor = AutoProcessor.from_pretrained(self.model_path)
            self.VisionProcessor = process_vision_info

            # Generation (sampling) config is distinct from the model config.
            self.generation_config = AraGenerationConfig.from_pretrained(self.model_path)
            self._ready = True
            logger.info(f"Model {self._name} loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load model {self._name}: {e}")
            raise HTTPException(
                detail="Error loading requested model",
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY
            ) from e

    def preprocess_video(self, input_path: str) -> str:
        """Convert any video to 8 seconds, 2 FPS, 336x336 using GStreamer VPU"""

        # Use a fixed path so the GStreamer output is not removed after inference
        preprocessed_video_path = "/tmp/gst_preprocessed.mp4"
        platform_name = platform.node()

        pipeline = [
            'gst-launch-1.0', '-e',
            'filesrc', f'location={input_path}', '!',
            'parsebin', '!',
        ]

        # Platform-specific decoder and encoder
        decoder = None
        encoder = None
        encoder_params = None

        # opencv_fallback now available both for  hw and non-hw accelerated paths
        from ..model_utils.video_processing import opencv_fallback

        if "imx95" in platform_name:
            decoder = 'v4l2h264dec'
            encoder = 'v4l2h264enc'
            # h264_i_frame_period=1 forces all-I-frames (GOP=1) so the encoder
            # holds no reference frames internally and flushes exactly the frames
            # it received from identity eos-after=16, preventing extra frames on EOS.
            encoder_params = ['extra-controls=encode,video_bitrate=2000000,h264_i_frame_period=1']
        elif "imx8mp" in platform_name:
            decoder = 'vpudec'
            encoder = 'vpuenc_h264'
            # gop-size=1 forces all-I-frames for the same reason as above.
            encoder_params = ['bitrate=2000000', 'gop-size=1']
        else:
            # Use OpenCV fallback
            return opencv_fallback(input_path, preprocessed_video_path)


        # Build GStreamer pipeline.
        # identity eos-after=17 is placed after h264parse so the frame count is
        # applied to the encoded bitstream. h264parse emits one codec_data (SPS/PPS)
        # header buffer before the first real video frame, which identity counts as
        # the first buffer. Setting eos-after=17 therefore passes exactly 16 real
        # video frames into mp4mux. Placing the limit here (post-encoder) avoids the
        # encoder DPB drain problem that occurs when eos-after is set pre-encoder,
        # eliminating the need for a separate trimming pass.
        pipeline = [
            'gst-launch-1.0', '-e',
            'filesrc', f'location={input_path}', '!',
            'parsebin', '!',
            decoder, '!',
            'imxvideoconvert_g2d', '!',
            'video/x-raw,width=336,height=336', '!',
            'videorate', '!',
            'video/x-raw,framerate=2/1', '!',
            encoder, *encoder_params, '!',
            'h264parse', '!',

            'identity', 'eos-after=17', '!',
            'mp4mux', '!',
            'filesink', f'location={preprocessed_video_path}'
        ]

        # Execute GStreamer pipeline; fall back to OpenCV result on failure.
        try:
            preprocessed_video_path = execute_gst_pipeline(pipeline, platform_name, preprocessed_video_path)
            logger.info(f"GStreamer preprocessed video saved to: {preprocessed_video_path}")
        except Exception as e:
            logger.warning(f"GStreamer pipeline failed unexpectedly, falling back to OpenCV: {e}")
            preprocessed_video_path = opencv_fallback(input_path, preprocessed_video_path)
        return preprocessed_video_path

    def preprocess_image(self, input_path: str) -> str:
        """Resize image to 336x336 and save to temporary file"""
        try:
            logger.info(f"Processing image: {input_path}")
            img = Image.open(input_path)
            img = img.resize((336, 336))

            with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp_file:
                preprocessed_image_path = tmp_file.name
                img.save(preprocessed_image_path, format='JPEG')

            self.temp_files.append(preprocessed_image_path)
            return preprocessed_image_path
        except Exception as e:
            logger.error(f"Failed to preprocess image: {e}")
            raise HTTPException(
                detail="Image content is required for QwenVL Image model",
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY
            ) from e

    def _cleanup_temp_files(self):
        """Clean up all temporary files created during processing"""
        for temp_file in self.temp_files:
            try:
                if os.path.exists(temp_file):
                    os.unlink(temp_file)
                    logger.debug(f"Cleaned up temporary file: {temp_file}")
            except Exception as e:
                logger.warning(f"Failed to clean up temporary file {temp_file}: {e}")
                raise HTTPException(
                    detail="Error trying to delete temp files",
                    status_code=status.HTTP_404_NOT_FOUND
                ) from e
        self.temp_files.clear()


    def download_http_url(self, url: str) -> str:
        """Stream a media file from an HTTP/HTTPS URL into a unique temp file."""
        # Only take the extension from the URL (GStreamer/PIL may rely on it);
        # the filename itself is not used
        ext = os.path.splitext(os.path.basename(urlparse(url).path))[1].lower()
        suffix = ext if re.fullmatch(r"\.[a-z0-9]{1,10}", ext) else ""

        tmp_path = None
        try:
            with requests.get(url, stream=True, timeout=self.CONNECT_TIMEOUT) as resp:
                resp.raise_for_status()

                # Validate Content-Type before writing anything to disk
                content_type = resp.headers.get("Content-Type", "").split(";")[0].strip().lower()
                if not content_type.startswith(("image/", "video/")):
                    raise HTTPException(
                        status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                        detail=f"Unsupported content type '{content_type}' from URL: {url}",
                    )

                # Reject early if Content-Length already exceeds the limit
                content_length = resp.headers.get("Content-Length")
                if (content_length and content_length.isdigit()
                        and int(content_length) > self.MAX_DOWNLOAD_BYTES):
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=f"File too large (> {self.MAX_DOWNLOAD_BYTES} bytes): {url}",
                    )

                # Stream into a unique temp file,
                # enforcing both the byte limit and the total time limit
                deadline = time.monotonic() + self.TOTAL_TIMEOUT
                deadline_passed = False
                downloaded = 0
                with tempfile.NamedTemporaryFile(prefix="dl_", suffix=suffix, delete=False) as f:
                    tmp_path = f.name
                    logger.info(f"Downloading from URL: {url} -> {tmp_path}")
                    for chunk in resp.iter_content(chunk_size=64*1024):
                        if deadline_passed:
                            raise HTTPException(
                                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                                detail=f"Download exceeded {self.TOTAL_TIMEOUT}s: {url}",
                            )
                        if not chunk:
                            continue
                        downloaded += len(chunk)
                        if downloaded > self.MAX_DOWNLOAD_BYTES:
                            raise HTTPException(
                                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                                detail=f"File too large (> {self.MAX_DOWNLOAD_BYTES} bytes): {url}",
                            )
                        f.write(chunk)

                        # Only mark the deadline here;
                        # if this was the last chunk, the loop ends normally
                        if time.monotonic() > deadline:
                            deadline_passed = True

            self.temp_files.append(tmp_path)
            return tmp_path
        except HTTPException:
            self._safe_remove(tmp_path)
            raise
        except requests.Timeout as e:
            self._safe_remove(tmp_path)
            logger.error(f"Timeout downloading {url}: {e}")
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail=f"Timeout downloading from URL: {url}",
            ) from e
        except requests.RequestException as e:
            self._safe_remove(tmp_path)
            logger.error(f"Failed to download from URL {url}: {e}")
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Failed to download from URL: {url}",
            ) from e
        except Exception as e:
            self._safe_remove(tmp_path)
            logger.error(f"Saving {url} error: {e}")
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Saving {url} error.",
            ) from e


    @staticmethod
    def _safe_remove(path: str | None) -> None:
        if path:
            try:
                os.remove(path)
            except OSError:  # includes FileNotFoundError
                pass


    def decode_data_uri(self, data_uri: str, media_type: str) -> str:
        """Decode data URI and save to temporary file"""
        if ',' not in data_uri:
            logger.error(f"Invalid data URI format: {data_uri}")
            raise ValueError(f"Invalid data URI format for {media_type} content")

        base64_data = data_uri.split(',')[1]
        mime_part = data_uri.split(',')[0]
        mime_type = mime_part.split(':')[1].split(';')[0]

        file_extension = mime_type.split('/')[-1]

        with tempfile.NamedTemporaryFile(suffix=f".{file_extension}", delete=False) as tmp_file:
            file_path = tmp_file.name
            binary_data = base64.b64decode(base64_data)
            tmp_file.write(binary_data)
        self.temp_files.append(file_path)
        return file_path

    @override
    def chat_template_size(self) -> int:
        return cast(
            ShapedTensor,
            self.ImageProcessor.apply_chat_template(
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

        conversation = []
        latest_video = None
        last_image_url = None

        # Scan for video and images in messages
        for message in request.messages:
            if message.role == "user" and isinstance(message.content, list):
                for part in message.content:
                    if isinstance(part, VideoContentPart):
                        latest_video = part.video_url.url
                    elif isinstance(part, ImageContentPart):
                        last_image_url = part.image_url.url
                    elif isinstance(part, TextContentPart):
                        pass

        # Check if we have either video or images
        if (
            not latest_video
            and not last_image_url
            and self.model_type != "qwen_vl_multimodal"
        ):
            logger.error("No video or image content found in user message")
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Video or image content is required for QwenVL model"
            )

        # Check if we are actually processing the correct media type.
        if self.model_type == "qwen_vl_video" and last_image_url:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Video Model only supports Video input."
            )

        if self.model_type == "qwen_vl_image" and latest_video:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Image Model only supports Image input."
            )

        # qwen_vl_multimodal doesn't support mix of video and image
        if latest_video and last_image_url:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Multimodal Model supports either Image or Video input, not both."
            )

        # Build the media content block once: its encoding is independent of
        # the message history, so the vision tokens are measured a single
        # time below and only the text-only history is trimmed.
        media_block = None
        if latest_video:
            if latest_video.startswith("http://") or latest_video.startswith("https://"):
                latest_video = self.download_http_url(latest_video)
            elif latest_video.startswith("data:"):
                # Handle data URI
                if "," not in latest_video:
                    logger.error(f"Invalid data URI format: {latest_video}")
                    raise ValueError("Invalid data URI format for video content")

                base64_data = latest_video.split(",")[1]
                mime_part = latest_video.split(",")[0]
                mime_type = mime_part.split(":")[1].split(";")[0]

                file_extension = mime_type.split("/")[-1]

                with tempfile.NamedTemporaryFile(suffix=f".{file_extension}", delete=False) as tmp_file:
                    video_file_path = tmp_file.name
                    video_binary_data = base64.b64decode(base64_data)
                    tmp_file.write(video_binary_data)

                latest_video = video_file_path

            if not os.path.exists(latest_video):
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="Requested video does not exist.",
                )

            latest_video = self.preprocess_video(latest_video)
            logger.info(f"Latest video for inference: {latest_video}")
            media_block = {
                "type": "video",
                "video": latest_video,
                "fps": self.processor.fps,
                "resized_height": self.processor.resized_height,
                "resized_width": self.processor.resized_width,
            }

        if last_image_url:
            # Only process the last image (multiple images not supported)
            # Handle data URI, HTTP URL, or file path
            if last_image_url.startswith("http://") or last_image_url.startswith("https://"):
                image_path = self.download_http_url(last_image_url)
            elif last_image_url.startswith('data:'):
                image_path = self.decode_data_uri(last_image_url, "image")
            else:
                image_path = last_image_url

            # Verify image exists
            if not os.path.exists(image_path):
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Requested image does not exist: {image_path}"
                )

            # Preprocess the image (resize to 336x336) and reference the file path.
            preprocessed_image = self.preprocess_image(image_path)
            media_block = {
                "type": "image",
                "image": preprocessed_image,
                "resized_height": 336,
                "resized_width": 336,
            }

        def build_conversation(messages):
            conversation = []
            for msg in messages:
                if isinstance(msg.content, str):
                    conversation.append(
                        {
                            "role": msg.role,
                            "content": [{"type": "text", "text": msg.content}],
                        }
                    )
                elif isinstance(msg.content, list):
                    content_list = []
                    for part in msg.content:
                        if isinstance(part, TextContentPart):
                            content_list.append({"type": "text", "text": part.text})
                    conversation.append({"role": msg.role, "content": content_list})
            # The media block always rides on the last conversation turn.
            if media_block is not None:
                conversation[-1]["content"].append(media_block)
            return conversation

        messages = list(request.messages)

        def text_encoding(conversation):
            """Render the conversation and return (text, text token count)."""
            text = self.ImageProcessor.apply_chat_template(
                conversation, tokenize=False, add_generation_prompt=True
            )
            return text, len(self.ImageProcessor.tokenizer.encode(text))

        def input_encoding(conversation, text):
            """Run the vision pipeline and build the model inputs."""
            vision_info = self.VisionProcessor(conversation)
            image_inputs, video_inputs = vision_info[0], vision_info[1]
            return self.ImageProcessor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            )

        # First pass: measure the prompt as-is. The media block rides on the
        # last turn and its token footprint is independent of the history, so
        # if the prompt overflows only text has to give way.
        conversation = build_conversation(messages)
        text, text_tokens = text_encoding(conversation)
        processed_inputs = input_encoding(conversation, text)
        prompt_token_count = processed_inputs["input_ids"].shape[1]

        # Return if the prompt fits within the model's max_prompt_size.
        if prompt_token_count <= self.max_prompt_size:
            self._cleanup_temp_files()
            return processed_inputs, tools_schema

        # The rendered template carries one placeholder token per media
        # (<|image_pad|> / <|video_pad|>) that the processor replaces with
        # the expansion - hence the +1 when splitting the budget.
        vision_tokens = prompt_token_count - text_tokens + 1
        if vision_tokens >= self.max_prompt_size:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=(
                    f"Media input size ({vision_tokens} tokens) "
                    f"exceeds max_prompt_size {self.max_prompt_size}. "
                    f"Please try with smaller image or video."
                ),
            )

        text_budget = self.max_prompt_size - vision_tokens + 1

        # Trim the oldest messages until the text fits within the budget.
        while text_tokens > text_budget:
            logger.warning(
                f"Prompt too large for QwenVL model: {prompt_token_count} tokens > "
                f"max_prompt_size {self.max_prompt_size}. "
                f"Dropping oldest message."
            )
            if len(messages) > 2 and messages[0].role == "system":
                messages.pop(1)
            elif len(messages) > 1 and messages[0].role != "system":
                messages.pop(0)
            else:
                # No more messages to drop, and the prompt is still too large. 
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=(
                        f"Prompt size ({prompt_token_count} tokens) "
                        f"exceeds max_prompt_size {self.max_prompt_size} even after trimming "
                        f"history. Reduce the input text or use smaller media."
                    ),
                )
            conversation = build_conversation(messages)
            text, text_tokens = text_encoding(conversation)
            prompt_token_count = text_tokens + vision_tokens - 1

        processed_inputs = input_encoding(conversation, text)

        self._cleanup_temp_files()

        return processed_inputs, tools_schema
