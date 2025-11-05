#!/usr/bin/env python3
"""
QwenVLProcessor for Demo Integration
A copy of the unified processor designed to work with the existing demo structure
"""

import torch
from pathlib import Path
from typing import Dict, List, Union, Optional
from transformers import Qwen2_5_VLProcessor, BatchFeature
from qwen_vl_utils import process_vision_info


class QwenVLProcessor:

    
    def __init__(self, model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct"):
        """
        Initialize the QwenVLProcessor.
        
        Args:
            model_id: HuggingFace model ID for the processor
        """
        self.model_id = model_id
        self.processor = Qwen2_5_VLProcessor.from_pretrained(model_id)
        self.processed_inputs = None
        self.video_path = None
        self.conversation = None
        
        # Processing parameters from demo constants
        self.fps = 2
        self.resized_height = 12 * 28
        self.resized_width = 12 * 28
        self.num_frames = 16
        
        
    def __call__(
        self, 
        video_path: Union[str, Path], 
        prompt: str,
        conversation: Optional[List[Dict]] = None
    ) -> BatchFeature:
        """
        Callable method for processing video and text.
        Main entry point for preprocessing.
        
        Args:
            video_path: Path to the video file
            prompt: Text prompt for the video
            conversation: Optional conversation format
            
        Returns:
            BatchFeature: Processed inputs ready for the model
        """
        return self.process_video_and_text(video_path, prompt, conversation)
        
    def process_video_and_text(
        self, 
        video_path: Union[str, Path], 
        prompt: str,
        conversation: Optional[List[Dict]] = None
    ) -> BatchFeature:
        """
        Main preprocessing method.
        
        Args:
            video_path: Path to the video file
            prompt: Text prompt for the video
            conversation: Optional conversation format
            
        Returns:
            BatchFeature: Processed inputs ready for the model
        """
        self.video_path = Path(video_path)
        
        if conversation is None:
            self.conversation = self._create_conversation(prompt, video_path)
        else:
            self.conversation = conversation
            
        self.processed_inputs = self._process_inputs()

        return self.processed_inputs
    
    def _create_conversation(self, prompt: str, video_path: Union[str, Path] = None) -> List[Dict]:
        """
        Create conversation format.
        
        Args:
            prompt: Text prompt
            video_path: Path to video file (optional, uses self.video_path if not provided)
            
        Returns:
            List[Dict]: Conversation
        """
        video_path_str = str(video_path) if video_path is not None else str(self.video_path) if self.video_path else None
        
        conversation = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "video",
                        "video": video_path_str,
                        "fps": self.fps,
                        "resized_height": self.resized_height,
                        "resized_width": self.resized_width,
                    },
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        
        return conversation
    
    def _process_inputs(self) -> BatchFeature:
        """
        Process video and text inputs.
        
        Returns:
            BatchFeature: Processed inputs
        """

        text = self.processor.apply_chat_template(
            self.conversation, 
            tokenize=False, 
            add_generation_prompt=True
        )
        image_inputs, video_inputs, video_kwargs = process_vision_info(
            self.conversation, 
            return_video_kwargs=True
        )

        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
            **video_kwargs,
        )
            
        return inputs
    
    def get_processed_inputs(self) -> Optional[BatchFeature]:
        """Get the processed inputs if available."""
        return self.processed_inputs
    
    def get_video_features(self) -> Optional[torch.Tensor]:
        """Get video features if available."""
        if self.processed_inputs is None:
            return None
        
        if "pixel_values_videos" in self.processed_inputs:
            return self.processed_inputs["pixel_values_videos"]
        return None
    
    def get_attention_mask(self) -> Optional[torch.Tensor]:
        """Get attention mask if available."""
        if self.processed_inputs is None:
            return None
        
        if "attention_mask" in self.processed_inputs:
            return self.processed_inputs["attention_mask"]
        return None
    
    def get_processing_info(self) -> Dict:
        """Get information about the processing parameters."""
        return {
            "model_id": self.model_id,
            "fps": self.fps,
            "resized_height": self.resized_height,
            "resized_width": self.resized_width,
            "num_frames": self.num_frames,
            "video_path": str(self.video_path) if self.video_path else None,
            "has_processed_inputs": self.processed_inputs is not None,
            "implementation": "demo_integration",
        }
    
    def reset(self):
        """Reset the processor state."""
        self.processed_inputs = None
        self.video_path = None
        self.conversation = None

