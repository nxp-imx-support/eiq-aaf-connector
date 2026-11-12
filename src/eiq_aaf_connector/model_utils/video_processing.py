# Copyright 2025 NXP
# 
# Basic Text Prompt-Response loop for llama2 running on Kinara NPU
#

import subprocess
import cv2
from fastapi import HTTPException, status
from ..config.LoggerConfig import get_logger

logger = get_logger(__name__)


def opencv_fallback(
        input_path: str,
        preprocessed_video_path: str,
        resized_dim: int,
        video_frame_count: int = 16,
        fps: float = 2.0,
) -> str:
    """
    Use OpenCV fallback for video preprocessing.
    Extracts video_frame_count evenly spaced frames and creates a video at fps
    with dimensions resized_dim x resized_dim.
    
    Args:
        input_path: Path to input video file
        preprocessed_video_path: Path where preprocessed video will be saved
        resized_dim: Width and height of each output frame in pixels
        video_frame_count: Number of evenly spaced frames to extract (default: 16)
        fps: Output video frame rate, not the sampling rate (default: 2.0)
        
    Returns:
        str: Path to the preprocessed video
        
    Raises:
        HTTPException: If video preprocessing fails
    """
    logger.info("Using OpenCV fallback for video preprocessing")
    try:
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise ValueError("Cannot open video file")

        # Get video_frame_count frames evenly spaced
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames == 0:
            raise ValueError("Video has no frames")

        frame_indices = [int(i * total_frames / video_frame_count) for i in range(video_frame_count)]
        frames = []
        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                frame = cv2.resize(frame, (resized_dim, resized_dim))
                frames.append(frame)
        cap.release()

        if not frames:
            raise ValueError("No frames could be extracted from video")

        # Write new video
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(preprocessed_video_path, fourcc, fps, (resized_dim, resized_dim))
        for frame in frames:
            out.write(frame)
        out.release()

        logger.info(f"Video preprocessed successfully with OpenCV")
        return preprocessed_video_path

    except Exception as e:
        logger.error(f"OpenCV video preprocessing failed: {e}")
        raise HTTPException(
            detail=f"Video preprocessing failed: {str(e)}",
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY
        ) from e


def execute_gst_pipeline(pipeline: list, platform: str, preprocessed_video_path: str) -> str:
    """
    Execute GStreamer pipeline for video preprocessing.
    
    Args:
        pipeline: GStreamer pipeline command as list of strings
        platform: Platform name for logging
        preprocessed_video_path: Path where preprocessed video will be saved
        
    Returns:
        str: Path to the preprocessed video
        
    Raises:
        HTTPException: If GStreamer pipeline execution fails or times out
    """
    try:
        logger.info(f"Preprocessing video with GStreamer pipeline for {platform}")
        result = subprocess.run(
            pipeline,
            capture_output=True,
            text=True,
            timeout=60
        )

        if result.returncode != 0:
            logger.error(f"GStreamer video preprocessing failed: {result.stderr}")
            raise HTTPException(
                detail=f"Video preprocessing failed: {result.stderr}",
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY
            ) from None

        logger.info("Video preprocessed successfully:")
        return preprocessed_video_path

    except subprocess.TimeoutExpired as e:
        logger.error("GStreamer video preprocessing timeout")
        raise HTTPException(
            detail="GStreamer video preprocessing timeout",
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY
        ) from e
    except Exception as e:
        logger.error(f"Video preprocessing failed: {e}")
        raise HTTPException(
            detail="Video preprocessing failed",
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY
        ) from e
