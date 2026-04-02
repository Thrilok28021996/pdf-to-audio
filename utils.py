"""
Shared utility functions for PDF-to-Audio conversion.

This module provides common utilities used across the codebase to eliminate
code duplication and ensure consistency.
"""
import os
import platform
import shutil
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch

from config import AudioConfig
from logger_config import get_logger

logger = get_logger(__name__)


def get_device(preferred_device: Optional[str] = None) -> str:
    """
    Select the best available device for audio generation.

    Args:
        preferred_device: Preferred device ('mps', 'cuda', 'cpu') or None for auto-select

    Returns:
        Device string: "mps", "cuda", or "cpu"

    Raises:
        ValueError: If preferred_device is specified but not available
    """
    if preferred_device is not None:
        preferred_device = preferred_device.lower()

        # Validate preferred device is available
        if preferred_device == "mps":
            if not torch.backends.mps.is_available():
                raise ValueError("MPS device requested but not available")
            return "mps"
        elif preferred_device == "cuda":
            if not torch.cuda.is_available():
                raise ValueError("CUDA device requested but not available")
            return "cuda"
        elif preferred_device == "cpu":
            return "cpu"
        else:
            raise ValueError(f"Unknown device: {preferred_device}")

    # Auto-detect best device
    if torch.backends.mps.is_available():
        logger.info("Auto-selected MPS device (Apple Silicon)")
        return "mps"
    elif torch.cuda.is_available():
        logger.info("Auto-selected CUDA device")
        return "cuda"
    else:
        logger.info("Auto-selected CPU device")
        return "cpu"


def normalize_audio(audio_data: np.ndarray, max_value: Optional[int] = None) -> np.ndarray:
    """
    Normalize audio data to int16 format for WAV file output.

    This function handles various audio data types and ensures proper
    normalization without clipping or distortion.

    Args:
        audio_data: Audio data array (any numeric type)
        max_value: Maximum value for normalization (default: from config)

    Returns:
        Normalized audio as int16 array

    Raises:
        ValueError: If audio_data is not a numpy array
    """
    if not isinstance(audio_data, np.ndarray):
        raise ValueError(f"audio_data must be numpy array, got {type(audio_data)}")

    if audio_data.size == 0:
        logger.warning("Empty audio data provided for normalization")
        return np.array([], dtype=np.int16)

    # Already int16, return as-is
    if audio_data.dtype == np.int16:
        return audio_data

    if max_value is None:
        max_value = AudioConfig.MAX_AUDIO_VALUE

    # Normalize to [-1, 1] range first, then scale to int16
    max_val = np.max(np.abs(audio_data))

    if max_val > 0:
        # Normalize and scale to int16 range
        normalized_audio = (audio_data / max_val * max_value).astype(np.int16)
    else:
        # Audio is silent (all zeros), just convert type
        normalized_audio = audio_data.astype(np.int16)
        logger.debug("Normalized silent audio (all zeros)")

    return normalized_audio


def read_text_file(file_path: Path) -> str:
    """
    Read text file with automatic encoding fallback.

    Tries UTF-8 first, then falls back to latin-1 if UTF-8 fails.

    Args:
        file_path: Path to text file

    Returns:
        Contents of the file as string

    Raises:
        FileNotFoundError: If file doesn't exist
        IOError: If file cannot be read
    """
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    if not file_path.is_file():
        raise IOError(f"Path is not a file: {file_path}")

    # Try UTF-8 first
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()
        logger.debug(f"Successfully read {file_path.name} with UTF-8 encoding")
        return text
    except UnicodeDecodeError:
        logger.warning(f"UTF-8 decode failed for {file_path.name}, trying latin-1")
        try:
            with open(file_path, "r", encoding="latin-1") as f:
                text = f.read()
            logger.debug(f"Successfully read {file_path.name} with latin-1 encoding")
            return text
        except Exception as e:
            raise IOError(f"Failed to read {file_path}: {e}")


def validate_path(path: Path, must_exist: bool = True, must_be_dir: bool = False) -> bool:
    """
    Validate a file system path.

    Args:
        path: Path to validate
        must_exist: Whether the path must already exist
        must_be_dir: Whether the path must be a directory (if exists)

    Returns:
        True if valid, False otherwise

    Raises:
        ValueError: If validation fails and must_exist is True
    """
    if must_exist and not path.exists():
        raise ValueError(f"Path does not exist: {path}")

    if path.exists():
        if must_be_dir and not path.is_dir():
            raise ValueError(f"Path is not a directory: {path}")
        elif not must_be_dir and path.is_file() and not path.is_file():
            raise ValueError(f"Path is not a file: {path}")

    return True


def get_espeak_paths() -> Tuple[Optional[str], Optional[str]]:
    """
    Get platform-appropriate espeak-ng library and binary paths.

    This function detects the operating system and returns appropriate
    paths for the espeak-ng library and binary, with fallbacks.

    Returns:
        Tuple of (library_path, binary_path) or (None, None) if not found
    """
    system = platform.system()

    # Check environment variables first
    env_lib = os.environ.get('PHONEMIZER_ESPEAK_LIBRARY')
    env_bin = os.environ.get('PHONEMIZER_ESPEAK_PATH')

    if env_lib and env_bin:
        logger.info(f"Using espeak paths from environment variables")
        return env_lib, env_bin

    if system == 'Darwin':  # macOS
        # Try Homebrew paths (both Intel and Apple Silicon)
        possible_lib_paths = [
            '/opt/homebrew/lib/libespeak-ng.dylib',  # Apple Silicon
            '/usr/local/lib/libespeak-ng.dylib',     # Intel
        ]
        possible_bin_paths = [
            '/opt/homebrew/bin/espeak-ng',  # Apple Silicon
            '/usr/local/bin/espeak-ng',     # Intel
        ]

        for lib_path in possible_lib_paths:
            if os.path.exists(lib_path):
                # Find corresponding binary
                for bin_path in possible_bin_paths:
                    if os.path.exists(bin_path):
                        logger.info(f"Found espeak-ng on macOS: {lib_path}, {bin_path}")
                        return lib_path, bin_path

    elif system == 'Linux':
        # Try common Linux paths
        possible_lib_paths = [
            '/usr/lib/x86_64-linux-gnu/libespeak-ng.so',
            '/usr/lib64/libespeak-ng.so',
            '/usr/lib/libespeak-ng.so',
        ]

        for lib_path in possible_lib_paths:
            if os.path.exists(lib_path):
                # Try to find binary using which
                bin_path = shutil.which('espeak-ng')
                if bin_path:
                    logger.info(f"Found espeak-ng on Linux: {lib_path}, {bin_path}")
                    return lib_path, bin_path

    elif system == 'Windows':
        # Try to find espeak-ng in PATH
        bin_path = shutil.which('espeak-ng.exe')
        if bin_path:
            # On Windows, the library is typically in the same directory
            bin_dir = Path(bin_path).parent
            lib_path = bin_dir / 'libespeak-ng.dll'
            if lib_path.exists():
                logger.info(f"Found espeak-ng on Windows: {lib_path}, {bin_path}")
                return str(lib_path), bin_path

    logger.warning(
        f"Could not find espeak-ng automatically on {system}. "
        f"Set PHONEMIZER_ESPEAK_LIBRARY and PHONEMIZER_ESPEAK_PATH environment variables."
    )
    return None, None


def clear_device_cache(device: str) -> None:
    """
    Clear device-specific memory cache.

    Args:
        device: Device string ('cuda', 'mps', or 'cpu')
    """
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
        logger.debug("CUDA memory cache cleared")
    elif device == "mps" and torch.backends.mps.is_available():
        torch.mps.empty_cache()
        logger.debug("MPS memory cache cleared")
    # CPU doesn't need cache clearing


def validate_audio_config() -> bool:
    """
    Validate audio configuration values.

    Returns:
        True if valid, False otherwise

    Raises:
        ValueError: If any configuration value is invalid
    """
    if AudioConfig.MAX_WORDS_PER_CHUNK < 1:
        raise ValueError(f"MAX_WORDS_PER_CHUNK must be >= 1, got {AudioConfig.MAX_WORDS_PER_CHUNK}")

    if AudioConfig.TEMPERATURE < 0 or AudioConfig.TEMPERATURE > 2:
        raise ValueError(f"TEMPERATURE must be in [0, 2], got {AudioConfig.TEMPERATURE}")

    if AudioConfig.MAX_NEW_TOKENS < 1:
        raise ValueError(f"MAX_NEW_TOKENS must be >= 1, got {AudioConfig.MAX_NEW_TOKENS}")

    if AudioConfig.SILENCE_GAP_SECONDS < 0:
        raise ValueError(f"SILENCE_GAP_SECONDS must be >= 0, got {AudioConfig.SILENCE_GAP_SECONDS}")

    if AudioConfig.SAMPLE_RATE not in [16000, 22050, 24000, 44100, 48000]:
        logger.warning(f"Unusual sample rate: {AudioConfig.SAMPLE_RATE} Hz")

    return True
