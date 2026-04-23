"""
Configuration for PDF to Audio.

Override via PDF2AUDIO_* environment variables.
"""
import os
from pathlib import Path
from typing import Optional


def _env_int(key: str, default: int) -> int:
    v = os.environ.get(f"PDF2AUDIO_{key}")
    return int(v) if v is not None else default


def _env_float(key: str, default: float) -> float:
    v = os.environ.get(f"PDF2AUDIO_{key}")
    return float(v) if v is not None else default


def _env_str(key: str, default: str) -> str:
    return os.environ.get(f"PDF2AUDIO_{key}", default)


class AudioConfig:
    """Audio generation settings."""
    MAX_WORDS_PER_CHUNK = _env_int("MAX_WORDS_PER_CHUNK", 200)
    TEMPERATURE = _env_float("TEMPERATURE", 0.3)
    SILENCE_GAP_SECONDS = _env_float("SILENCE_GAP_SECONDS", 0.3)
    SAMPLE_RATE = _env_int("SAMPLE_RATE", 24000)
    DEFAULT_VOICE_GENDER = _env_str("DEFAULT_VOICE_GENDER", "female")
    MAX_AUDIO_VALUE = 32767


class PDFConfig:
    """PDF extraction settings."""
    HEADER_THRESHOLD = _env_int("HEADER_THRESHOLD", 50)
    FOOTER_THRESHOLD = _env_int("FOOTER_THRESHOLD", 50)
    DEFAULT_EXTRACT_MODE = _env_str("DEFAULT_EXTRACT_MODE", "chapters")
    MAX_FILE_SIZE = _env_int("MAX_FILE_SIZE", 100 * 1024 * 1024)


class PathConfig:
    """Path settings."""
    OUTPUT_DIR = _env_str("OUTPUT_DIR", "extracted_pdf")
    AUDIO_DIR = _env_str("AUDIO_DIR", "audio")
    LOG_DIR = _env_str("LOG_DIR", "logs")

    @staticmethod
    def get_output_dir() -> Path:
        return Path(PathConfig.OUTPUT_DIR)

    @staticmethod
    def get_audio_dir() -> Path:
        return Path(PathConfig.AUDIO_DIR)

    @staticmethod
    def get_log_dir() -> Path:
        path = Path(PathConfig.LOG_DIR)
        path.mkdir(exist_ok=True)
        return path


class LoggingConfig:
    LOG_FORMAT = _env_str(
        "LOG_FORMAT",
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    LOG_LEVEL = _env_str("LOG_LEVEL", "INFO").upper()
    LOG_FILE = _env_str("LOG_FILE", "pdf_to_audio.log")


class ModelConfig:
    """TTS model settings."""
    # F5-TTS
    F5_QUANTIZATION = _env_int("F5_QUANTIZATION", 4)

    # Kokoro
    KOKORO_MODEL_PATH = _env_str("KOKORO_MODEL_PATH", "Kokoro/kokoro-v1_0.pth")
    KOKORO_VOICES_DIR = _env_str("KOKORO_VOICES_DIR", "Kokoro/voices")

    # Device
    PREFERRED_DEVICE: Optional[str] = os.environ.get("PDF2AUDIO_DEVICE")
