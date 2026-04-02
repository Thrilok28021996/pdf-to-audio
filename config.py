"""
Configuration settings for PDF to Audio conversion.

All configuration values can be overridden using environment variables.
Environment variable names are prefixed with 'PDF2AUDIO_'.
"""
import os
from pathlib import Path
from typing import Optional


def _get_env_int(key: str, default: int) -> int:
    """Get integer value from environment or use default."""
    value = os.environ.get(f'PDF2AUDIO_{key}')
    return int(value) if value is not None else default


def _get_env_float(key: str, default: float) -> float:
    """Get float value from environment or use default."""
    value = os.environ.get(f'PDF2AUDIO_{key}')
    return float(value) if value is not None else default


def _get_env_str(key: str, default: str) -> str:
    """Get string value from environment or use default."""
    return os.environ.get(f'PDF2AUDIO_{key}', default)


class AudioConfig:
    """Audio generation configuration.

    Environment variables:
        PDF2AUDIO_MAX_WORDS_PER_CHUNK: Maximum words per audio chunk (default: 200)
        PDF2AUDIO_TEMPERATURE: Sampling temperature for audio generation (default: 0.3)
        PDF2AUDIO_MAX_NEW_TOKENS: Maximum tokens to generate (default: 2048)
        PDF2AUDIO_SILENCE_GAP_SECONDS: Silence between chunks in seconds (default: 0.3)
        PDF2AUDIO_SAMPLE_RATE: Audio sample rate in Hz (default: 24000)
        PDF2AUDIO_DEFAULT_VOICE_GENDER: Default voice gender (default: female)
    """
    MAX_WORDS_PER_CHUNK = _get_env_int('MAX_WORDS_PER_CHUNK', 200)
    TEMPERATURE = _get_env_float('TEMPERATURE', 0.3)
    MAX_NEW_TOKENS = _get_env_int('MAX_NEW_TOKENS', 2048)
    SILENCE_GAP_SECONDS = _get_env_float('SILENCE_GAP_SECONDS', 0.3)
    SAMPLE_RATE = _get_env_int('SAMPLE_RATE', 24000)
    DEFAULT_VOICE_GENDER = _get_env_str('DEFAULT_VOICE_GENDER', 'female')

    # Audio normalization (typically doesn't need override)
    MAX_AUDIO_VALUE = 32767


class PDFConfig:
    """PDF extraction configuration.

    Environment variables:
        PDF2AUDIO_HEADER_THRESHOLD: Y-coordinate threshold for headers (default: 50)
        PDF2AUDIO_FOOTER_THRESHOLD: Y-coordinate threshold for footers (default: 50)
        PDF2AUDIO_DEFAULT_EXTRACT_MODE: Extraction mode (default: chapters)
        PDF2AUDIO_MAX_FILE_SIZE: Maximum PDF file size in bytes (default: 104857600)
    """
    HEADER_THRESHOLD = _get_env_int('HEADER_THRESHOLD', 50)
    FOOTER_THRESHOLD = _get_env_int('FOOTER_THRESHOLD', 50)
    DEFAULT_EXTRACT_MODE = _get_env_str('DEFAULT_EXTRACT_MODE', 'chapters')
    MAX_FILE_SIZE = _get_env_int('MAX_FILE_SIZE', 100 * 1024 * 1024)  # 100 MB


class PathConfig:
    """Path configuration.

    Environment variables:
        PDF2AUDIO_OUTPUT_DIR: Directory for extracted text files (default: extracted_pdf)
        PDF2AUDIO_AUDIO_DIR: Directory name for audio files (default: higgs-audio)
        PDF2AUDIO_LOG_DIR: Directory for log files (default: logs)
    """
    OUTPUT_DIR = _get_env_str('OUTPUT_DIR', 'extracted_pdf')
    AUDIO_DIR = _get_env_str('AUDIO_DIR', 'higgs-audio')
    LOG_DIR = _get_env_str('LOG_DIR', 'logs')

    @staticmethod
    def get_output_dir() -> Path:
        """Get output directory path."""
        return Path(PathConfig.OUTPUT_DIR)

    @staticmethod
    def get_audio_dir() -> Path:
        """Get audio directory path."""
        return Path(PathConfig.AUDIO_DIR)

    @staticmethod
    def get_log_dir() -> Path:
        """Get log directory path."""
        path = Path(PathConfig.LOG_DIR)
        path.mkdir(exist_ok=True)
        return path


class LoggingConfig:
    """Logging configuration.

    Environment variables:
        PDF2AUDIO_LOG_LEVEL: Logging level (default: INFO)
        PDF2AUDIO_LOG_FILE: Log file name (default: pdf_to_audio.log)
        PDF2AUDIO_LOG_FORMAT: Log message format
    """
    LOG_FORMAT = _get_env_str(
        'LOG_FORMAT',
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    LOG_LEVEL = _get_env_str('LOG_LEVEL', 'INFO').upper()
    LOG_FILE = _get_env_str('LOG_FILE', 'pdf_to_audio.log')


class ModelConfig:
    """Model configuration.

    Environment variables:
        PDF2AUDIO_F5_QUANTIZATION: F5-TTS quantization level (4, 8, or None)
        PDF2AUDIO_KOKORO_MODEL_PATH: Path to Kokoro model file
        PDF2AUDIO_KOKORO_VOICES_DIR: Directory containing Kokoro voice files
        PHONEMIZER_ESPEAK_LIBRARY: Path to espeak-ng library
        PHONEMIZER_ESPEAK_PATH: Path to espeak-ng binary
    """
    # F5-TTS configuration (primary TTS model)
    F5_QUANTIZATION = _get_env_int('F5_QUANTIZATION', 4)  # 4-bit quantization for 16GB Mac

    # Kokoro model paths (speed-optimized alternative)
    KOKORO_MODEL_PATH = _get_env_str('KOKORO_MODEL_PATH', 'Kokoro/kokoro-v1_0.pth')
    KOKORO_VOICES_DIR = _get_env_str('KOKORO_VOICES_DIR', 'Kokoro/voices')

    # Device preferences
    PREFERRED_DEVICE: Optional[str] = os.environ.get('PDF2AUDIO_DEVICE')  # None = auto-detect
