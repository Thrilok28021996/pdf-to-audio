"""
Configuration for PDF to Audio.
Override via PDF2AUDIO_* environment variables.
"""
import os
from pathlib import Path


def _env_int(key: str, default: int) -> int:
    v = os.environ.get(f"PDF2AUDIO_{key}")
    return int(v) if v is not None else default


def _env_float(key: str, default: float) -> float:
    v = os.environ.get(f"PDF2AUDIO_{key}")
    return float(v) if v is not None else default


def _env_str(key: str, default: str) -> str:
    return os.environ.get(f"PDF2AUDIO_{key}", default)


class AudioConfig:
    TEMPERATURE = _env_float("TEMPERATURE", 0.3)
    SILENCE_GAP_SECONDS = _env_float("SILENCE_GAP_SECONDS", 0.3)
    MAX_AUDIO_VALUE = 32767
    TARGET_DBFS = _env_float("TARGET_DBFS", -18.0)  # audiobook loudness target

    # Pause lengths by boundary type. Narration needs more air than the old
    # flat 0.3 s sentence / 0.6 s paragraph split gave it.
    GAP_COMMA = _env_float("GAP_COMMA", 0.18)
    GAP_SENTENCE = _env_float("GAP_SENTENCE", 0.42)
    GAP_PARAGRAPH = _env_float("GAP_PARAGRAPH", 1.05)
    GAP_SCENE = _env_float("GAP_SCENE", 1.8)
    # How much of the previous chunk's decay is carried into the next gap.
    BRIDGE_MS = _env_int("BRIDGE_MS", 180)
    # Short chunks (dialogue beats like "Yes!") merge forward into the next chunk
    # instead of paying a full model call plus a paragraph pause. 0 = disabled.
    MIN_CHUNK_WORDS = _env_int("MIN_CHUNK_WORDS", 0)  # 0 -> max_words // 5


class PDFConfig:
    HEADER_THRESHOLD = _env_int("HEADER_THRESHOLD", 50)
    FOOTER_THRESHOLD = _env_int("FOOTER_THRESHOLD", 50)
    DEFAULT_EXTRACT_MODE = _env_str("DEFAULT_EXTRACT_MODE", "chapters")
    MAX_FILE_SIZE = _env_int("MAX_FILE_SIZE", 100 * 1024 * 1024)


class PathConfig:
    OUTPUT_DIR = _env_str("OUTPUT_DIR", "extracted_pdf")
    LOG_DIR = _env_str("LOG_DIR", "logs")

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
    F5_QUANTIZATION = _env_int("F5_QUANTIZATION", 4)
    # F5's model-side speaking rate. 0.78 ≈ 160 WPM soothing narration;
    # 1.0 ≈ a rushed 248 WPM. --speed in generate_audio.py style is applied
    # on top of this, so leave --speed at 1.0 unless you deliberately want more.
    F5_PACE = _env_float("F5_PACE", 0.78)
    KOKORO_MODEL_PATH = _env_str("KOKORO_MODEL_PATH", "Kokoro/kokoro-v1_0.pth")
    KOKORO_VOICES_DIR = _env_str("KOKORO_VOICES_DIR", "Kokoro/voices")
