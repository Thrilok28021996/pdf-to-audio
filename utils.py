"""Shared utilities for PDF-to-Audio conversion."""
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.signal import butter, sosfilt

from config import AudioConfig
from logger_config import get_logger

logger = get_logger(__name__)


def get_device(preferred_device: Optional[str] = None) -> str:
    """Return best available device. Raises ValueError if preferred is unavailable."""
    import torch  # lazy: only PyTorch backends (Kokoro) need this

    if preferred_device is not None:
        d = preferred_device.lower()
        if d == "mps":
            if not torch.backends.mps.is_available():
                raise ValueError("MPS not available")
            return "mps"
        if d == "cuda":
            if not torch.cuda.is_available():
                raise ValueError("CUDA not available")
            return "cuda"
        if d == "cpu":
            return "cpu"
        raise ValueError(f"Unknown device: {preferred_device}")

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def rms_normalize_chunk(audio: np.ndarray, target_dbfs: float = -18.0) -> np.ndarray:
    """Per-chunk RMS normalization — keeps float32, no filter or int16 conversion.

    Measures RMS over speech frames only (above a silence gate) so chunks with
    long internal pauses aren't over-boosted relative to dense chunks — that
    mismatch is what makes perceived loudness drift between chunks.
    """
    # ponytail: fixed -40 dBFS gate; make it a param only if a quiet voice needs it
    speech = audio[np.abs(audio) > 0.01]
    rms = np.sqrt(np.mean(speech ** 2)) if speech.size else 0.0
    if rms > 0:
        target_rms = 10 ** (target_dbfs / 20)
        audio = audio * (target_rms / rms)
    return np.clip(audio, -1.0, 1.0).astype(np.float32)


def normalize_audio(audio_data: np.ndarray, sample_rate: int = 24000,
                    max_value: Optional[int] = None) -> np.ndarray:
    """Normalize float audio to int16 with RMS loudness targeting and high-pass filter.

    Steps:
      1. High-pass at 80 Hz — removes low-freq rumble, voice sounds cleaner
      2. RMS normalize to TARGET_DBFS — consistent loudness, much louder than peak-only
      3. Hard clip to [-1, 1] for headroom safety
      4. Scale to int16
    """
    if not isinstance(audio_data, np.ndarray):
        raise ValueError(f"Expected numpy array, got {type(audio_data)}")
    if audio_data.size == 0:
        return np.array([], dtype=np.int16)
    if audio_data.dtype == np.int16:
        return audio_data
    if max_value is None:
        max_value = AudioConfig.MAX_AUDIO_VALUE

    audio = audio_data.astype(np.float32)

    # 1. High-pass filter — 80 Hz, 4th-order Butterworth
    sos = butter(4, 80.0 / (sample_rate / 2), btype="high", output="sos")
    audio = sosfilt(sos, audio).astype(np.float32)

    # 2. RMS normalization to target loudness
    rms = np.sqrt(np.mean(audio ** 2))
    if rms > 0:
        target_rms = 10 ** (AudioConfig.TARGET_DBFS / 20)
        audio = audio * (target_rms / rms)

    # 3. Clip to [-1, 1] — protects against transient peaks after gain
    audio = np.clip(audio, -1.0, 1.0)

    # 4. Scale to int16
    return (audio * max_value).astype(np.int16)


def read_text_file(file_path: Path) -> str:
    """Read text file, UTF-8 with latin-1 fallback."""
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    if not file_path.is_file():
        raise IOError(f"Not a file: {file_path}")
    try:
        return file_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return file_path.read_text(encoding="latin-1")


def clear_device_cache(device: str) -> None:
    """Free GPU/MPS/MLX memory after each chapter."""
    if device == "mlx":
        try:
            import mlx.core as mx
            mx.clear_cache()
        except Exception:
            pass
        return
    if device in ("cuda", "mps"):
        import torch  # lazy: avoid loading PyTorch for MLX-only runs
        if device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif device == "mps" and torch.backends.mps.is_available():
            torch.mps.empty_cache()
