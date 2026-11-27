"""Shared utilities for PDF-to-Audio conversion."""
from pathlib import Path
from typing import List, Optional

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi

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
    """Normalize float audio to int16 with peak normalization and high-pass filter.

    Steps:
      1. High-pass at 80 Hz — removes low-freq rumble, voice sounds cleaner
      2. Peak normalize to -0.4 dBFS — gentle; RMS/loudness targeting adds pumping
         and a "processed" sound on TTS (chunk levels are already equalized upstream)
      3. Scale to int16

    In-memory whole-signal variant. generate_audio.py uses assemble_chapter()
    instead so a 1-hour chapter never costs ~1 GB of float32 RAM.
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

    # 2. Peak normalization to -0.4 dBFS — preserves dynamics, no clipping
    peak = np.abs(audio).max()
    if peak > 0:
        audio = audio * (0.955 / peak)

    # 3. Scale to int16
    return (audio * max_value).astype(np.int16)


def assemble_chapter(
    chunk_paths: List[Path],
    para_ends: List[bool],
    out_path: Path,
    sample_rate: int,
    silence_gap_seconds: float = 0.3,
    max_value: Optional[int] = None,
) -> float:
    """Join chunk WAVs into one int16 chapter WAV with flat memory use.

    Reads each chunk from disk twice (peak pass, then write pass) instead of
    materialising the whole chapter as float32 in RAM — a 1-hour chapter is
    ~350 MB float32 plus a ~350 MB copy for normalization, which matters
    next to a 5 GB F5 model on a 16 GB machine.

    The 80 Hz high-pass keeps its filter state across chunks and gaps, so the
    result matches filtering the concatenated signal (no per-chunk transients).

    Returns the written duration in seconds.
    """
    import soundfile as sf

    if max_value is None:
        max_value = AudioConfig.MAX_AUDIO_VALUE
    if len(chunk_paths) != len(para_ends):
        raise ValueError("chunk_paths and para_ends must be the same length")
    if not chunk_paths:
        raise ValueError("No chunks to assemble")

    sentence_gap = np.zeros(int(sample_rate * silence_gap_seconds), dtype=np.float32)
    para_gap = np.zeros(int(sample_rate * silence_gap_seconds * 2), dtype=np.float32)
    sos = butter(4, 80.0 / (sample_rate / 2), btype="high", output="sos")

    def _stream():
        """Yield successive audio blocks with high-pass state carried across the run."""
        zi = None
        last = len(chunk_paths) - 1
        for i, path in enumerate(chunk_paths):
            data, _ = sf.read(str(path), dtype="float32")
            if data.ndim > 1:
                data = data.mean(axis=1)
            if data.size:
                if zi is None:
                    zi = sosfilt_zi(sos) * float(data[0])
                data, zi = sosfilt(sos, data.astype(np.float32), zi=zi)
                yield data.astype(np.float32)
            if i < last:
                gap = para_gap if para_ends[i] else sentence_gap
                if zi is not None:
                    gap, zi = sosfilt(sos, gap, zi=zi)
                yield gap.astype(np.float32)

    # Pass 1 — global peak (post-filter), so the chapter peaks consistently.
    peak = 0.0
    for block in _stream():
        if block.size:
            peak = max(peak, float(np.abs(block).max()))

    gain = (0.955 / peak) if peak > 0 else 1.0

    # Pass 2 — write scaled int16 straight to disk.
    total = 0
    with sf.SoundFile(str(out_path), "w", samplerate=sample_rate,
                      channels=1, subtype="PCM_16") as out:
        for block in _stream():
            if not block.size:
                continue
            out.write((block * gain * max_value).astype(np.int16))
            total += block.size
    return total / sample_rate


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
