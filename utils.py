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


def _trim_edges(x: np.ndarray, sr: int, thresh_db: float = -45.0,
                keep_ms: int = 25) -> np.ndarray:
    """Trim leading/trailing silence so pauses are set by us, not by the model.

    TTS chunks end with wildly different amounts of trailing silence; leaving
    them in makes the gap between chunks vary even though the code "adds 0.3 s".
    Trimming first is what makes text-aware pauses actually consistent.
    """
    if x.size == 0:
        return x
    thresh = 10 ** (thresh_db / 20.0) * max(float(np.abs(x).max()), 1e-9)
    loud = np.flatnonzero(np.abs(x) > thresh)
    if loud.size == 0:
        return np.zeros(0, dtype=np.float32)
    keep = int(sr * keep_ms / 1000)
    start = max(0, int(loud[0]) - keep)
    end = min(len(x), int(loud[-1]) + keep)
    return x[start:end]


def _fade(x: np.ndarray, fade_in: bool, n: int) -> np.ndarray:
    """Cosine fade over n samples at the start (fade_in) or end (fade_out)."""
    n = min(n, len(x))
    if n <= 0:
        return x
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, n, dtype=np.float32))
    y = x.copy()
    if fade_in:
        y[:n] *= ramp
    else:
        y[-n:] *= ramp[::-1]
    return y


def assemble_chapter(
    chunk_paths: List[Path],
    boundary_kinds: List[str],
    out_path: Path,
    sample_rate: int,
    gaps: Optional[dict] = None,
    bridge_ms: int = 180,
    max_value: Optional[int] = None,
) -> float:
    """Join chunk WAVs into one int16 chapter WAV with flat memory use.

    Two things make joins stop sounding stitched:

    1. **Silence-trimmed chunks + text-aware gaps.** Every chunk is trimmed of
       its own lead/tail silence, then a gap sized by punctuation is inserted
       (comma < sentence < paragraph < scene break). Without the trim, a chunk
       that happened to end with 0.6 s of trailing silence gets 0.3 s on top and
       the "rhythm" wanders.
    2. **Tail carry.** The previous chunk's last ~180 ms is faded out *into the
       start of the gap* instead of a hard cut to digital silence, so the room
       tone and energy decay across the seam rather than resetting.

    The 80 Hz high-pass keeps its filter state across chunks, gaps and tails, so
    the result matches filtering the concatenated signal.

    Returns the written duration in seconds.
    """
    import soundfile as sf

    if max_value is None:
        max_value = AudioConfig.MAX_AUDIO_VALUE
    if len(chunk_paths) != len(boundary_kinds):
        raise ValueError("chunk_paths and boundary_kinds must be the same length")
    if not chunk_paths:
        raise ValueError("No chunks to assemble")

    gap_table = {
        "comma": AudioConfig.GAP_COMMA,
        "sentence": AudioConfig.GAP_SENTENCE,
        "paragraph": AudioConfig.GAP_PARAGRAPH,
        "scene": AudioConfig.GAP_SCENE,
    }
    if gaps:
        gap_table.update(gaps)

    sos = butter(4, 80.0 / (sample_rate / 2), btype="high", output="sos")
    tail_n = int(sample_rate * bridge_ms / 1000)
    fade_n = int(sample_rate * 0.006)  # 6 ms micro-fade on hard edges

    def _stream():
        """Yield audio blocks; high-pass filter state persists across the run."""
        zi = None

        def hp(block):
            nonlocal zi
            if block.size == 0:
                return block
            if zi is None:
                zi = sosfilt_zi(sos) * float(block[0])
            out, zi = sosfilt(sos, block.astype(np.float32), zi=zi)
            return out.astype(np.float32)

        for i, path in enumerate(chunk_paths):
            data, _ = sf.read(str(path), dtype="float32")
            if data.ndim > 1:
                data = data.mean(axis=1)
            data = _trim_edges(np.asarray(data, dtype=np.float32), sample_rate)
            if data.size:
                has_gap = i < len(chunk_paths) - 1
                # Tail carry: decay over bridge_ms into the gap instead of
                # stopping the waveform dead. The fade lives inside the chunk,
                # so the gap itself is still pure silence and nothing can jump
                # at the seam.
                fade_out = min(tail_n if has_gap else fade_n, max(1, len(data)))
                data = _fade(_fade(data, True, fade_n), False, fade_out)
                yield hp(data)

            if i < len(chunk_paths) - 1:
                kind = boundary_kinds[i] or "sentence"
                gap = np.zeros(int(sample_rate * gap_table.get(kind, gap_table["sentence"])),
                               dtype=np.float32)
                yield hp(gap)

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
