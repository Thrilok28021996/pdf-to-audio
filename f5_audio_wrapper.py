"""
F5-TTS-MLX wrapper for PDF to audio conversion.
Native Apple Silicon (MLX). Supports zero-shot voice cloning.

Install: pip install git+https://github.com/lucasnewman/f5-tts-mlx.git
Voice clone: provide --reference-audio and --reference-text
"""
import os
import tempfile
from typing import Optional

import numpy as np
import librosa
import soundfile as sf

try:
    from f5_tts_mlx.generate import generate as _f5_generate
    F5_AVAILABLE = True
except ImportError:
    F5_AVAILABLE = False

from logger_config import get_logger


class F5AudioWrapper:
    """F5-TTS-MLX wrapper with optional zero-shot voice cloning."""

    def __init__(
        self,
        device: Optional[str] = None,
        quantize: int = 4,
        reference_audio: Optional[str] = None,
        reference_text: Optional[str] = None,
    ) -> None:
        self.logger = get_logger(__name__)

        if not F5_AVAILABLE:
            raise ImportError(
                "f5-tts-mlx not installed.\n"
                "Run: pip install git+https://github.com/lucasnewman/f5-tts-mlx.git"
            )

        self.device = "mlx"
        self.quantize = quantize
        self.sample_rate = 24000
        self.model_name = "lucasnewman/f5-tts-mlx"
        self.reference_audio = reference_audio
        self.reference_text = reference_text
        self._ref_wav: Optional[str] = None  # converted WAV path

        if reference_audio and not reference_text:
            self.logger.warning(
                "F5-TTS voice cloning works best with --reference-text (transcript of the clip). "
                "Without it, quality may degrade."
            )

        self.logger.info(
            f"F5AudioWrapper init: quantize={quantize}bit, "
            f"voice={'clone' if reference_audio else 'default'}"
        )

    def _ensure_wav(self, path: str) -> str:
        """Convert any audio format to 24 kHz mono WAV (librosa+soundfile, no ffmpeg)."""
        audio, _ = librosa.load(path, sr=self.sample_rate, mono=True)
        out = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
        sf.write(out, audio, self.sample_rate)
        self.logger.info(f"Reference audio converted → {out}")
        return out

    def load_model(self) -> bool:
        if self.reference_audio:
            try:
                self._ref_wav = self._ensure_wav(self.reference_audio)
            except Exception as e:
                self.logger.error(f"Failed to convert reference audio: {e}")
                return False

        self.logger.info("F5-TTS-MLX ready (model loads on first generate call)")
        return True

    def generate_audio(self, text: str, temperature: float = 0.3) -> np.ndarray:
        if not text or not text.strip():
            raise ValueError("Text cannot be empty")

        out = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
        try:
            # This f5-tts-mlx version writes to output_path and returns None,
            # so we read the WAV back rather than using the return value.
            _f5_generate(
                generation_text=text,
                model_name=self.model_name,
                ref_audio_path=self._ref_wav,
                ref_audio_text=self.reference_text,
                steps=8,  # low for speed; quality improves at 32 but is slower
                cfg_strength=2.5,  # higher → stronger voice adherence across chunks
                sway_sampling_coef=-1.0,
                speed=1.0,
                seed=42,
                quantization_bits=self.quantize,
                output_path=out,
            )

            audio, _ = sf.read(out, dtype="float32")
            if audio.ndim > 1:
                audio = audio.squeeze()

            return audio.astype(np.float32)

        except Exception as e:
            self.logger.error(f"F5-TTS generation failed: {e}", exc_info=True)
            raise
        finally:
            if os.path.exists(out):
                os.unlink(out)
