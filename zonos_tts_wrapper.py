"""
ZONOS3-Mini wrapper (Zyphra, Apache-2.0) via mlx-audio.

0.9 GB, 44.1 kHz output, ~2x realtime on this Mac, and zero-shot cloning that
needs no transcript. Measured as the most natural of the 2026 candidates tested
here: reference pitch matched to 0.3% with more intonation movement than the
human clip itself (F0 IQR 33.3 vs 19.2).

Install: pip install mlx-audio
Clone:   --model zonos --reference-audio samples/voice_preview_female.wav
"""
from typing import Optional

import numpy as np
import soundfile as sf

try:
    from mlx_audio.tts.utils import load_model as mlx_load_model
    MLX_AUDIO_AVAILABLE = True
except ImportError:
    MLX_AUDIO_AVAILABLE = False

from logger_config import get_logger

DEFAULT_MODEL = "mlx-community/ZONOS3-Mini"


class ZonosTTSWrapper:
    """ZONOS3-Mini with built-in cloning and native speed control."""

    native_speed = True  # speed is applied by the model, not by time_stretch

    def __init__(
        self,
        device: Optional[str] = None,
        model_id: str = DEFAULT_MODEL,
        reference_audio: Optional[str] = None,
        reference_text: Optional[str] = None,
        speed: float = 1.0,
        temperature: float = 0.75,
        seed: int = 42,
    ) -> None:
        self.logger = get_logger(__name__)

        if not MLX_AUDIO_AVAILABLE:
            raise ImportError("mlx-audio not installed. Run: pip install mlx-audio")

        self.device = "mlx"
        self.model_id = model_id
        self.model = None
        self.sample_rate = 44100  # ZONOS3-Mini renders at 44.1 kHz
        self.reference_audio = reference_audio
        self.reference_text = reference_text  # unused by ZONOS3, kept for parity
        self.speed = speed
        self.temperature = temperature
        self.seed = seed

        if reference_text:
            self.logger.info(
                "ZONOS3 clones from the reference audio alone — the transcript is "
                "ignored (harmless to pass)."
            )
        if device and device not in ("cpu", None):
            self.logger.info("Device arg ignored — mlx-audio manages device automatically.")

        self.logger.info(
            f"ZonosTTSWrapper init: model={model_id}, "
            f"mode={'clone' if reference_audio else 'default'}, speed={speed}"
        )

    def load_model(self) -> bool:
        try:
            self.logger.info(f"Loading {self.model_id} via mlx-audio...")
            self.model = mlx_load_model(self.model_id)
            if self.reference_audio:
                try:
                    _, sr = sf.read(self.reference_audio)
                    self.logger.info(
                        f"Reference audio ready for cloning ({sr} Hz source)."
                    )
                except Exception:
                    self.logger.warning(
                        f"Reference audio is not a plain WAV ({self.reference_audio}) — "
                        "ZONOS3 may fail to decode it. Convert with: ffmpeg -i in -ar 44100 -ac 1 out.wav"
                    )
            self.logger.info("ZONOS3-Mini (MLX) ready")
            return True
        except Exception as e:
            self.logger.error(f"Failed to load ZONOS3-Mini: {e}", exc_info=True)
            return False

    def generate_audio(self, text: str) -> np.ndarray:
        if not text or not text.strip():
            raise ValueError("Text cannot be empty")
        if not self.model:
            if not self.load_model():
                raise RuntimeError("Failed to load ZONOS3-Mini")

        try:
            text = " ".join(text.split())  # collapse newlines
            kwargs = dict(text=text, temperature=self.temperature, speed=self.speed,
                          seed=self.seed)
            if self.reference_audio:
                kwargs["ref_audio"] = self.reference_audio

            segments = []
            for result in self.model.generate(**kwargs):
                seg = np.array(result.audio, dtype=np.float32)
                if seg.ndim > 1:
                    seg = seg.squeeze()
                self.sample_rate = result.sample_rate
                segments.append(seg)

            if not segments:
                raise RuntimeError("No audio generated")
            return np.concatenate(segments).astype(np.float32)

        except Exception as e:
            self.logger.error(f"ZONOS3 generation failed: {e}", exc_info=True)
            raise
