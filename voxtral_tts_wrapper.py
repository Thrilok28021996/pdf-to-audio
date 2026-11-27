"""
Voxtral-4B-TTS wrapper using mlx-audio (Apple MLX native backend).

Model: mistralai/Voxtral-4B-TTS-2603 (6-bit quantized, ~3.5 GB)
        4-bit (...-mlx-4bit) has an audible background hiss (~-48 dBFS noise
        floor, ~7-20 dB SNR); 6-bit roughly halves it. For a fully clean floor
        use ...-mlx-bf16 (~8 GB RAM).
Install: pip install mlx-audio

Voice cloning from reference audio is not yet supported in the mlx-audio
port of Voxtral (upstream issue: Blaizzy/mlx-audio#694). Use preset voices.

Available voices:
  casual_female, cheerful_female, neutral_female,
  casual_male, neutral_male,
  fr_female, fr_male, es_female, es_male,
  de_female, de_male, it_female, it_male,
  pt_female, pt_male, nl_female, nl_male,
  hi_male, ar_male
"""
from typing import Optional

import numpy as np

try:
    import mlx.core as mx
    from mlx_audio.tts.utils import load_model as mlx_load_model
    MLX_AUDIO_AVAILABLE = True
except ImportError:
    MLX_AUDIO_AVAILABLE = False

from logger_config import get_logger

DEFAULT_MODEL = "mlx-community/Voxtral-4B-TTS-2603-mlx-6bit"
DEFAULT_VOICE = "casual_female"

VOICES = {
    "casual_female", "cheerful_female", "neutral_female",
    "casual_male", "neutral_male",
    "fr_female", "fr_male", "es_female", "es_male",
    "de_female", "de_male", "it_female", "it_male",
    "pt_female", "pt_male", "nl_female", "nl_male",
    "hi_male", "ar_male",
}


class VoxtralTTSWrapper:

    def __init__(
        self,
        device: Optional[str] = None,
        voice: str = DEFAULT_VOICE,
        reference_audio: Optional[str] = None,
        reference_text: Optional[str] = None,
        model_id: str = DEFAULT_MODEL,
    ) -> None:
        self.logger = get_logger(__name__)

        if not MLX_AUDIO_AVAILABLE:
            raise ImportError("mlx-audio not installed. Run: pip install mlx-audio")

        self.device = "mlx"
        self.model_id = model_id
        self.model = None
        self.sample_rate = 24000

        self.voice = voice if voice in VOICES else DEFAULT_VOICE
        if voice not in VOICES:
            self.logger.warning(
                f"Unknown voice {voice!r}. Using {DEFAULT_VOICE!r}. "
                f"Available: {', '.join(sorted(VOICES))}"
            )

        if reference_audio:
            raise ValueError(
                "Voxtral has no voice cloning: its mlx-audio port ignores "
                "reference audio (Blaizzy/mlx-audio#694). Refusing to run rather "
                "than produce a whole book in the wrong voice.\n"
                "Use --model qwen3 (recommended, ~1.5 GB) or --model f5 (~5 GB)."
            )

        if device and device not in ("cpu", None):
            self.logger.info("Device arg ignored — mlx-audio manages device automatically.")

        self.logger.info(f"VoxtralTTSWrapper init: model={model_id}, voice={self.voice}")

    def load_model(self) -> bool:
        try:
            self.logger.info(f"Loading {self.model_id} via mlx-audio...")
            self.model = mlx_load_model(self.model_id)
            self.logger.info("Voxtral-4B-TTS (MLX) ready")
            return True
        except Exception as e:
            self.logger.error(f"Failed to load Voxtral: {e}", exc_info=True)
            return False

    def generate_audio(self, text: str) -> np.ndarray:
        if not text or not text.strip():
            raise ValueError("Text cannot be empty")

        if not self.model:
            if not self.load_model():
                raise RuntimeError("Failed to load Voxtral")

        try:
            mx.random.seed(42)
            text = " ".join(text.split())  # collapse newlines

            segments = []
            for result in self.model.generate(text=text, voice=self.voice):
                audio = np.array(result.audio, dtype=np.float32)
                self.sample_rate = result.sample_rate
                segments.append(audio)

            if not segments:
                raise RuntimeError("No audio generated")

            return np.concatenate(segments).astype(np.float32)

        except Exception as e:
            self.logger.error(f"Voxtral generation failed: {e}", exc_info=True)
            raise
