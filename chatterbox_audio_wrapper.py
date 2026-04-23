"""
Chatterbox TTS wrapper for PDF to audio conversion.

Resemble AI's Chatterbox — natural long-form narration with emotion control
and zero-shot voice cloning. Ideal for ebook storytelling.

Install:
    pip install chatterbox-tts
"""
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf

try:
    from chatterbox.tts import ChatterboxTTS
    CHATTERBOX_AVAILABLE = True
except ImportError:
    CHATTERBOX_AVAILABLE = False

from logger_config import get_logger
from utils import get_device

# Chatterbox requires reference audio at this sample rate
_REF_SR = 24000


def _normalize_reference_audio(path: str) -> str:
    """
    Ensure reference audio is 24kHz mono WAV so soundfile can read it.
    Returns original path if already correct, otherwise writes a temp WAV.
    """
    try:
        data, sr = sf.read(path, dtype="float32", always_2d=False)
        if data.ndim > 1:
            data = data.mean(axis=1)  # stereo → mono
        if sr == _REF_SR:
            if path.lower().endswith(".wav"):
                return path  # already good
        # Resample if needed
        if sr != _REF_SR:
            import torch
            import torchaudio
            tensor = torch.tensor(data).unsqueeze(0)
            resampler = torchaudio.transforms.Resample(sr, _REF_SR)
            data = resampler(tensor).squeeze(0).numpy()
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        sf.write(tmp.name, data, _REF_SR)
        return tmp.name
    except Exception:
        return path  # let Chatterbox handle it as-is


class ChatterboxAudioWrapper:
    """
    Wrapper for Chatterbox TTS.

    Features:
    - Natural prosody for long-form narration
    - Emotion exaggeration control (0.0 = flat, 1.0 = extreme)
    - Zero-shot voice cloning from 5-10s reference audio

    Usage:
        wrapper = ChatterboxAudioWrapper()
        wrapper.load_model()
        audio = wrapper.generate_audio("Once upon a time...")
    """

    def __init__(
        self,
        device: Optional[str] = "mps",
        exaggeration: float = 0.35,
        cfg_weight: float = 0.3,
    ) -> None:
        """
        Args:
            device: 'mps', 'cuda', 'cpu' (default: mps for Apple Silicon)
            exaggeration: Emotion strength (0.0-1.0). 0.35 = calm/sensuous narration.
            cfg_weight: Guidance weight (0.0-1.0). 0.3 = relaxed, natural delivery.
        """
        self.logger = get_logger(__name__)

        if not CHATTERBOX_AVAILABLE:
            raise ImportError(
                "Chatterbox not installed. Install with: pip install chatterbox-tts"
            )

        self.device = get_device(device)
        self.exaggeration = exaggeration
        self.cfg_weight = cfg_weight
        self.model: Optional[ChatterboxTTS] = None
        self.sample_rate = 24000  # Chatterbox default

        self.logger.info(
            f"ChatterboxAudioWrapper initialized "
            f"(device={self.device}, exaggeration={exaggeration})"
        )

    def load_model(self) -> bool:
        """Load Chatterbox model. Auto-downloads on first run."""
        try:
            self.logger.info(f"Loading Chatterbox on {self.device}...")
            self.model = ChatterboxTTS.from_pretrained(device=self.device)
            self.sample_rate = self.model.sr
            self.logger.info(
                f"Chatterbox loaded (sample_rate={self.sample_rate} Hz)"
            )
            return True
        except Exception as e:
            self.logger.error(f"Failed to load Chatterbox: {e}", exc_info=True)
            return False

    def generate_audio(
        self,
        text: str,
        audio_prompt_path: Optional[str] = None,
        exaggeration: Optional[float] = None,
        cfg_weight: Optional[float] = None,
    ) -> np.ndarray:
        """
        Generate audio from text.

        Args:
            text: Text to synthesize
            audio_prompt_path: Optional reference audio for voice cloning (5-10s)
            exaggeration: Override instance exaggeration
            cfg_weight: Override instance cfg_weight

        Returns:
            1D numpy float array at sample_rate
        """
        if not text or not text.strip():
            raise ValueError("Text cannot be empty")

        if not self.model:
            if not self.load_model():
                raise RuntimeError("Failed to load Chatterbox")

        if audio_prompt_path:
            audio_prompt_path = _normalize_reference_audio(audio_prompt_path)

        try:
            wav = self.model.generate(
                text,
                audio_prompt_path=audio_prompt_path,
                exaggeration=exaggeration if exaggeration is not None else self.exaggeration,
                cfg_weight=cfg_weight if cfg_weight is not None else self.cfg_weight,
            )

            # Chatterbox returns torch tensor; convert to numpy
            if hasattr(wav, "cpu"):
                wav = wav.cpu().numpy()
            if wav.ndim > 1:
                wav = wav.squeeze()

            return wav.astype(np.float32)

        except Exception as e:
            self.logger.error(f"Chatterbox generation failed: {e}", exc_info=True)
            raise
