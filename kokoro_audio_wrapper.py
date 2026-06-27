"""
Kokoro TTS wrapper for PDF to audio conversion.
Fast, lightweight (~300MB), multiple built-in voices.
"""
import os
import platform
import shutil
import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch

from logger_config import get_logger
from utils import get_device
from config import ModelConfig

KOKORO_DIR = Path(__file__).parent / "Kokoro"
sys.path.insert(0, str(KOKORO_DIR))


def _find_espeak():
    """Return (lib_path, bin_path) for espeak-ng, or (None, None)."""
    system = platform.system()
    if system == "Darwin":
        candidates = [
            ("/opt/homebrew/lib/libespeak-ng.dylib", "/opt/homebrew/bin/espeak-ng"),
            ("/usr/local/lib/libespeak-ng.dylib",    "/usr/local/bin/espeak-ng"),
        ]
        for lib, bin_ in candidates:
            if os.path.exists(lib) and os.path.exists(bin_):
                return lib, bin_
    elif system == "Linux":
        for lib in [
            "/usr/lib/x86_64-linux-gnu/libespeak-ng.so",
            "/usr/lib64/libespeak-ng.so",
            "/usr/lib/libespeak-ng.so",
        ]:
            if os.path.exists(lib):
                bin_ = shutil.which("espeak-ng")
                if bin_:
                    return lib, bin_
    elif system == "Windows":
        bin_ = shutil.which("espeak-ng.exe")
        if bin_:
            lib = Path(bin_).parent / "libespeak-ng.dll"
            if lib.exists():
                return str(lib), bin_
    return None, None


# Must set env vars before importing Kokoro (kokoro.py initializes phonemizer at module level)
if "PHONEMIZER_ESPEAK_LIBRARY" not in os.environ:
    _lib, _bin = _find_espeak()
    if _lib and _bin:
        os.environ["PHONEMIZER_ESPEAK_LIBRARY"] = _lib
        os.environ["PHONEMIZER_ESPEAK_PATH"] = _bin

import logging
logging.getLogger("phonemizer").setLevel(logging.ERROR)

from Kokoro.models import build_model
from Kokoro.kokoro import generate


class KokoroAudioWrapper:
    """Wrapper for Kokoro-82M TTS model."""

    FEMALE_VOICES: Dict[str, str] = {
        "af":          "American English - Mix (default)",
        "af_bella":    "American English - Bella",
        "af_sarah":    "American English - Sarah",
        "af_sky":      "American English - Sky",
        "af_nicole":   "American English - Nicole",
        "bf_emma":     "British English - Emma",
        "bf_isabella": "British English - Isabella",
    }

    def __init__(self, device: Optional[str] = None, voice_name: str = "af") -> None:
        self.logger = get_logger(__name__)
        self.device = get_device(device)
        self.voice_name = voice_name if voice_name in self.FEMALE_VOICES else "af"
        self.model = None
        self.voicepack = None
        self.sample_rate: int = 24000
        self.model_path = Path(ModelConfig.KOKORO_MODEL_PATH)
        self.voice_path = Path(ModelConfig.KOKORO_VOICES_DIR) / f"{self.voice_name}.pt"

        os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

        if "PHONEMIZER_ESPEAK_LIBRARY" not in os.environ:
            self.logger.warning(
                "espeak-ng not found. Run: brew install espeak-ng"
            )

    def load_model(self) -> bool:
        self.logger.info(f"Loading Kokoro-82M on {self.device}...")
        try:
            if not self.model_path.exists():
                self.logger.error(f"Model not found: {self.model_path}")
                return False
            if not self.voice_path.exists():
                self.logger.error(f"Voice not found: {self.voice_path}")
                return False
            self.model = build_model(str(self.model_path), self.device)
            self.voicepack = torch.load(str(self.voice_path), weights_only=True).to(self.device)
            self.logger.info(f"Kokoro loaded (voice={self.voice_name})")
            return True
        except Exception as e:
            self.logger.error(f"Failed to load Kokoro: {e}", exc_info=True)
            return False

    @torch.inference_mode()
    def generate_audio(self, text: str) -> np.ndarray:
        if not text or not text.strip():
            raise ValueError("Text cannot be empty")
        if not self.model:
            if not self.load_model():
                raise RuntimeError("Failed to load Kokoro model")
        try:
            torch.manual_seed(42)
            lang = self.voice_name[0]  # 'a' = American, 'b' = British
            audio_list, _ = generate(self.model, text, self.voicepack, lang=lang)
            if not audio_list:
                return np.array([], dtype=np.float32)
            return np.concatenate(audio_list).astype(np.float32)
        except Exception as e:
            self.logger.error(f"Kokoro generation failed: {e}", exc_info=True)
            raise
