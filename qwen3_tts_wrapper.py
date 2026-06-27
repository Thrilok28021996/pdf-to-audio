"""
Qwen3-TTS wrapper using mlx-audio (Apple MLX native backend).

Memory: ~1.5 GB (0.6B) vs 15+ GB with PyTorch/MPS.
Install: pip install mlx-audio

Voice consistency modes:
  1. Default  — voice prefix only ("Chelsie: <text>"). Low temperature (~0.3) keeps
               tone consistent; do NOT use temperature 0 — greedy decoding makes the
               model collapse long chunks into silence. Voice can still drift somewhat.
  2. Cloning  — provide --reference-audio + --reference-text. A zeroprompt (audio
               token prefix) is prepended to every chunk, anchoring the voice.
               This is the recommended mode for consistent narration.

Degenerate-output guard: the model intermittently fails to emit an end token and runs
to the max_tokens cap (silence/junk). generate_audio() detects this and retries with a
fresh seed, then splits the chunk and recurses before failing loud. Smaller chunks
(max_words ~100) terminate far more reliably, so generate_audio.py defaults qwen3 to 100.
"""
import subprocess
import tempfile
from typing import Optional

import numpy as np

try:
    import mlx.core as mx
    from mlx_audio.tts.utils import load_model as mlx_load_model
    MLX_AUDIO_AVAILABLE = True
except ImportError:
    MLX_AUDIO_AVAILABLE = False

from logger_config import get_logger

DEFAULT_MODEL = "mlx-community/Qwen3-TTS-12Hz-0.6B-Base-bf16"

SPEAKERS = {
    "chelsie": "Chelsie",
    "eric":    "Eric",
    "ethan":   "Ethan",
    "jessica": "Jessica",
    "madison": "Madison",
    "lucas":   "Lucas",
    "emily":   "Emily",
}
DEFAULT_SPEAKER = "Chelsie"


class Qwen3TTSWrapper:

    # mlx Qwen3-TTS intermittently fails to emit an end token and runs to the
    # max_tokens cap, padding with silence/junk (pure silence at temperature 0).
    # These thresholds detect that and trigger a reseed retry.
    MAX_TOKENS = 2000
    _CAP_SECONDS = MAX_TOKENS / 12.5      # ~12.5 audio tokens/sec → 160s cap
    _TERMINATE_MAX_S = 110                # a clean chunk finishes well under this
    _ABORT_S = 120                        # stop a runaway early to save time
    _SILENCE_PEAK = 0.02                  # below this the chunk is silent

    def __init__(
        self,
        device: Optional[str] = None,
        speaker: str = DEFAULT_SPEAKER,
        instruct: Optional[str] = None,
        reference_audio: Optional[str] = None,
        reference_text: Optional[str] = None,
        model_id: str = DEFAULT_MODEL,
        temperature: float = 0.7,
        max_retries: int = 6,
    ) -> None:
        self.logger = get_logger(__name__)

        if not MLX_AUDIO_AVAILABLE:
            raise ImportError("mlx-audio not installed. Run: pip install mlx-audio")

        self.device = "mlx"
        self.speaker = SPEAKERS.get(speaker.lower(), speaker)
        self.model_id = model_id
        self.model = None
        self.sample_rate = 24000
        self.reference_audio = reference_audio
        self.reference_text = reference_text
        self._ref_wav: Optional[str] = None
        self.temperature = temperature
        self.max_retries = max_retries

        if instruct:
            self.logger.warning("--instruct not supported by Qwen3-TTS Base. Ignored.")
        if device and device not in ("cpu", None):
            self.logger.info("Device arg ignored — mlx-audio manages device automatically.")
        if reference_audio and not reference_text:
            self.logger.warning(
                "--reference-text missing. Voice cloning needs both "
                "--reference-audio and --reference-text for best results."
            )

        mode = "clone" if reference_audio else f"prefix({self.speaker})"
        self.logger.info(f"Qwen3TTSWrapper init: model={model_id}, mode={mode}")

    def _ensure_wav(self, path: str) -> str:
        """Convert any audio format to 24 kHz mono PCM WAV via ffmpeg."""
        out = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
        subprocess.run(
            ["ffmpeg", "-y", "-i", path, "-ar", "24000", "-ac", "1", out],
            check=True, capture_output=True,
        )
        self.logger.info(f"Reference audio converted → {out}")
        return out

    def load_model(self) -> bool:
        try:
            self.logger.info(f"Loading {self.model_id} via mlx-audio...")
            self.model = mlx_load_model(self.model_id)

            if self.reference_audio:
                self._ref_wav = self._ensure_wav(self.reference_audio)
                self.logger.info("Reference audio ready for voice cloning.")

            self.logger.info("Qwen3-TTS (MLX) ready")
            return True
        except Exception as e:
            self.logger.error(f"Failed to load Qwen3-TTS: {e}", exc_info=True)
            return False

    def _generate_once(self, text: str, seed: int) -> np.ndarray:
        """One generation pass. Aborts early if it runs away past _ABORT_S."""
        mx.random.seed(seed)
        kwargs = dict(
            text=text,
            voice=self.speaker,
            max_tokens=self.MAX_TOKENS,
            temperature=self.temperature,
            top_p=0.9,
            repetition_penalty=1.1,
            verbose=False,
        )
        # When reference audio is supplied, pass it so mlx-audio builds a
        # zeroprompt (audio token prefix) that anchors the voice for this chunk.
        if self._ref_wav and self.reference_text:
            kwargs["ref_audio"] = self._ref_wav
            kwargs["ref_text"] = self.reference_text

        abort_samples = int(self.sample_rate * self._ABORT_S)
        segments, total = [], 0
        for result in self.model.generate(**kwargs):
            self.sample_rate = result.sample_rate
            seg = np.array(result.audio, dtype=np.float32)
            segments.append(seg)
            total += len(seg)
            if total > abort_samples:  # runaway — no clean chunk is this long
                break
        if not segments:
            raise RuntimeError("No audio generated")
        return np.concatenate(segments).astype(np.float32)

    def _is_degenerate(self, audio: np.ndarray) -> bool:
        dur = len(audio) / self.sample_rate
        peak = float(np.abs(audio).max()) if audio.size else 0.0
        return peak < self._SILENCE_PEAK or dur >= self._TERMINATE_MAX_S

    def generate_audio(self, text: str, _depth: int = 0) -> np.ndarray:
        if not text or not text.strip():
            raise ValueError("Text cannot be empty")
        if not self.model and not self.load_model():
            raise RuntimeError("Failed to load Qwen3-TTS")

        # Collapse newlines — mlx-audio splits on '\n' internally and would
        # treat each line as a separate segment with independent sampling.
        text = " ".join(text.split())

        # Retry with a fresh seed: generation is stochastic at temperature>0, so a
        # degenerate (silent/runaway) draw usually clears on a different seed.
        best = None
        for attempt in range(self.max_retries):
            try:
                audio = self._generate_once(text, seed=42 + attempt)
            except Exception as e:
                self.logger.error(f"Qwen3-TTS generation failed: {e}", exc_info=True)
                raise
            if not self._is_degenerate(audio):
                return audio
            if best is None or len(audio) < len(best):
                best = audio
            self.logger.warning(
                f"degenerate generation (dur={len(audio)/self.sample_rate:.0f}s) "
                f"attempt {attempt + 1}/{self.max_retries}, depth {_depth}"
            )

        # Retries exhausted. Smaller chunks terminate far more reliably, so split
        # the text in half and recurse once before giving up.
        words = text.split()
        if _depth < 2 and len(words) >= 40:
            mid = len(words) // 2
            self.logger.warning(f"splitting {len(words)}w chunk and recursing (depth {_depth})")
            left = self.generate_audio(" ".join(words[:mid]), _depth + 1)
            right = self.generate_audio(" ".join(words[mid:]), _depth + 1)
            return np.concatenate([left, right])

        # Too small to split further — fail loud (caller logs + counts it failed).
        raise RuntimeError(
            f"Qwen3 could not produce clean audio after {self.max_retries} retries "
            f"and splitting: {text[:60]!r}..."
        )
