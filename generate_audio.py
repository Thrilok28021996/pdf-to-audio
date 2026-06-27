"""
Generate audiobook audio from extracted text files.

Supported TTS models:
  - qwen3   (default) — good long-form consistency, voice cloning
  - voxtral           — best quality, MLX native, preset voices only
  - f5                — stable narration, voice cloning
  - kokoro            — fastest, multiple built-in voices

Pipeline:
    1. python clean.py book.pdf / book.epub
    2. python generate_audio.py extracted_pdf/BookName/
    3. python combine_audio.py extracted_pdf/BookName/audio/
"""
import argparse
import os
import re
import sys
import warnings
from pathlib import Path
from typing import List, Optional

try:
    import psutil as _psutil
    _PROC = _psutil.Process()
    def _rss_mb() -> float:
        return _PROC.memory_info().rss / 1024 / 1024
except ImportError:
    def _rss_mb() -> float:
        return 0.0

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="torch")
warnings.filterwarnings("ignore", message="PySoundFile failed")
warnings.filterwarnings("ignore", message=".*audioread.*")

import numpy as np
import soundfile as sf
import librosa

from config import AudioConfig
from logger_config import setup_logging, get_logger
from text_normalizer import normalize_text
from utils import normalize_audio, rms_normalize_chunk, read_text_file, clear_device_cache

SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
PARAGRAPH_SPLIT = re.compile(r"\n\s*\n")
WORD_SPLIT = re.compile(r"\s+")


def split_into_chunks(text: str, max_words: int) -> List[tuple]:
    """Split text into sentence-aware chunks under max_words.

    Returns list of (chunk_text, is_paragraph_end) tuples.
    """
    paragraphs = PARAGRAPH_SPLIT.split(text.strip())
    chunks: List[tuple] = []

    for p_idx, paragraph in enumerate(paragraphs):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        sentences = SENTENCE_SPLIT.split(paragraph)
        current: List[str] = []
        count = 0
        is_last_para = p_idx == len(paragraphs) - 1

        for s_idx, sentence in enumerate(sentences):
            sentence = sentence.strip()
            if not sentence:
                continue
            words = WORD_SPLIT.split(sentence)
            n = len(words)
            is_last_sentence = s_idx == len(sentences) - 1

            if n > max_words:
                if current:
                    chunks.append((" ".join(current), False))
                    current = []
                    count = 0
                for w_start in range(0, n, max_words):
                    sub = " ".join(words[w_start:w_start + max_words])
                    is_last_sub = w_start + max_words >= n
                    chunks.append((sub, is_last_sentence and is_last_sub and not is_last_para))
                continue

            if count + n > max_words and current:
                chunks.append((" ".join(current), False))
                current = [sentence]
                count = n
            else:
                current.append(sentence)
                count += n

            if is_last_sentence and current:
                chunks.append((" ".join(current), not is_last_para))
                current = []
                count = 0

    return chunks


def load_wrapper(model_name: str, voice_name: str,
                 reference_audio: Optional[str], reference_text: Optional[str],
                 device: Optional[str], instruct: Optional[str] = None,
                 tts_temperature: float = 0.7):
    """Instantiate and load the chosen TTS wrapper."""
    model_name = model_name.lower()

    if model_name == "qwen3":
        from qwen3_tts_wrapper import Qwen3TTSWrapper
        wrapper = Qwen3TTSWrapper(
            device=device,
            speaker=voice_name,
            instruct=instruct,
            reference_audio=reference_audio,
            reference_text=reference_text,
            temperature=tts_temperature,
        )
        if not wrapper.load_model():
            raise RuntimeError("Failed to load Qwen3-TTS")
        return wrapper

    if model_name == "f5":
        from f5_audio_wrapper import F5AudioWrapper
        wrapper = F5AudioWrapper(
            quantize=4,
            reference_audio=reference_audio,
            reference_text=reference_text,
        )
        if not wrapper.load_model():
            raise RuntimeError("Failed to load F5-TTS")
        return wrapper

    if model_name == "kokoro":
        from kokoro_audio_wrapper import KokoroAudioWrapper
        wrapper = KokoroAudioWrapper(device=device, voice_name=voice_name)
        if not wrapper.load_model():
            raise RuntimeError("Failed to load Kokoro")
        return wrapper

    if model_name == "voxtral":
        from voxtral_tts_wrapper import VoxtralTTSWrapper
        wrapper = VoxtralTTSWrapper(
            device=device,
            voice=voice_name,
            reference_audio=reference_audio,
            reference_text=reference_text,
        )
        if not wrapper.load_model():
            raise RuntimeError("Failed to load Voxtral")
        return wrapper

    raise ValueError(f"Unknown model: {model_name}")


def generate_for_model(wrapper, model_name: str, chunk: str) -> np.ndarray:
    """Dispatch generation to the correct wrapper."""
    if model_name in ("qwen3", "kokoro", "voxtral"):
        return wrapper.generate_audio(chunk)
    if model_name == "f5":
        return wrapper.generate_audio(chunk, temperature=AudioConfig.TEMPERATURE)
    raise ValueError(f"Unknown model: {model_name}")


def time_stretch(audio: np.ndarray, speed: float) -> np.ndarray:
    """Pitch-preserving speed adjustment."""
    if speed == 1.0:
        return audio
    return librosa.effects.time_stretch(audio.astype(np.float32), rate=speed)


def generate_chapter(text_file: Path, wrapper, model_name: str,
                     output_dir: Path, voice_key: str,
                     max_words: int, speed: float, force: bool, logger) -> bool:
    """Generate audio for one text file — chunk, cache, concatenate."""
    output_path = output_dir / f"{text_file.stem}.wav"
    if output_path.exists() and not force:
        logger.info(f"{text_file.stem}.wav exists, skipping")
        return True

    if output_path.exists() and force:
        output_path.unlink()

    text = read_text_file(text_file).strip()
    if not text:
        logger.warning(f"{text_file.stem} is empty")
        return False

    text = normalize_text(text)
    chunks = split_into_chunks(text, max_words)
    logger.info(f"{text_file.stem}: {len(text.split())} words, {len(chunks)} chunks")

    chunk_dir = output_dir / f"{text_file.stem}_chunks"
    fingerprint_path = chunk_dir / ".fingerprint"

    # Invalidate cache if voice/model changed since last run
    if chunk_dir.exists() and not force:
        stored = fingerprint_path.read_text().strip() if fingerprint_path.exists() else ""
        if stored != voice_key:
            logger.info(
                f"Voice changed ({stored!r} → {voice_key!r}), clearing cached chunks"
            )
            for f in chunk_dir.glob("chunk_*.wav"):
                f.unlink()
            fingerprint_path.unlink(missing_ok=True)

    if force and chunk_dir.exists():
        for f in chunk_dir.glob("chunk_*.wav"):
            f.unlink()
        fingerprint_path.unlink(missing_ok=True)

    chunk_dir.mkdir(exist_ok=True)
    fingerprint_path.write_text(voice_key)

    para_flags: List[bool] = []
    failed = 0
    fallback_sr = wrapper.sample_rate

    logger.debug(f"RAM before generation: {_rss_mb():.0f} MB")

    # Generate phase: write each chunk to disk, don't hold audio in RAM
    for idx, (chunk, is_para_end) in enumerate(chunks, 1):
        chunk_path = chunk_dir / f"chunk_{idx:04d}.wav"
        para_flags.append(is_para_end)

        if chunk_path.exists():
            continue

        try:
            logger.info(f"  chunk {idx}/{len(chunks)} ({len(chunk.split())} words) | RAM: {_rss_mb():.0f} MB")
            audio = generate_for_model(wrapper, model_name, chunk)
            logger.debug(f"  chunk {idx} generated | RAM: {_rss_mb():.0f} MB")
            audio = time_stretch(audio, speed)
            audio = rms_normalize_chunk(audio)
            sf.write(str(chunk_path), audio.astype(np.float32),
                     wrapper.sample_rate, subtype="FLOAT")
            del audio
            clear_device_cache(wrapper.device)
        except Exception as e:
            logger.error(f"  chunk {idx} failed: {e}")
            # Write silence so concat phase can always read from disk
            sf.write(str(chunk_path),
                     np.zeros(int(fallback_sr * 0.5), dtype=np.float32),
                     fallback_sr, subtype="FLOAT")
            failed += 1

    if failed:
        logger.warning(f"{failed}/{len(chunks)} chunks failed for {text_file.stem}")

    logger.debug(f"RAM before concat: {_rss_mb():.0f} MB")

    # Read sr from the first chunk on disk — authoritative after generation.
    _probe, sr = sf.read(str(chunk_dir / "chunk_0001.wav"), dtype="float32")
    del _probe

    # Concat phase: stream from disk, build one combined array, then normalize
    sentence_gap = np.zeros(int(sr * AudioConfig.SILENCE_GAP_SECONDS), dtype=np.float32)
    para_gap = np.zeros(int(sr * AudioConfig.SILENCE_GAP_SECONDS * 2), dtype=np.float32)

    parts: List[np.ndarray] = []
    for i in range(len(chunks)):
        chunk_path = chunk_dir / f"chunk_{i + 1:04d}.wav"
        data, _ = sf.read(str(chunk_path), dtype="float32")
        parts.append(data)
        if i < len(chunks) - 1:
            parts.append(para_gap if para_flags[i] else sentence_gap)

    combined = np.concatenate(parts)
    del parts  # free chunk arrays before allocating int16
    logger.debug(f"RAM after concat, before normalize: {_rss_mb():.0f} MB")

    final = normalize_audio(combined, sample_rate=sr)
    del combined
    sf.write(str(output_path), final, sr)
    duration = len(final) / sr
    logger.info(f"Saved {output_path.name} ({duration:.1f}s, {duration/60:.1f} min)")
    logger.debug(f"RAM after save: {_rss_mb():.0f} MB")
    return failed == 0


def main() -> int:
    setup_logging()
    logger = get_logger(__name__)

    parser = argparse.ArgumentParser(
        description="Generate audiobook from extracted text — Qwen3-TTS / F5 / Kokoro"
    )
    parser.add_argument("input", type=str,
                        help="Directory of .txt files OR a single .txt file")
    parser.add_argument("--model", default="qwen3",
                        choices=["qwen3", "f5", "kokoro", "voxtral"],
                        help="TTS model (default: qwen3)")
    parser.add_argument("--voice-name", default="Chelsie",
                        help="Voice name: Qwen3 (Chelsie), Kokoro voice, or Voxtral preset (casual_female, cheerful_female, neutral_female, ...)")
    parser.add_argument("--reference-audio", default=None,
                        help="Voice-clone reference audio path")
    parser.add_argument("--reference-text", default=None,
                        help="Transcript of reference audio (required for Qwen3 cloning)")
    parser.add_argument("--instruct", default=None,
                        help="Qwen3 style prompt (default: built-in calm narrator prompt)")
    parser.add_argument("--audio-dir", default="audio",
                        help="Output subdir name (default: audio)")
    parser.add_argument("--device", default="cpu",
                        choices=["cpu", "cuda", "mps"],
                        help="Device (default: cpu — MPS causes memory bloat on 14GB Mac)")
    parser.add_argument("--max-words", type=int, default=None,
                        help="Max words per chunk (default: model-appropriate)")
    parser.add_argument("--tts-temperature", type=float, default=0.3,
                        help="Qwen3 sampling temperature 0.0-1.0 (default: 0.3 — low drift; do NOT use 0.0, greedy collapses long chunks into silence)")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="Playback speed 0.5-1.5 (default: 1.0)")
    parser.add_argument("--force", action="store_true",
                        help="Delete cached chunks and regenerate from scratch")

    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        logger.error(f"Input not found: {input_path}")
        return 1

    default_max_words = {"qwen3": 100, "f5": 200, "kokoro": 150, "voxtral": 200}
    max_words = args.max_words or default_max_words[args.model]

    # Fingerprint identifies the voice config used to generate chunks.
    # Any change invalidates the cache so chunks from different voices never mix.
    ref_key = Path(args.reference_audio).name if args.reference_audio else "default"
    voice_key = f"{args.model}:{args.voice_name}:{ref_key}"

    logger.info(f"Model: {args.model}  |  voice: {args.voice_name}  |  max_words: {max_words}")

    try:
        wrapper = load_wrapper(
            args.model, args.voice_name,
            args.reference_audio, args.reference_text,
            args.device, instruct=args.instruct,
            tts_temperature=args.tts_temperature,
        )
    except Exception as e:
        logger.error(f"Model load failed: {e}")
        return 1

    if input_path.is_file():
        text_files = [input_path]
        output_dir = input_path.parent / args.audio_dir
    else:
        text_files = sorted(f for f in input_path.iterdir()
                            if f.is_file() and f.suffix == ".txt")
        output_dir = input_path / args.audio_dir

    if not text_files:
        logger.error(f"No .txt files in {input_path}")
        return 1

    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Output: {output_dir}")

    success = 0
    for i, f in enumerate(text_files, 1):
        logger.info(f"--- {i}/{len(text_files)}: {f.name} ---")
        if generate_chapter(f, wrapper, args.model, output_dir, voice_key,
                            max_words, args.speed, args.force, logger):
            success += 1
        clear_device_cache(wrapper.device)

    logger.info(f"Done: {success}/{len(text_files)} files")
    return 0 if success == len(text_files) else 1


if __name__ == "__main__":
    sys.exit(main())
