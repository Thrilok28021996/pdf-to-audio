"""
Generate audiobook audio from extracted text files.

Unified generator supporting three TTS models:
  - chatterbox (default) — best natural narration, emotion control
  - f5             — stable long-form, voice cloning
  - kokoro         — fastest, multiple voices

Pipeline:
    1. python clean.py book.pdf                               # extract text
    2. python generate_audio.py extracted_pdf/BookName/       # generate audio
    3. python combine_audio.py extracted_pdf/BookName/audio/  # combine
"""
import argparse
import os
import re
import sys
from pathlib import Path
from typing import List, Optional

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import soundfile as sf
import librosa

from config import AudioConfig
from logger_config import setup_logging, get_logger
from utils import normalize_audio, read_text_file

SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def split_into_chunks(text: str, max_words: int) -> List[str]:
    """Split text into sentence-aware chunks under max_words."""
    sentences = SENTENCE_SPLIT.split(text.strip())
    chunks: List[str] = []
    current: List[str] = []
    count = 0

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        n = len(sentence.split())
        if count + n > max_words and current:
            chunks.append(" ".join(current))
            current = [sentence]
            count = n
        else:
            current.append(sentence)
            count += n

    if current:
        chunks.append(" ".join(current))
    return chunks


def load_wrapper(model_name: str, voice_gender: str, voice_name: str,
                 reference_audio: Optional[str], device: Optional[str],
                 exaggeration: float = 0.35, cfg_weight: float = 0.3):
    """Instantiate and load the chosen TTS wrapper."""
    model_name = model_name.lower()

    if model_name == "chatterbox":
        from chatterbox_audio_wrapper import ChatterboxAudioWrapper
        wrapper = ChatterboxAudioWrapper(
            device=device, exaggeration=exaggeration, cfg_weight=cfg_weight
        )
        if not wrapper.load_model():
            raise RuntimeError("Failed to load Chatterbox")
        return wrapper

    if model_name == "f5":
        from f5_audio_wrapper import F5AudioWrapper
        wrapper = F5AudioWrapper(voice_gender=voice_gender, quantize=4)
        if not wrapper.load_model():
            raise RuntimeError("Failed to load F5-TTS")
        return wrapper

    if model_name == "kokoro":
        from kokoro_audio_wrapper import KokoroAudioWrapper
        wrapper = KokoroAudioWrapper(device=device, voice_name=voice_name)
        if not wrapper.load_model():
            raise RuntimeError("Failed to load Kokoro")
        return wrapper

    raise ValueError(f"Unknown model: {model_name}")


def generate_for_model(wrapper, model_name: str, chunk: str,
                       reference_audio: Optional[str]) -> np.ndarray:
    """Dispatch generation based on model. Returns float audio."""
    if model_name == "chatterbox":
        return wrapper.generate_audio(chunk, audio_prompt_path=reference_audio)
    if model_name == "f5":
        return wrapper.generate_audio(chunk, temperature=AudioConfig.TEMPERATURE)
    if model_name == "kokoro":
        return wrapper.generate_audio(chunk)
    raise ValueError(f"Unknown model: {model_name}")


def time_stretch(audio: np.ndarray, speed: float) -> np.ndarray:
    """Slow down or speed up audio without changing pitch."""
    if speed == 1.0:
        return audio
    audio_f32 = audio.astype(np.float32)
    stretched = librosa.effects.time_stretch(audio_f32, rate=speed)
    return stretched


def generate_chapter(text_file: Path, wrapper, model_name: str,
                     output_dir: Path, reference_audio: Optional[str],
                     max_words: int, speed: float, logger) -> bool:
    """Generate audio for one text file, chunking + caching + concatenating."""
    output_path = output_dir / f"{text_file.stem}.wav"
    if output_path.exists():
        logger.info(f"{text_file.stem}.wav exists, skipping")
        return True

    text = read_text_file(text_file).strip()
    if not text:
        logger.warning(f"{text_file.stem} is empty")
        return False

    chunks = split_into_chunks(text, max_words)
    logger.info(f"{text_file.stem}: {len(text.split())} words, {len(chunks)} chunks")

    chunk_dir = output_dir / f"{text_file.stem}_chunks"
    chunk_dir.mkdir(exist_ok=True)

    sr = wrapper.sample_rate
    audios: List[np.ndarray] = []
    failed = 0

    for idx, chunk in enumerate(chunks, 1):
        chunk_path = chunk_dir / f"chunk_{idx:04d}.wav"

        if chunk_path.exists():
            data, _ = sf.read(str(chunk_path), dtype="int16")
            audios.append(data)
            continue

        try:
            logger.info(f"  chunk {idx}/{len(chunks)} ({len(chunk.split())} words)")
            audio = generate_for_model(wrapper, model_name, chunk, reference_audio)
            audio = time_stretch(audio, speed)
            normalized = normalize_audio(audio)
            sf.write(str(chunk_path), normalized, sr)
            audios.append(normalized)
        except Exception as e:
            logger.error(f"  chunk {idx} failed: {e}")
            audios.append(np.zeros(int(sr * 0.5), dtype=np.int16))
            failed += 1

    if failed:
        logger.warning(f"{failed}/{len(chunks)} chunks failed for {text_file.stem}")

    gap = np.zeros(int(sr * AudioConfig.SILENCE_GAP_SECONDS), dtype=np.int16)
    parts: List[np.ndarray] = []
    for i, a in enumerate(audios):
        parts.append(a)
        if i < len(audios) - 1:
            parts.append(gap)
    final = np.concatenate(parts)

    sf.write(str(output_path), final, sr)
    duration = len(final) / sr
    logger.info(f"Saved {output_path.name} ({duration:.1f}s, {duration/60:.1f} min)")
    return failed == 0


def main() -> int:
    setup_logging()
    logger = get_logger(__name__)

    parser = argparse.ArgumentParser(
        description="Generate audiobook from extracted text using Chatterbox/F5/Kokoro"
    )
    parser.add_argument("input", type=str,
                        help="Directory of .txt files OR a single .txt file")
    parser.add_argument("--model", default="chatterbox",
                        choices=["chatterbox", "f5", "kokoro"],
                        help="TTS model (default: chatterbox)")
    parser.add_argument("--audio-dir", default="audio",
                        help="Output subdir name inside input dir (default: audio)")
    parser.add_argument("--voice-gender", default="female",
                        choices=["male", "female"],
                        help="F5 voice gender (default: female)")
    parser.add_argument("--voice-name", default="af",
                        help="Kokoro voice name (default: af)")
    parser.add_argument("--reference-audio", default=None,
                        help="Chatterbox/F5 voice-clone reference audio path")
    parser.add_argument("--exaggeration", type=float, default=0.35,
                        help="Chatterbox emotion intensity 0.0-1.0 (default: 0.35 = calm)")
    parser.add_argument("--cfg-weight", type=float, default=0.3,
                        help="Chatterbox guidance weight 0.0-1.0 (default: 0.3 = relaxed)")
    parser.add_argument("--device", default="mps",
                        choices=["cpu", "cuda", "mps"],
                        help="Device (default: mps)")
    parser.add_argument("--max-words", type=int, default=None,
                        help="Max words per chunk (default: model-appropriate)")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="Playback speed 0.5-1.5 (default: 0.9 = slightly slow/calm)")

    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        logger.error(f"Input not found: {input_path}")
        return 1

    # Model-appropriate chunk sizes
    default_max_words = {"chatterbox": 60, "f5": 200, "kokoro": 150}
    max_words = args.max_words or default_max_words[args.model]

    logger.info(f"Model: {args.model}  |  max_words={max_words}  |  speed={args.speed}")

    try:
        wrapper = load_wrapper(
            args.model, args.voice_gender, args.voice_name,
            args.reference_audio, args.device,
            exaggeration=args.exaggeration, cfg_weight=args.cfg_weight,
        )
    except Exception as e:
        logger.error(f"Model load failed: {e}")
        return 1

    # Resolve files + output dir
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
        if generate_chapter(f, wrapper, args.model, output_dir,
                            args.reference_audio, max_words, args.speed, logger):
            success += 1

    logger.info(f"Done: {success}/{len(text_files)} files")
    return 0 if success == len(text_files) else 1


if __name__ == "__main__":
    sys.exit(main())
