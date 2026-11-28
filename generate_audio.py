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
import hashlib
import json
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

from config import AudioConfig, ModelConfig
from logger_config import setup_logging, get_logger
from text_normalizer import normalize_text
from utils import assemble_chapter, rms_normalize_chunk, read_text_file, clear_device_cache

SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
PARAGRAPH_SPLIT = re.compile(r"\n\s*\n")
WORD_SPLIT = re.compile(r"\s+")

VOICES_FILE = Path(__file__).parent / "voices.json"


def load_voice_profile(name: str, logger) -> dict:
    """Load a named voice from voices.json.

    Profile schema (all keys optional except reference_audio/reference_text
    when you actually want cloning):
        model, voice_name, reference_audio, reference_text, speed, description

    Relative reference_audio paths resolve against the repo root, so profiles
    keep working no matter which directory you launch from.
    """
    if not VOICES_FILE.exists():
        raise FileNotFoundError(f"{VOICES_FILE.name} not found next to generate_audio.py")
    profiles = json.loads(VOICES_FILE.read_text(encoding="utf-8"))
    if name not in profiles:
        raise KeyError(
            f"Unknown voice profile {name!r}. Available: {', '.join(sorted(profiles))}"
        )
    profile = dict(profiles[name])
    profile.pop("description", None)
    if profile.get("reference_audio"):
        ref = Path(profile["reference_audio"]).expanduser()
        if not ref.is_absolute():
            ref = VOICES_FILE.parent / ref
        profile["reference_audio"] = str(ref)
        logger.info(f"  reference: {ref}")
    return profile


SCENE_BREAK = re.compile(r"(?:\n\s*){2,}")


def split_into_chunks(text: str, max_words: int,
                      min_words: Optional[int] = None) -> List[tuple]:
    """Split text into sentence-aware chunks under max_words.

    Returns (chunk_text, boundary_kind) tuples, where boundary_kind describes the
    join that follows the chunk and drives the pause length at assembly:
        "comma"      mid-sentence split (a sentence longer than max_words)
        "sentence"   more sentences follow in the same paragraph
        "paragraph"  paragraph ends
        "scene"      paragraph ends and a section break follows
        "none"       last chunk

    min_words merges very short chunks forward (dialogue beats like "Yes!" otherwise
    become their own model call followed by a full paragraph pause).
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
        # A section break is a short ornament/heading-like line. Strip closing
        # quotes first — '"Why?"' ends in a quote, not in punctuation, and used to
        # be misclassified as a scene break (1.8 s pause after one word).
        core = paragraph.strip().strip('"\'“”‘’')
        is_scene = (not is_last_para and len(paragraph.split()) <= 6
                    and not re.search(r"[.!?,;:—–-]$", core))

        for s_idx, sentence in enumerate(sentences):
            sentence = sentence.strip()
            if not sentence:
                continue
            words = WORD_SPLIT.split(sentence)
            n = len(words)
            is_last_sentence = s_idx == len(sentences) - 1

            if n > max_words:
                if current:
                    chunks.append((" ".join(current), "sentence"))
                    current = []
                    count = 0
                for w_start in range(0, n, max_words):
                    sub = " ".join(words[w_start:w_start + max_words])
                    is_last_sub = w_start + max_words >= n
                    if not is_last_sub:
                        kind = "comma"
                    elif is_last_sentence:
                        kind = "none" if is_last_para else ("scene" if is_scene else "paragraph")
                    else:
                        kind = "sentence"
                    chunks.append((sub, kind))
                continue

            if count + n > max_words and current:
                chunks.append((" ".join(current), "sentence"))
                current = [sentence]
                count = n
            else:
                current.append(sentence)
                count += n

            if is_last_sentence and current:
                kind = "none" if is_last_para else ("scene" if is_scene else "paragraph")
                chunks.append((" ".join(current), kind))
                current = []
                count = 0

    if not chunks:
        return chunks

    # Merge short chunks forward: a 1-word dialogue beat should not cost its own
    # generation plus a 1 s paragraph pause. The merged chunk keeps the *later*
    # boundary, since the pause now happens inside one chunk.
    if min_words and min_words > 0:
        merged: List[tuple] = []
        buf_text, buf_kind = None, None
        for chunk_text, kind in chunks:
            if buf_text is None:
                buf_text, buf_kind = chunk_text, kind
                continue
            if (len(buf_text.split()) < min_words
                    and len(buf_text.split()) + len(chunk_text.split()) <= max_words):
                buf_text = f"{buf_text} {chunk_text}"
                buf_kind = kind
            else:
                merged.append((buf_text, buf_kind))
                buf_text, buf_kind = chunk_text, kind
        if buf_text is not None:
            merged.append((buf_text, buf_kind))
        chunks = merged

    chunks[-1] = (chunks[-1][0], "none")
    return chunks


def load_wrapper(model_name: str, voice_name: str,
                 reference_audio: Optional[str], reference_text: Optional[str],
                 device: Optional[str], instruct: Optional[str] = None,
                 tts_temperature: float = 0.7,
                 f5_pace: float = 1.0,
                 ref_mode: str = "icl",
                 speed: float = 1.0):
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
            ref_mode=ref_mode,
        )
        if not wrapper.load_model():
            raise RuntimeError("Failed to load Qwen3-TTS")
        return wrapper

    if model_name == "f5":
        from f5_audio_wrapper import F5AudioWrapper
        wrapper = F5AudioWrapper(
            quantize=ModelConfig.F5_QUANTIZATION,
            reference_audio=reference_audio,
            reference_text=reference_text,
            pace=f5_pace,
        )
        if not wrapper.load_model():
            raise RuntimeError("Failed to load F5-TTS")
        return wrapper

    if model_name == "zonos":
        from zonos_tts_wrapper import ZonosTTSWrapper
        wrapper = ZonosTTSWrapper(
            reference_audio=reference_audio,
            reference_text=reference_text,
            speed=speed,
            temperature=max(0.3, tts_temperature),
        )
        if not wrapper.load_model():
            raise RuntimeError("Failed to load ZONOS3-Mini")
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
    if model_name in ("qwen3", "zonos", "kokoro", "voxtral"):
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
    """Generate audio for one text file — chunk, cache, then assemble from disk."""
    output_path = output_dir / f"{text_file.stem}.wav"
    chunk_dir = output_dir / f"{text_file.stem}_chunks"
    fingerprint_path = chunk_dir / ".fingerprint"

    if output_path.exists() and not force:
        stored = fingerprint_path.read_text().strip() if fingerprint_path.exists() else ""
        if stored and stored != voice_key:
            logger.warning(
                f"{text_file.stem}.wav exists but was generated with different "
                f"settings (voice/speed/temperature changed). Keeping it — "
                f"re-run with --force to regenerate."
            )
        logger.info(f"{text_file.stem}.wav exists, skipping")
        return True

    if output_path.exists() and force:
        output_path.unlink()

    text = read_text_file(text_file).strip()
    if not text:
        logger.warning(f"{text_file.stem} is empty")
        return False

    text = normalize_text(text)
    chunks = split_into_chunks(text, max_words,
                               min_words=AudioConfig.MIN_CHUNK_WORDS or max_words // 5)
    logger.info(f"{text_file.stem}: {len(text.split())} words, {len(chunks)} chunks")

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

    para_flags: List[str] = []  # boundary kind after each chunk
    failed = 0
    fallback_sr = wrapper.sample_rate

    logger.debug(f"RAM before generation: {_rss_mb():.0f} MB")

    # Generate phase: write each chunk to disk, don't hold audio in RAM
    for idx, (chunk, boundary) in enumerate(chunks, 1):
        chunk_path = chunk_dir / f"chunk_{idx:04d}.wav"
        para_flags.append(boundary or "sentence")

        if chunk_path.exists():
            continue

        try:
            logger.info(f"  chunk {idx}/{len(chunks)} ({len(chunk.split())} words) | RAM: {_rss_mb():.0f} MB")
            audio = generate_for_model(wrapper, model_name, chunk)
            logger.debug(f"  chunk {idx} generated | RAM: {_rss_mb():.0f} MB")
            # ZONOS3 applies speed inside the model; time-stretching again would
            # stack a second slowdown on top.
            if not getattr(wrapper, "native_speed", False):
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

    # Concat phase: stream every chunk through a bounded buffer instead of
    # building the whole chapter in RAM (a 1-hour chapter would otherwise cost
    # ~700 MB of float32 next to a 5 GB F5 model).
    chunk_paths = [chunk_dir / f"chunk_{i + 1:04d}.wav" for i in range(len(chunks))]
    duration = assemble_chapter(
        chunk_paths, para_flags, output_path, sample_rate=sr,
        bridge_ms=AudioConfig.BRIDGE_MS,
    )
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
    parser.add_argument("--model", default=None,
                        choices=["qwen3", "zonos", "f5", "kokoro", "voxtral"],
                        help="TTS model (default: qwen3)")
    parser.add_argument("--voice-profile", default=None,
                        help="Named voice from voices.json (model + reference clip + "
                             "transcript + speed in one flag). Explicit flags win.")
    parser.add_argument("--voice-name", default=None,
                        help="Voice name: Qwen3 (Chelsie), Kokoro voice, or Voxtral preset "
                             "(casual_female, cheerful_female, neutral_female, ...)")
    parser.add_argument("--reference-audio", default=None,
                        help="Voice-clone reference audio path (qwen3 / f5)")
    parser.add_argument("--reference-text", default=None,
                        help="Exact transcript of the reference clip — required for "
                             "cloning unless --ref-mode xvector")
    parser.add_argument("--ref-mode", default="icl", choices=["icl", "xvector"],
                        help="qwen3 cloning interface: icl (ref audio + transcript, "
                             "closest timbre) or xvector (speaker embedding only, better "
                             "prosody, no transcript). Default: icl")
    parser.add_argument("--instruct", default=None,
                        help="Qwen3 style prompt (default: built-in calm narrator prompt)")
    parser.add_argument("--audio-dir", default="audio",
                        help="Output subdir name (default: audio)")
    parser.add_argument("--device", default=None,
                        choices=["cpu", "cuda", "mps"],
                        help="PyTorch device for qwen3/kokoro (default: cpu). Ignored for f5/voxtral — those are MLX-native.")
    parser.add_argument("--max-words", type=int, default=None,
                        help="Max words per chunk (default: model-appropriate)")
    parser.add_argument("--tts-temperature", type=float, default=None,
                        help="Qwen3 sampling temperature 0.0-1.0 (default: 0.3 — low drift; "
                             "do NOT use 0.0, greedy collapses long chunks into silence). "
                             "0.5-0.55 adds audible pitch micro-variation")
    parser.add_argument("--speed", type=float, default=None,
                        help="Playback speed 0.5-1.5 (default: 1.0; f5 already narrates "
                             "at F5_PACE=0.78 internally)")
    parser.add_argument("--force", action="store_true",
                        help="Delete cached chunks and regenerate from scratch")
    parser.add_argument("--skip", action="append", default=None, metavar="FILE",
                        help="Skip this .txt filename when the input is a directory "
                             "(repeatable), e.g. --skip characters.txt")

    args = parser.parse_args()

    # --- Voice profile resolution: explicit flags beat the profile. ---
    profile = {}
    if args.voice_profile:
        try:
            profile = load_voice_profile(args.voice_profile, logger)
        except (FileNotFoundError, KeyError, json.JSONDecodeError) as e:
            logger.error(f"Voice profile load failed: {e}")
            return 1
        logger.info(f"Voice profile: {args.voice_profile}")

    def _pick(cli_value, key, default):
        if cli_value is not None:
            return cli_value
        return profile.get(key, default)

    args.model = _pick(args.model, "model", "qwen3")
    args.voice_name = _pick(args.voice_name, "voice_name", "Chelsie")
    args.reference_audio = _pick(args.reference_audio, "reference_audio", None)
    args.reference_text = _pick(args.reference_text, "reference_text", None)
    args.speed = _pick(args.speed, "speed", 1.0)
    args.tts_temperature = _pick(args.tts_temperature, "temperature", 0.3)

    # --- Cloning preflight: fail before a book-long run, not during it. ---
    if args.reference_audio:
        ref = Path(args.reference_audio).expanduser()
        if not ref.is_file():
            logger.error(f"Reference audio not found: {ref}")
            return 1
        args.reference_audio = str(ref)
        if args.model == "voxtral":
            logger.error(
                "Voxtral cannot clone a voice (mlx-audio port ignores reference "
                "audio). Use --model qwen3 (~1.5 GB) or --model f5 (~5 GB)."
            )
            return 1
        # Who needs a transcript: qwen3's ICL prompt and F5's target conditioning.
        # ZONOS3 clones from the audio alone, so it must not be blocked.
        needs_transcript = (
            (args.model == "qwen3" and args.ref_mode == "icl") or args.model == "f5"
        )
        if needs_transcript and not args.reference_text:
            logger.error(
                "--reference-text is required with --reference-audio in icl mode: it "
                "is the exact transcript of the clip. Without it the clone drifts to "
                "a generic voice and the run is wasted. Pass --ref-mode xvector to "
                "condition on a speaker embedding instead (no transcript needed)."
            )
            return 1
        logger.info(f"Voice cloning ON ({args.ref_mode}) — reference: {ref.name} "
                    f"({len((args.reference_text or '').split())} word transcript)")

    # MLX-native models ignore device; PyTorch models default to cpu
    _torch_models = {"qwen3", "kokoro"}
    args.device = args.device if args.model in _torch_models else None
    if args.model in _torch_models and args.device is None:
        args.device = "cpu"

    # F5 already narrates at F5_PACE internally. Only hand pacing to the model
    # when --speed is untouched, otherwise time_stretch would stack a second
    # slowdown on top (0.78 × 0.78 ≈ 0.6× — unusably slow).
    f5_pace = ModelConfig.F5_PACE if args.model == "f5" and args.speed == 1.0 else 1.0

    input_path = Path(args.input)
    if not input_path.exists():
        logger.error(f"Input not found: {input_path}")
        return 1

    default_max_words = {"qwen3": 100, "zonos": 120, "f5": 200, "kokoro": 150, "voxtral": 200}
    max_words = args.max_words or default_max_words[args.model]

    # Fingerprint identifies everything that shapes a chunk's audio. Any change
    # invalidates the cache so chunks from different settings never mix.
    ref_key = Path(args.reference_audio).name if args.reference_audio else "default"
    ref_hash = hashlib.sha1(
        (args.reference_text or "").encode("utf-8")
    ).hexdigest()[:8]
    voice_key = (
        f"{args.model}:{args.voice_name}:{ref_key}:{ref_hash}:{args.ref_mode}:"
        f"speed={args.speed}:temp={args.tts_temperature}:"
        f"pace={f5_pace}:words={max_words}"
    )

    logger.info(f"Model: {args.model}  |  voice: {args.voice_name}  |  "
                f"max_words: {max_words}  |  speed: {args.speed}")

    try:
        wrapper = load_wrapper(
            args.model, args.voice_name,
            args.reference_audio, args.reference_text,
            args.device, instruct=args.instruct,
            tts_temperature=args.tts_temperature,
            f5_pace=f5_pace,
            ref_mode=args.ref_mode,
            speed=args.speed,
        )
    except Exception as e:
        logger.error(f"Model load failed: {e}")
        return 1

    if input_path.is_file():
        text_files = [input_path]
        output_dir = input_path.parent / args.audio_dir
    else:
        skip = set(args.skip or [])
        text_files = sorted(f for f in input_path.iterdir()
                            if f.is_file() and f.suffix == ".txt" and f.name not in skip)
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
