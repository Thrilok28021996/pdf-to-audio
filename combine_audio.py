"""
Combine multiple WAV audio files into a single file.

Uses soundfile + numpy — no ffmpeg required.
"""
import argparse
import sys
from pathlib import Path
from typing import List

import numpy as np
import soundfile as sf

from logger_config import setup_logging, get_logger


def combine_audio_files(
    input_dir: str,
    output_file: str = None,
    pattern: str = "*.wav",
) -> str:
    """
    Combine multiple WAV files from a directory into a single audio file.

    Args:
        input_dir: Directory containing WAV files to combine
        output_file: Output file path (default: <input_dir>/combined_audio.wav)
        pattern: File glob pattern to match (default: *.wav)

    Returns:
        Path to the combined audio file

    Raises:
        FileNotFoundError: If input directory doesn't exist
        ValueError: If no audio files found or sample rates differ
    """
    logger = get_logger(__name__)

    input_path = Path(input_dir)
    if not input_path.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    if not input_path.is_dir():
        raise ValueError(f"Path is not a directory: {input_dir}")

    if output_file is None:
        output_file = str(input_path / "combined_audio.wav")
    out_path = Path(output_file)

    # Never fold a previous render back into itself, and skip chunk directories
    # (the glob is non-recursive, but a stale combined_audio.wav is a real risk on
    # a re-run and would silently double the book's length).
    wav_files = [f for f in sorted(input_path.glob(pattern))
                 if f.is_file() and f.resolve() != out_path.resolve()]
    if not wav_files:
        raise ValueError(f"No files matching '{pattern}' found in {input_dir}")

    logger.info(f"Found {len(wav_files)} audio files to combine")

    sample_rate = None
    failed: List[str] = []
    total = 0
    writer = None
    try:
        # Stream chapter by chapter: a 7-hour book is ~2.4 GB as float32 in RAM,
        # which is exactly what this pipeline cannot afford on a 16 GB machine.
        for idx, wav_file in enumerate(wav_files, 1):
            try:
                info = sf.info(str(wav_file))
                if sample_rate is None:
                    sample_rate = info.samplerate
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    writer = sf.SoundFile(str(out_path), "w", samplerate=sample_rate,
                                          channels=info.channels, subtype="PCM_16")
                elif info.samplerate != sample_rate:
                    raise ValueError(
                        f"Sample rate mismatch: {wav_file.name} is {info.samplerate} Hz, "
                        f"expected {sample_rate} Hz"
                    )

                logger.info(f"Appending {idx}/{len(wav_files)}: {wav_file.name} "
                            f"({info.duration/60:.1f} min)")
                data, _ = sf.read(str(wav_file), dtype="float32", always_2d=True)
                writer.write(data)
                total += data.shape[0]
            except Exception as e:
                logger.error(f"Failed to load {wav_file.name}: {e}")
                failed.append(wav_file.name)
    finally:
        if writer is not None:
            writer.close()

    if failed:
        logger.warning(
            f"Failed to load {len(failed)}/{len(wav_files)} files: "
            f"{', '.join(failed)}"
        )
    if not writer or total == 0:
        raise ValueError("No audio could be loaded — all files failed")

    duration = total / sample_rate
    size_mb = out_path.stat().st_size / (1024 * 1024)
    logger.info(f"Saved: {out_path}")
    logger.info(f"  Duration: {duration:.1f}s ({duration / 60:.1f} min)")
    logger.info(f"  Size: {size_mb:.1f} MB")

    return str(out_path)


def main() -> int:
    setup_logging()
    logger = get_logger(__name__)

    parser = argparse.ArgumentParser(
        description="Combine multiple WAV audio files into a single file"
    )
    parser.add_argument(
        "input_dir",
        type=str,
        help="Directory containing WAV files to combine",
    )
    parser.add_argument(
        "-o", "--output",
        type=str,
        default=None,
        help="Output file path (default: <input_dir>/combined_audio.wav)",
    )
    parser.add_argument(
        "-p", "--pattern",
        type=str,
        default="*.wav",
        help="File glob pattern to match (default: *.wav)",
    )

    args = parser.parse_args()

    try:
        combine_audio_files(
            input_dir=args.input_dir,
            output_file=args.output,
            pattern=args.pattern,
        )
        return 0
    except Exception as e:
        logger.error(f"Failed to combine audio: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
