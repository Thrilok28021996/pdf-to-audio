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

    wav_files = sorted(input_path.glob(pattern))
    if not wav_files:
        raise ValueError(f"No files matching '{pattern}' found in {input_dir}")

    logger.info(f"Found {len(wav_files)} audio files to combine")

    if output_file is None:
        output_file = str(input_path / "combined_audio.wav")

    sample_rate = None
    chunks: List[np.ndarray] = []
    failed: List[str] = []

    for idx, wav_file in enumerate(wav_files, 1):
        try:
            logger.info(f"Loading {idx}/{len(wav_files)}: {wav_file.name}")
            data, sr = sf.read(str(wav_file), dtype="float32")

            if sample_rate is None:
                sample_rate = sr
            elif sr != sample_rate:
                raise ValueError(
                    f"Sample rate mismatch: {wav_file.name} is {sr} Hz, "
                    f"expected {sample_rate} Hz"
                )

            chunks.append(data)

        except Exception as e:
            logger.error(f"Failed to load {wav_file.name}: {e}")
            failed.append(wav_file.name)

    if failed:
        logger.warning(
            f"Failed to load {len(failed)}/{len(wav_files)} files: "
            f"{', '.join(failed)}"
        )

    if not chunks:
        raise ValueError("No audio could be loaded — all files failed")

    logger.info(f"Concatenating {len(chunks)} files...")
    combined = np.concatenate(chunks)

    sf.write(output_file, combined, sample_rate)

    duration = len(combined) / sample_rate
    size_mb = Path(output_file).stat().st_size / (1024 * 1024)
    logger.info(f"Saved: {output_file}")
    logger.info(f"  Duration: {duration:.1f}s ({duration / 60:.1f} min)")
    logger.info(f"  Size: {size_mb:.1f} MB")

    return output_file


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
