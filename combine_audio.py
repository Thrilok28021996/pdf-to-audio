"""
Combine multiple WAV audio files into a single file.

Note: This script requires ffmpeg to be installed on your system.
Install with:
  - macOS: brew install ffmpeg
  - Ubuntu/Debian: sudo apt-get install ffmpeg
  - Windows: Download from https://ffmpeg.org/
"""
import argparse
import glob
import os
import shutil
import sys
from pathlib import Path
from typing import List

from pydub import AudioSegment
from logger_config import setup_logging, get_logger


def check_ffmpeg_installed() -> bool:
    """
    Check if ffmpeg is installed and available on the system.

    Returns:
        True if ffmpeg is available, False otherwise
    """
    return shutil.which("ffmpeg") is not None or shutil.which("avconv") is not None


def combine_audio_files(
    input_dir: str,
    output_file: str = None,
    pattern: str = "*.wav"
) -> str:
    """
    Combine multiple WAV files from a directory into a single audio file.

    Args:
        input_dir: Directory containing WAV files to combine
        output_file: Output file path (default: <input_dir>/combined_audio.wav)
        pattern: File pattern to match (default: *.wav)

    Returns:
        Path to the combined audio file

    Raises:
        FileNotFoundError: If input directory doesn't exist
        ValueError: If no audio files found in directory
    """
    logger = get_logger(__name__)

    # Validate input directory
    input_path = Path(input_dir)
    if not input_path.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    if not input_path.is_dir():
        raise ValueError(f"Path is not a directory: {input_dir}")

    # Find all WAV files
    wav_files = sorted(glob.glob(os.path.join(input_dir, pattern)))

    if not wav_files:
        raise ValueError(f"No audio files matching '{pattern}' found in {input_dir}")

    logger.info(f"Found {len(wav_files)} audio files to combine")

    # Set default output file if not provided
    if output_file is None:
        output_file = os.path.join(input_dir, "combined_audio.wav")

    # Combine audio files
    combined = AudioSegment.empty()
    failed_files = []

    for idx, wav_file in enumerate(wav_files, 1):
        try:
            logger.info(f"Processing {idx}/{len(wav_files)}: {Path(wav_file).name}")
            audio = AudioSegment.from_wav(wav_file)
            combined += audio
        except Exception as e:
            logger.error(f"Failed to process {wav_file}: {e}")
            failed_files.append(wav_file)
            # Continue processing remaining files instead of raising

    if failed_files:
        logger.warning(
            f"Failed to process {len(failed_files)}/{len(wav_files)} files: "
            f"{', '.join(Path(f).name for f in failed_files)}"
        )

    if len(combined) == 0:
        raise ValueError("No audio could be combined - all files failed to load")

    # Export combined audio
    try:
        logger.info(f"Exporting combined audio to: {output_file}")
        combined.export(output_file, format="wav")
        logger.info(f"Successfully created combined audio file: {output_file}")
        logger.info(f"Total duration: {len(combined) / 1000:.2f} seconds")

        return output_file

    except Exception as e:
        logger.error(f"Failed to export combined audio: {e}")
        raise


def main() -> int:
    """
    Main entry point for the combine_audio script.

    Returns:
        Exit code (0 for success, 1 for failure)
    """
    # Set up logging
    setup_logging()
    logger = get_logger(__name__)

    # Check if ffmpeg is installed
    if not check_ffmpeg_installed():
        logger.error(
            "ffmpeg is required but not found on your system.\n"
            "Please install ffmpeg:\n"
            "  - macOS: brew install ffmpeg\n"
            "  - Ubuntu/Debian: sudo apt-get install ffmpeg\n"
            "  - Windows: Download from https://ffmpeg.org/"
        )
        return 1

    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description='Combine multiple WAV audio files into a single file'
    )
    parser.add_argument(
        'input_dir',
        type=str,
        help='Directory containing WAV files to combine'
    )
    parser.add_argument(
        '-o', '--output',
        type=str,
        default=None,
        help='Output file path (default: <input_dir>/combined_audio.wav)'
    )
    parser.add_argument(
        '-p', '--pattern',
        type=str,
        default='*.wav',
        help='File pattern to match (default: *.wav)'
    )

    args = parser.parse_args()

    try:
        output_file = combine_audio_files(
            input_dir=args.input_dir,
            output_file=args.output,
            pattern=args.pattern
        )
        return 0

    except Exception as e:
        logger.error(f"Failed to combine audio files: {e}", exc_info=True)
        return 1


if __name__ == '__main__':
    sys.exit(main())
