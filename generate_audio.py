"""
Generate audio from extracted text files using F5-TTS-MLX.

This script processes text files and converts them to audio using the
F5-TTS text-to-speech model optimized for Apple Silicon.
"""
import argparse
import os
import sys
from pathlib import Path
from typing import Optional

# Enable MPS fallback for unsupported operations
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'

import numpy as np
from scipy.io.wavfile import write

from f5_audio_wrapper import F5AudioWrapper
from config import AudioConfig, PathConfig
from logger_config import setup_logging, get_logger
from utils import normalize_audio, read_text_file, validate_audio_config


def generate_audio_for_file(
    file_path: Path,
    f5_audio: F5AudioWrapper,
    output_dir: Path,
    voice_style: str,
    logger
) -> bool:
    """
    Generate audio for a single text file.

    Args:
        file_path: Path to input text file
        f5_audio: F5AudioWrapper instance
        output_dir: Output directory for audio files
        voice_style: Voice style to use for generation
        logger: Logger instance

    Returns:
        True if successful, False otherwise
    """
    output_path = output_dir / f"{file_path.stem}.wav"

    # Skip if already exists
    if output_path.exists():
        logger.info(f"{file_path.stem} is already converted, skipping")
        return True

    try:
        # Read text file using utility function
        text = read_text_file(file_path)

        if not text.strip():
            logger.warning(f"{file_path.stem} is empty, skipping")
            return False

        logger.info(f"Generating audio for: {file_path.stem}")

        # Generate audio using F5-TTS-MLX
        audio_data = f5_audio.generate_audio(
            text,
            voice_style=voice_style,
            temperature=AudioConfig.TEMPERATURE,
            max_new_tokens=AudioConfig.MAX_NEW_TOKENS
        )

        # Normalize and save the audio
        normalized_audio = normalize_audio(audio_data)

        write(output_path, f5_audio.sample_rate, normalized_audio)
        logger.info(f"Audio saved to {output_path}")

        # Debug: Print audio stats
        logger.debug(f"Audio stats for {voice_style}:")
        logger.debug(f"  Audio waveform preview: {audio_data[:10]}")
        logger.debug(f"  Max amplitude: {max(audio_data) if len(audio_data) > 0 else 0}")
        logger.debug(f"  Min amplitude: {min(audio_data) if len(audio_data) > 0 else 0}")
        logger.debug(f"  Audio data type: {audio_data.dtype}")
        logger.debug(f"  Sample rate: {f5_audio.sample_rate} Hz")

        return True

    except FileNotFoundError:
        logger.error(f"File not found: {file_path}")
        return False
    except IOError as e:
        logger.error(f"IO error reading {file_path.stem}: {e}")
        return False
    except Exception as e:
        logger.error(f"Failed to generate audio for {file_path.stem}: {e}", exc_info=True)
        return False


def main(
    input_dir: Optional[str] = None,
    audio_dir: Optional[str] = None,
    voice_gender: Optional[str] = None,
    device: Optional[str] = None
) -> int:
    """
    Main function to generate audio from text files.

    Args:
        input_dir: Directory containing text files (default: ./extracted_pdf)
        audio_dir: Output directory name (default: higgs_audio)
        voice_gender: Voice gender preference (default: female)
        device: Device to use (default: auto-select)

    Returns:
        Exit code (0 for success, 1 for failure)
    """
    # Set up logging
    setup_logging()
    logger = get_logger(__name__)

    # Parse command line arguments if not provided
    if input_dir is None:
        parser = argparse.ArgumentParser(
            description='Generate audio from extracted text files'
        )
        parser.add_argument(
            '--input-dir',
            type=str,
            default='./extracted_pdf',
            help='Directory containing text files (default: ./extracted_pdf)'
        )
        parser.add_argument(
            '--audio-dir',
            type=str,
            default='f5_audio',
            help='Output directory name (default: f5_audio)'
        )
        parser.add_argument(
            '--voice-gender',
            type=str,
            default='female',
            choices=['male', 'female'],
            help='Voice gender preference (default: female)'
        )
        parser.add_argument(
            '--device',
            type=str,
            choices=['cpu', 'cuda', 'mps'],
            help='Device to use for generation (default: auto-select)'
        )

        args = parser.parse_args()
        input_dir = args.input_dir
        audio_dir = args.audio_dir
        voice_gender = args.voice_gender
        device = args.device

    # Validate audio configuration
    try:
        validate_audio_config()
    except ValueError as e:
        logger.error(f"Invalid audio configuration: {e}")
        return 1

    # Set defaults
    if audio_dir is None:
        audio_dir = 'f5_audio'
    if voice_gender is None:
        voice_gender = AudioConfig.DEFAULT_VOICE_GENDER

    logger.info(f"Using F5-TTS-MLX (Apple Silicon optimized)")
    logger.info(f"Voice gender: {voice_gender}")

    # Load the F5-TTS-MLX model
    f5_audio = None
    try:
        f5_audio = F5AudioWrapper(voice_gender=voice_gender, quantize=4)
        logger.info("Loading F5-TTS-MLX model...")
        if not f5_audio.load_model():
            logger.error("Failed to load F5-TTS-MLX model")
            logger.error("Please install with: pip install git+https://github.com/lucasnewman/f5-tts-mlx.git")
            return 1

        # Set up directories
        input_path = Path(input_dir)
        if not input_path.exists():
            logger.error(f"Input directory does not exist: {input_dir}")
            return 1

        audio_output_path = input_path / audio_dir
        audio_output_path.mkdir(parents=True, exist_ok=True)

        # Find all text files
        text_files = sorted([
            f for f in input_path.iterdir()
            if f.is_file() and f.suffix == '.txt'
        ])

        if not text_files:
            logger.warning(f"No text files found in {input_dir}")
            return 1

        logger.info(f"Found {len(text_files)} text files to process")

        voice_style = f"natural {voice_gender}"
        logger.info(f"Using voice style: {voice_style}")

        # Process each file
        success_count = 0
        for i, file_path in enumerate(text_files, 1):
            logger.info(f"Progress: {i}/{len(text_files)}")
            if generate_audio_for_file(
                file_path,
                f5_audio,
                audio_output_path,
                voice_style,
                logger
            ):
                success_count += 1

        logger.info(
            f"Processing complete! "
            f"Successfully generated {success_count}/{len(text_files)} audio files"
        )

        return 0 if success_count == len(text_files) else 1

    except Exception as e:
        logger.error(f"Fatal error: {e}", exc_info=True)
        return 1

    finally:
        # Clean up resources
        if f5_audio is not None:
            del f5_audio


if __name__ == '__main__':
    sys.exit(main())
