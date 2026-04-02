"""
Generate audio from extracted text files with chunking support using F5-TTS-MLX.

This script processes long text files by splitting them into chunks,
generating audio for each chunk using F5-TTS, and concatenating the results.
"""
import argparse
import os
import sys
from pathlib import Path
from typing import List, Optional

# Enable MPS fallback for unsupported operations
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'

import numpy as np
import regex as re
from scipy.io.wavfile import write, read

from f5_audio_wrapper import F5AudioWrapper
from config import AudioConfig, PathConfig
from logger_config import setup_logging, get_logger
from utils import normalize_audio, read_text_file, validate_audio_config


def split_text_into_chunks(text: str, max_words: int = None) -> List[str]:
    """
    Split text into chunks based on sentences, keeping chunks under max_words.
    This ensures more natural-sounding audio by not cutting mid-sentence.

    Args:
        text: Input text to split
        max_words: Maximum words per chunk (default: from config)

    Returns:
        List of text chunks
    """
    if max_words is None:
        max_words = AudioConfig.MAX_WORDS_PER_CHUNK

    # Split by sentences (basic approach)
    sentences = re.split(r'(?<=[.!?])\s+', text)

    chunks = []
    current_chunk = []
    current_word_count = 0

    for sentence in sentences:
        sentence_words = len(sentence.split())

        # If adding this sentence exceeds max_words, save current chunk and start new one
        if current_word_count + sentence_words > max_words and current_chunk:
            chunks.append(' '.join(current_chunk))
            current_chunk = [sentence]
            current_word_count = sentence_words
        else:
            current_chunk.append(sentence)
            current_word_count += sentence_words

    # Add the last chunk
    if current_chunk:
        chunks.append(' '.join(current_chunk))

    return chunks




def generate_chunk_audio(
    chunk: str,
    chunk_idx: int,
    chunk_path: Path,
    f5_audio: F5AudioWrapper,
    voice_style: str,
    logger
) -> Optional[np.ndarray]:
    """
    Generate audio for a single text chunk.

    Args:
        chunk: Text chunk to process
        chunk_idx: Index of the chunk (for logging)
        chunk_path: Path to save/load the chunk
        f5_audio: F5AudioWrapper instance
        voice_style: Voice style to use
        logger: Logger instance

    Returns:
        Audio data as numpy array, or None if failed
    """
    # Check if chunk already exists
    if chunk_path.exists():
        try:
            logger.info(f"Loading existing chunk {chunk_idx}")
            rate, data = read(str(chunk_path))
            return data
        except Exception as e:
            logger.warning(f"Failed to load existing chunk {chunk_idx}: {e}")
            # Continue to regenerate

    try:
        word_count = len(chunk.split())
        logger.info(f"Generating chunk {chunk_idx} ({word_count} words)...")

        # Generate audio using F5-TTS-MLX
        audio_data = f5_audio.generate_audio(
            chunk,
            voice_style=voice_style,
            temperature=AudioConfig.TEMPERATURE,
            max_new_tokens=AudioConfig.MAX_NEW_TOKENS
        )

        # Normalize and save the chunk
        normalized_audio = normalize_audio(audio_data)
        write(str(chunk_path), f5_audio.sample_rate, normalized_audio)

        duration = len(normalized_audio) / f5_audio.sample_rate
        logger.info(f"Chunk {chunk_idx} completed (duration: {duration:.2f}s)")

        return normalized_audio

    except Exception as e:
        logger.error(f"Failed to generate chunk {chunk_idx}: {e}", exc_info=True)
        return None


def concatenate_audio_efficiently(
    chunk_audios: List[np.ndarray],
    silence_gap: np.ndarray,
    logger
) -> np.ndarray:
    """
    Efficiently concatenate audio chunks with silence gaps.

    Args:
        chunk_audios: List of audio chunks
        silence_gap: Silence gap to insert between chunks
        logger: Logger instance

    Returns:
        Concatenated audio array
    """
    total_samples = sum(len(chunk) for chunk in chunk_audios)
    if len(chunk_audios) > 1:
        total_samples += len(silence_gap) * (len(chunk_audios) - 1)

    final_audio = np.zeros(total_samples, dtype=np.int16)

    offset = 0
    for idx, chunk_audio in enumerate(chunk_audios):
        chunk_len = len(chunk_audio)
        final_audio[offset:offset+chunk_len] = chunk_audio
        offset += chunk_len

        if idx < len(chunk_audios) - 1:
            gap_len = len(silence_gap)
            final_audio[offset:offset+gap_len] = silence_gap
            offset += gap_len

    logger.info(f"Concatenated {len(chunk_audios)} chunks into final audio")
    return final_audio


def generate_audio_for_file(
    file_path: Path,
    f5_audio: F5AudioWrapper,
    output_dir: Path,
    voice_style: str,
    logger
) -> bool:
    """
    Generate audio for a single text file with chunking.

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

    # Check if final audio already exists
    if output_path.exists():
        logger.info(f"{file_path.stem} is already converted, skipping")
        return True

    try:
        # Read text file using utility function
        text = read_text_file(file_path)

        if not text.strip():
            logger.warning(f"{file_path.stem} is empty, skipping")
            return False

        # Split text into chunks
        word_count = len(text.split())
        logger.info(f"Processing {file_path.stem} - Total words: {word_count}")

        chunks = split_text_into_chunks(text)
        logger.info(f"Split into {len(chunks)} chunks")

        # Create chunk directory
        chunk_dir = output_dir / f"{file_path.stem}_chunks"
        chunk_dir.mkdir(exist_ok=True)

        # Generate audio for each chunk
        chunk_audios = []
        failed_chunks = 0

        for chunk_idx, chunk in enumerate(chunks, 1):
            chunk_path = chunk_dir / f"chunk_{chunk_idx:04d}.wav"

            audio_data = generate_chunk_audio(
                chunk,
                chunk_idx,
                chunk_path,
                f5_audio,
                voice_style,
                logger
            )

            if audio_data is not None:
                chunk_audios.append(audio_data)
            else:
                failed_chunks += 1
                # Add short silence for failed chunks to maintain continuity
                silence = np.zeros(
                    int(f5_audio.sample_rate * 0.5),
                    dtype=np.int16
                )
                chunk_audios.append(silence)
                logger.warning(f"Added silence for failed chunk {chunk_idx}")

        if not chunk_audios:
            logger.error(f"Failed to generate any audio for {file_path.stem}")
            return False

        if failed_chunks > 0:
            logger.warning(
                f"Generated audio with {failed_chunks}/{len(chunks)} failed chunks. "
                f"Output quality may be degraded."
            )

        # Concatenate all chunks with silence gaps
        logger.info(f"Concatenating {len(chunk_audios)} chunks...")
        silence_gap = np.zeros(
            int(f5_audio.sample_rate * AudioConfig.SILENCE_GAP_SECONDS),
            dtype=np.int16
        )

        final_audio = concatenate_audio_efficiently(chunk_audios, silence_gap, logger)

        # Save final concatenated audio
        write(str(output_path), f5_audio.sample_rate, final_audio)

        total_duration = len(final_audio) / f5_audio.sample_rate
        file_size_mb = output_path.stat().st_size / (1024 * 1024)

        logger.info(f"✓ Audio saved to {output_path}")
        logger.info(f"  Total duration: {total_duration:.2f}s ({total_duration/60:.2f} minutes)")
        logger.info(f"  Sample rate: {f5_audio.sample_rate} Hz")
        logger.info(f"  File size: {file_size_mb:.2f} MB")

        return True

    except FileNotFoundError:
        logger.error(f"File not found: {file_path}")
        return False
    except IOError as e:
        logger.error(f"IO error reading {file_path.stem}: {e}")
        return False
    except Exception as e:
        logger.error(
            f"Failed to generate audio for {file_path.stem}: {e}",
            exc_info=True
        )
        return False


def main(
    input_dir: Optional[str] = None,
    audio_dir: Optional[str] = None,
    voice_gender: Optional[str] = None,
    device: Optional[str] = None,
    max_words: Optional[int] = None
) -> int:
    """
    Main function to generate chunked audio from text files.

    Args:
        input_dir: Directory containing text files (default: ./extracted_pdf)
        audio_dir: Output directory name (default: higgs_audio)
        voice_gender: Voice gender preference (default: female)
        device: Device to use (default: auto-select)
        max_words: Maximum words per chunk (default: from config)

    Returns:
        Exit code (0 for success, 1 for failure)
    """
    # Set up logging
    setup_logging()
    logger = get_logger(__name__)

    # Parse command line arguments if not provided
    if input_dir is None:
        parser = argparse.ArgumentParser(
            description='Generate chunked audio from extracted text files'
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
        parser.add_argument(
            '--max-words',
            type=int,
            default=AudioConfig.MAX_WORDS_PER_CHUNK,
            help=f'Maximum words per chunk (default: {AudioConfig.MAX_WORDS_PER_CHUNK})'
        )

        args = parser.parse_args()
        input_dir = args.input_dir
        audio_dir = args.audio_dir
        voice_gender = args.voice_gender
        device = args.device
        max_words = args.max_words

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
    if max_words is not None:
        if max_words < 1:
            logger.error(f"Invalid max_words value: {max_words} (must be >= 1)")
            return 1
        AudioConfig.MAX_WORDS_PER_CHUNK = max_words

    logger.info(f"Using F5-TTS-MLX (Apple Silicon optimized)")
    logger.info(f"Voice gender: {voice_gender}")
    logger.info(f"Max words per chunk: {AudioConfig.MAX_WORDS_PER_CHUNK}")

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
            logger.info(f"\n{'='*60}")
            logger.info(f"Progress: {i}/{len(text_files)}")
            logger.info(f"{'='*60}")

            if generate_audio_for_file(
                file_path,
                f5_audio,
                audio_output_path,
                voice_style,
                logger
            ):
                success_count += 1

        logger.info(f"\n{'='*60}")
        logger.info("✓ All files processed!")
        logger.info(
            f"Successfully generated {success_count}/{len(text_files)} audio files"
        )
        logger.info(f"{'='*60}")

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
