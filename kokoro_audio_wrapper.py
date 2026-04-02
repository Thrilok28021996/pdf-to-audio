"""
Kokoro TTS wrapper for PDF to audio conversion
Fast, natural, high-quality TTS optimized for Apple Silicon MPS
"""
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from logger_config import get_logger
from utils import get_device, normalize_audio, get_espeak_paths
from config import ModelConfig

# Add Kokoro directory to path
KOKORO_DIR = Path(__file__).parent / "Kokoro"
sys.path.insert(0, str(KOKORO_DIR))

from Kokoro.models import build_model
from Kokoro.kokoro import generate


class KokoroAudioWrapper:
    """Wrapper class for Kokoro-82M TTS model"""

    # Available female voices with descriptions
    FEMALE_VOICES: Dict[str, str] = {
        'af': 'American English - Mix of Bella & Sarah (Arena winner)',
        'af_bella': 'American English - Bella',
        'af_sarah': 'American English - Sarah',
        'af_sky': 'American English - Sky',
        'af_nicole': 'American English - Nicole',
        'bf_emma': 'British English - Emma',
        'bf_isabella': 'British English - Isabella',
    }

    def __init__(self, device: Optional[str] = None, voice_name: str = "af") -> None:
        """
        Initialize Kokoro TTS wrapper

        Args:
            device: Device to run on ('mps', 'cuda', 'cpu' or None for auto-detect)
            voice_name: Name of voice to use (default: 'af' - Arena winner)
        """
        self.logger = get_logger(__name__)

        # Auto-detect best device if not specified
        try:
            self.device = get_device(device)
        except ValueError as e:
            self.logger.error(f"Device selection failed: {e}")
            raise

        self.voice_name = voice_name if voice_name in self.FEMALE_VOICES else "af"
        if voice_name != self.voice_name:
            self.logger.warning(
                f"Unknown voice '{voice_name}', using default '{self.voice_name}'"
            )

        self.model = None
        self.voicepack = None
        self.sample_rate: int = 24000  # Kokoro uses 24kHz
        self.model_path = Path(ModelConfig.KOKORO_MODEL_PATH)
        self.voice_path = Path(ModelConfig.KOKORO_VOICES_DIR) / f"{self.voice_name}.pt"

        # Set MPS fallback environment variable (required for torch.angle operation)
        os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'

        # Set platform-appropriate espeak-ng paths if not already set
        if 'PHONEMIZER_ESPEAK_LIBRARY' not in os.environ or 'PHONEMIZER_ESPEAK_PATH' not in os.environ:
            espeak_lib, espeak_bin = get_espeak_paths()
            if espeak_lib and espeak_bin:
                os.environ['PHONEMIZER_ESPEAK_LIBRARY'] = espeak_lib
                os.environ['PHONEMIZER_ESPEAK_PATH'] = espeak_bin
                self.logger.info(f"Set espeak paths: lib={espeak_lib}, bin={espeak_bin}")
            else:
                self.logger.warning(
                    "Could not auto-detect espeak-ng paths. "
                    "Set PHONEMIZER_ESPEAK_LIBRARY and PHONEMIZER_ESPEAK_PATH manually."
                )

    def load_model(self):
        """Load the Kokoro model and voicepack"""
        self.logger.info(f"Loading Kokoro-82M model on {self.device}...")

        try:
            # Check if model file exists
            if not self.model_path.exists():
                self.logger.error(f"Model file not found: {self.model_path}")
                self.logger.error("Please download it with:")
                self.logger.error(f"  python3 -c \"from huggingface_hub import hf_hub_download; hf_hub_download(repo_id='hexgrad/Kokoro-82M', filename='kokoro-v1_0.pth', local_dir='Kokoro')\"")
                return False

            # Check if voice file exists
            if not self.voice_path.exists():
                self.logger.error(f"Voice file not found: {self.voice_path}")
                self.logger.error(f"Available voices: {', '.join(self.FEMALE_VOICES.keys())}")
                return False

            # Build model
            self.logger.info(f"Building model from {self.model_path.name}...")
            self.model = build_model(str(self.model_path), self.device)

            # Load voicepack
            self.logger.info(f"Loading voice: {self.voice_name} ({self.FEMALE_VOICES[self.voice_name]})")
            self.voicepack = torch.load(str(self.voice_path), weights_only=True).to(self.device)

            self.logger.info("✓ Kokoro-82M model loaded successfully!")
            self.logger.info(f"  Model size: ~82M parameters")
            self.logger.info(f"  Sample rate: {self.sample_rate} Hz")
            self.logger.info(f"  Device: {self.device}")

            return True

        except Exception as e:
            self.logger.error(f"Error loading Kokoro model: {e}", exc_info=True)
            return False

    @torch.inference_mode()
    def generate_audio(
        self,
        text: str,
        speed: float = 1.0,
        max_tokens: int = 510
    ) -> np.ndarray:
        """
        Generate audio from text using Kokoro

        Args:
            text: Text to convert to speech
            speed: Speed multiplier (1.0 = normal, 0.5 = half speed, 2.0 = double speed)
            max_tokens: Maximum number of tokens per chunk (default: 510)

        Returns:
            numpy array of audio samples at 24kHz

        Raises:
            RuntimeError: If model fails to load
            ValueError: If text is empty or invalid
        """
        if not text or not text.strip():
            raise ValueError("Text cannot be empty")

        if not self.model:
            if not self.load_model():
                raise RuntimeError("Failed to load Kokoro model")

        try:
            # Determine language from voice name
            # 'a' prefix = American English, 'b' prefix = British English
            lang = self.voice_name[0]  # 'a' or 'b'

            # Generate audio
            # Returns tuple of (audio_list, phonemes_list)
            audio_list, phonemes_list = generate(
                self.model,
                text,
                self.voicepack,
                lang=lang,
                speed=speed,
                max_tokens=max_tokens
            )

            # Concatenate all audio chunks
            if len(audio_list) == 0:
                self.logger.warning("No audio generated (empty text?)")
                return np.array([], dtype=np.float32)

            # Each audio chunk is already a numpy array
            audio_data = np.concatenate(audio_list)

            return audio_data

        except Exception as e:
            self.logger.error(f"Error generating audio with Kokoro: {e}", exc_info=True)
            raise

    @staticmethod
    def blend_voices(voice_specs, output_name=None):
        """
        Create custom voice by blending existing Kokoro voices

        Args:
            voice_specs: Dict mapping voice filenames to weights
                        Example: {'af_bella.pt': 0.6, 'af_sarah.pt': 0.4}
            output_name: Optional filename to save the blended voice
                        Will be saved in Kokoro/voices/ directory

        Returns:
            Blended voice embedding tensor

        Example:
            # Create 60% Bella, 40% Sarah blend
            custom = KokoroAudioWrapper.blend_voices({
                'af_bella.pt': 0.6,
                'af_sarah.pt': 0.4
            }, output_name='my_custom_voice.pt')
        """
        logger = get_logger(__name__)

        voices = []
        weights = []

        logger.info(f"Blending {len(voice_specs)} voices...")

        for voice_file, weight in voice_specs.items():
            voice_path = KOKORO_DIR / "voices" / voice_file

            if not voice_path.exists():
                raise FileNotFoundError(f"Voice file not found: {voice_path}")

            logger.info(f"  Loading {voice_file} (weight: {weight:.2f})")
            voice_embedding = torch.load(voice_path, weights_only=True)
            voices.append(voice_embedding)
            weights.append(weight)

        # Normalize weights to sum to 1.0
        weights = np.array(weights)
        weights = weights / np.sum(weights)

        logger.info(f"Normalized weights: {weights}")

        # Blend voices using weighted average
        blended = sum(w * v for w, v in zip(weights, voices))

        # Optionally save the blended voice
        if output_name:
            if not output_name.endswith('.pt'):
                output_name += '.pt'

            save_path = KOKORO_DIR / "voices" / output_name
            torch.save(blended, save_path)
            logger.info(f"✓ Saved custom voice to {save_path}")

        logger.info("✓ Voice blending complete!")
        return blended

    def set_custom_voice(self, voice_embedding, lang='a'):
        """
        Set a custom voice embedding (e.g., from blend_voices())

        Args:
            voice_embedding: Tensor voice embedding
            lang: Language code ('a' for American English, 'b' for British English)

        Example:
            custom = KokoroAudioWrapper.blend_voices({'af_bella.pt': 0.7, 'af_sarah.pt': 0.3})
            kokoro = KokoroAudioWrapper()
            kokoro.load_model()
            kokoro.set_custom_voice(custom, lang='a')
            audio = kokoro.generate_audio("Hello!")
        """
        if not self.model:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        self.voicepack = voice_embedding.to(self.device)
        self.voice_name = f"{lang}_custom"  # Use language prefix for proper language detection
        self.logger.info(f"✓ Custom voice embedding set (language: {lang})")

    @staticmethod
    def list_available_voices():
        """
        List all available voice files in the Kokoro voices directory

        Returns:
            List of voice filenames
        """
        voices_dir = KOKORO_DIR / "voices"
        voice_files = sorted(voices_dir.glob("*.pt"))
        return [v.name for v in voice_files]

    @staticmethod
    def create_preset_blends():
        """
        Create several preset blended voices for common use cases

        Returns:
            Dict of preset names to voice embeddings
        """
        logger = get_logger(__name__)
        logger.info("Creating preset voice blends...")

        presets = {
            # Soft female narrator (gentle, calming)
            'soft_narrator': {
                'af_bella.pt': 0.7,
                'af_sarah.pt': 0.3
            },
            # Energetic female narrator (dynamic, engaging)
            'energetic_narrator': {
                'af_sarah.pt': 0.6,
                'af_bella.pt': 0.4
            },
            # Balanced female narrator (neutral, professional)
            'balanced_narrator': {
                'af_bella.pt': 0.5,
                'af_sarah.pt': 0.5
            },
            # British-American blend (interesting accent mix)
            'transatlantic': {
                'af_bella.pt': 0.5,  # American
                'bf_emma.pt': 0.5    # British
            },
        }

        created_voices = {}
        for name, spec in presets.items():
            try:
                # Check if all voices exist
                all_exist = all((KOKORO_DIR / "voices" / v).exists() for v in spec.keys())
                if not all_exist:
                    logger.warning(f"Skipping '{name}' - missing voice files")
                    continue

                logger.info(f"Creating preset: {name}")
                voice = KokoroAudioWrapper.blend_voices(spec, output_name=f"preset_{name}.pt")
                created_voices[name] = voice
            except Exception as e:
                logger.warning(f"Failed to create preset '{name}': {e}")

        logger.info(f"✓ Created {len(created_voices)} preset voices")
        return created_voices


def generate_audio_chunks_kokoro(
    text_chunks: List[str],
    output_dir: str,
    voice_name: str = "af",
    speed: float = 1.0,
    device: Optional[str] = None
) -> List[str]:
    """
    Generate audio for multiple text chunks using Kokoro

    Args:
        text_chunks: List of text strings to convert
        output_dir: Directory to save audio files
        voice_name: Name of voice to use (default: 'af')
        speed: Speed multiplier (default: 1.0)
        device: Device to run on (auto-detected if None)

    Returns:
        List of generated audio file paths

    Raises:
        RuntimeError: If Kokoro model fails to initialize
    """
    from scipy.io.wavfile import write

    # Get device using utility function
    device = get_device(device)

    # Initialize Kokoro wrapper
    kokoro = KokoroAudioWrapper(device=device, voice_name=voice_name)
    if not kokoro.load_model():
        raise RuntimeError("Failed to initialize Kokoro")

    os.makedirs(output_dir, exist_ok=True)
    audio_files = []
    logger = get_logger(__name__)

    for i, text_chunk in enumerate(text_chunks):
        if not text_chunk.strip():
            continue

        logger.info(f"Processing chunk {i+1}/{len(text_chunks)}")

        try:
            # Generate audio for this chunk
            audio_data = kokoro.generate_audio(text_chunk, speed=speed)

            # Normalize audio using utility function
            normalized_audio = normalize_audio(audio_data)

            # Save to file
            output_file = os.path.join(output_dir, f"chunk_{i:04d}.wav")
            write(output_file, kokoro.sample_rate, normalized_audio)
            audio_files.append(output_file)

            logger.info(f"Generated audio saved to: {output_file}")

        except Exception as e:
            logger.error(f"Failed to generate audio for chunk {i+1}: {e}")
            continue

    return audio_files


if __name__ == "__main__":
    # Quick test and voice blending demo
    import argparse

    parser = argparse.ArgumentParser(
        description='Kokoro TTS with Voice Blending',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Examples:
  # Use a standard voice
  python3 kokoro_audio_wrapper.py --text "Hello world" --voice af_bella

  # Create a custom blend (60% Bella, 40% Sarah)
  python3 kokoro_audio_wrapper.py --blend "af_bella.pt:0.6,af_sarah.pt:0.4" --text "Hello"

  # List available voices
  python3 kokoro_audio_wrapper.py --list-voices

  # Create preset blends
  python3 kokoro_audio_wrapper.py --create-presets
        ''')

    parser.add_argument('--text', type=str,
                       help='Text to synthesize')
    parser.add_argument('--voice', type=str, default='af',
                       help=f'Voice to use. Available: {", ".join(KokoroAudioWrapper.FEMALE_VOICES.keys())}')
    parser.add_argument('--blend', type=str,
                       help='Custom voice blend (format: "voice1.pt:weight1,voice2.pt:weight2")')
    parser.add_argument('--output', type=str, default='/tmp/kokoro_test.wav',
                       help='Output file path')
    parser.add_argument('--speed', type=float, default=1.0,
                       help='Speed multiplier (0.5 = slower, 2.0 = faster)')
    parser.add_argument('--list-voices', action='store_true',
                       help='List all available voices and exit')
    parser.add_argument('--create-presets', action='store_true',
                       help='Create preset blended voices and exit')

    args = parser.parse_args()

    logger = get_logger(__name__)

    # Handle list voices
    if args.list_voices:
        logger.info("Available Kokoro Voices:")
        for voice_name, description in KokoroAudioWrapper.FEMALE_VOICES.items():
            logger.info(f"  {voice_name:20} - {description}")
        logger.info("Voice files in Kokoro/voices/:")
        for voice_file in KokoroAudioWrapper.list_available_voices():
            logger.info(f"  {voice_file}")
        exit(0)

    # Handle create presets
    if args.create_presets:
        logger.info("Creating preset voice blends...")
        presets = KokoroAudioWrapper.create_preset_blends()
        logger.info(f"Created {len(presets)} preset voices:")
        for name in presets.keys():
            logger.info(f"  preset_{name}.pt")
        exit(0)

    # Require text for generation
    if not args.text:
        parser.error("--text is required for audio generation")

    # Initialize kokoro
    kokoro = KokoroAudioWrapper(voice_name=args.voice)
    if not kokoro.load_model():
        logger.error("Failed to load Kokoro model")
        exit(1)

    # Handle custom blend
    if args.blend:
        logger.info("Creating custom voice blend...")
        try:
            # Parse blend specification
            blend_spec = {}
            for part in args.blend.split(','):
                voice_file, weight = part.strip().split(':')
                blend_spec[voice_file] = float(weight)

            # Create blend
            custom_voice = KokoroAudioWrapper.blend_voices(blend_spec)
            kokoro.set_custom_voice(custom_voice)
            logger.info("Custom voice loaded")

        except Exception as e:
            logger.error(f"Error creating blend: {e}")
            exit(1)

    # Generate audio
    from scipy.io.wavfile import write

    logger.info("Generating audio...")
    logger.info(f"  Text: {args.text[:50]}{'...' if len(args.text) > 50 else ''}")
    logger.info(f"  Voice: {kokoro.voice_name}")
    logger.info(f"  Speed: {args.speed}x")

    audio = kokoro.generate_audio(args.text, speed=args.speed)

    # Normalize using utility function
    normalized_audio = normalize_audio(audio)

    write(args.output, kokoro.sample_rate, normalized_audio)
    logger.info(f"Audio saved to: {args.output}")
    logger.info(f"  Duration: {len(audio) / kokoro.sample_rate:.2f} seconds")
    if not args.blend and args.voice in KokoroAudioWrapper.FEMALE_VOICES:
        logger.info(f"  Voice: {args.voice} - {KokoroAudioWrapper.FEMALE_VOICES[args.voice]}")
