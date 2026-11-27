# Voice Cloning Implementation Plan for PDF-to-Audio Project

**Current Setup:** Higgs Audio V2 (MPS optimized, working)
**Goal:** Add voice cloning capability
**Target Platform:** Apple Silicon (M1/M2/M3/M4) with MPS

---

## Executive Summary

Your current PDF-to-audio pipeline uses Higgs Audio V2 with good MPS optimization. To add voice cloning, I recommend a **modular approach** where you keep Higgs Audio as the default and add voice cloning as an optional advanced feature.

### Top Recommendations for Your Use Case

1. **Fish Speech V1.5** - Best fit for your audiobook use case
2. **F5-TTS** - Alternative with faster inference
3. **Kokoro-82M (MLX)** - Fastest option if speed critical

---

## Current System Analysis

### Your Existing MPS Optimizations ✅
```python
# From your higgs_audio_wrapper.py
- Audio tokenizer on CPU (correct for MPS)
- Device auto-detection (mps/cuda/cpu)
- Contiguous tensor handling
- MPS cache clearing
- Chunked processing for memory management
```

### Known Issue ⚠️
```python
# Line 67 in higgs_audio_wrapper.py
torch_dtype=torch.bfloat16  # ❌ This fails on MPS
```

**Your Fix Applied:**
```python
# Should be:
torch_dtype = torch.float16 if device == "mps" else torch.bfloat16
```

---

## Recommended Architecture

### Option 1: Dual-Engine Approach (Recommended)

```
PDF Input
    ↓
Text Extraction (extract.py)
    ↓
    ├─→ Higgs Audio V2 (default, no voice sample)
    │   └─→ High quality standard voices
    │
    └─→ Voice Cloning Engine (optional, with voice sample)
        ├─→ Fish Speech V1.5 (production quality)
        ├─→ F5-TTS (fast alternative)
        └─→ Kokoro-82M (speed priority)
    ↓
Audio Output (combine_audio.py)
```

**Benefits:**
- Keep existing working pipeline
- Add voice cloning as opt-in feature
- Users choose: standard voices OR custom voice
- Fallback to Higgs if cloning fails

### Option 2: Unified Voice System

```
PDF Input
    ↓
Text Extraction
    ↓
Voice Selection:
  - Standard voice (Higgs Audio)
  - Clone from sample (Fish Speech)
    ↓
Unified audio generation
    ↓
Audio Output
```

**Benefits:**
- Single generation path
- Consistent interface
- Simpler for end users

---

## Implementation Plan: Fish Speech V1.5

### Why Fish Speech for Your Project?

1. **Production Ready:** Native MPS support, proven reliability
2. **Quality:** ELO 1339 (top-tier), excellent for audiobooks
3. **Short Samples:** 10-15 seconds enough (easy for users)
4. **Memory Efficient:** Works well with your chunked approach
5. **Multilingual:** Bonus if you expand to other languages

### Installation Steps

```bash
# 1. Install Fish Speech alongside existing setup
cd /Volumes/personal/programmingFolders/pdf-to-audio

# 2. Create virtual environment for testing (optional)
python3 -m venv venv_fish
source venv_fish/bin/activate

# 3. Install Fish Speech
pip3 install torch torchvision torchaudio
git clone https://github.com/fishaudio/fish-speech.git
cd fish-speech
pip install -r requirements.txt

# 4. Test installation
python inference.py --device mps --text "Testing Fish Speech integration"
```

### Code Integration

**Create new file: `fish_speech_wrapper.py`**

```python
"""
Fish Speech V1.5 wrapper for voice cloning.
Similar structure to higgs_audio_wrapper.py for consistency.
"""
import os
import torch
import numpy as np
from pathlib import Path
from typing import Optional, Union
from logger_config import get_logger

logger = get_logger(__name__)


class FishSpeechWrapper:
    """Wrapper for Fish Speech V1.5 with MPS support"""

    def __init__(
        self,
        device: str = "mps",
        reference_audio: Optional[str] = None,
        model_path: Optional[str] = None
    ):
        """
        Initialize Fish Speech wrapper.

        Args:
            device: Device to use (mps, cuda, cpu)
            reference_audio: Path to reference audio for voice cloning
            model_path: Path to Fish Speech model (auto-download if None)
        """
        self.device = device
        self.reference_audio = reference_audio
        self.model_path = model_path
        self.model = None
        self.sample_rate = 24000  # Fish Speech default

        # Validate reference audio if provided
        if reference_audio:
            if not Path(reference_audio).exists():
                raise FileNotFoundError(f"Reference audio not found: {reference_audio}")
            logger.info(f"Voice cloning with reference: {reference_audio}")

    def load_model(self) -> bool:
        """Load Fish Speech model"""
        try:
            logger.info(f"Loading Fish Speech V1.5 on {self.device}")

            # Import Fish Speech
            from fish_speech import FishSpeech

            # Select dtype for device
            if self.device == "mps":
                dtype = torch.float16
            elif self.device == "cuda":
                dtype = torch.bfloat16
            else:
                dtype = torch.float32

            # Load model
            self.model = FishSpeech.from_pretrained(
                self.model_path or "fishaudio/fish-speech-1.5",
                torch_dtype=dtype,
                device=self.device
            )

            logger.info("Fish Speech model loaded successfully")
            return True

        except Exception as e:
            logger.error(f"Failed to load Fish Speech: {e}", exc_info=True)
            return False

    def generate_audio(
        self,
        text: str,
        temperature: float = 0.7,
        max_new_tokens: int = 2048
    ) -> np.ndarray:
        """
        Generate audio from text with voice cloning.

        Args:
            text: Input text
            temperature: Sampling temperature
            max_new_tokens: Maximum tokens to generate

        Returns:
            Audio waveform as numpy array
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        try:
            # Generate audio
            with torch.no_grad():
                audio = self.model.generate(
                    text=text,
                    reference_audio=self.reference_audio,
                    temperature=temperature,
                    max_length=max_new_tokens,
                    device=self.device
                )

            # Convert to numpy (on CPU)
            audio_numpy = audio.cpu().numpy()

            # Ensure correct shape
            if audio_numpy.ndim == 2:
                audio_numpy = audio_numpy.squeeze()

            return audio_numpy

        except Exception as e:
            logger.error(f"Audio generation failed: {e}", exc_info=True)
            raise

    def __del__(self):
        """Cleanup resources"""
        if self.model is not None:
            del self.model
            if self.device == "mps":
                torch.mps.empty_cache()
```

**Update `config.py` to add voice cloning options:**

```python
class AudioConfig:
    # Existing configs
    MAX_WORDS_PER_CHUNK = 200
    TEMPERATURE = 0.3
    MAX_NEW_TOKENS = 2048
    SILENCE_GAP_SECONDS = 0.3
    DEFAULT_VOICE_GENDER = "female"

    # NEW: Voice cloning configs
    ENABLE_VOICE_CLONING = False
    VOICE_CLONE_ENGINE = "fish_speech"  # or "f5_tts", "kokoro"
    REFERENCE_AUDIO_PATH = None
    MIN_REFERENCE_AUDIO_LENGTH = 10  # seconds
```

**Update `generate_audio_chunked.py` to support voice cloning:**

```python
def main(
    input_dir: Optional[str] = None,
    audio_dir: Optional[str] = None,
    voice_gender: Optional[str] = None,
    device: Optional[str] = None,
    # NEW: Voice cloning parameters
    enable_voice_clone: bool = False,
    reference_audio: Optional[str] = None
) -> int:
    """
    Main function with voice cloning support.
    """
    # ... existing code ...

    # Choose audio engine
    if enable_voice_clone and reference_audio:
        logger.info("Using voice cloning mode with Fish Speech")
        from fish_speech_wrapper import FishSpeechWrapper

        audio_engine = FishSpeechWrapper(
            device=device,
            reference_audio=reference_audio
        )
    else:
        logger.info("Using default Higgs Audio V2")
        from higgs_audio_wrapper import HiggsAudioWrapper

        audio_engine = HiggsAudioWrapper(
            device=device,
            voice_gender=voice_gender
        )

    # Load model
    if not audio_engine.load_model():
        logger.error("Failed to load audio engine")
        return 1

    # ... rest of existing code uses audio_engine ...
```

**Add CLI arguments:**

```python
parser.add_argument(
    '--enable-voice-clone',
    action='store_true',
    help='Enable voice cloning (requires --reference-audio)'
)
parser.add_argument(
    '--reference-audio',
    type=str,
    help='Path to reference audio for voice cloning (10-15 seconds)'
)
```

### Testing Plan

```bash
# Test 1: Default mode (existing Higgs Audio)
python generate_audio_chunked.py \
  --input-dir ./extracted_pdf \
  --device mps

# Test 2: Voice cloning mode with reference audio
python generate_audio_chunked.py \
  --input-dir ./extracted_pdf \
  --device mps \
  --enable-voice-clone \
  --reference-audio ./reference_voices/narrator.wav

# Test 3: Fallback if cloning fails
python generate_audio_chunked.py \
  --input-dir ./extracted_pdf \
  --device mps \
  --enable-voice-clone \
  --reference-audio ./invalid.wav  # Should fallback to Higgs
```

---

## Alternative: F5-TTS Implementation

### Why F5-TTS?

1. **Faster:** RTF 0.15 (faster than Fish Speech)
2. **Good Quality:** Excellent zero-shot cloning
3. **15-second samples:** Slightly longer than Fish but still short
4. **Active Development:** v1 just released (2025)

### Quick Integration

**Create `f5_tts_wrapper.py`:**

```python
"""
F5-TTS wrapper for voice cloning.
"""
import os
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'  # Critical for F5-TTS

import torch
import numpy as np
from pathlib import Path
from logger_config import get_logger

logger = get_logger(__name__)


class F5TTSWrapper:
    """Wrapper for F5-TTS with MPS support"""

    def __init__(self, device: str = "mps", reference_audio: Optional[str] = None):
        self.device = device
        self.reference_audio = reference_audio
        self.model = None
        self.sample_rate = 24000

    def load_model(self) -> bool:
        try:
            logger.info(f"Loading F5-TTS on {self.device}")

            from f5_tts import F5TTS

            # F5-TTS requires float16 on MPS
            dtype = torch.float16 if self.device == "mps" else torch.bfloat16

            self.model = F5TTS.from_pretrained(
                "SWivid/F5-TTS",
                torch_dtype=dtype,
                device=self.device
            )

            logger.info("F5-TTS loaded successfully")
            return True

        except Exception as e:
            logger.error(f"Failed to load F5-TTS: {e}", exc_info=True)
            return False

    def generate_audio(self, text: str, **kwargs) -> np.ndarray:
        """Generate audio with F5-TTS"""
        if self.model is None:
            raise RuntimeError("Model not loaded")

        try:
            with torch.no_grad():
                audio = self.model.generate(
                    text=text,
                    ref_audio=self.reference_audio,
                    device=self.device
                )

            return audio.cpu().numpy()

        except Exception as e:
            logger.error(f"F5-TTS generation failed: {e}", exc_info=True)
            raise
```

---

## Alternative: Kokoro-82M (MLX) Implementation

### Why Kokoro-82M?

1. **Fastest:** 0.7x RT on M1 Air (40% faster than PyTorch)
2. **Lightweight:** Only 82M parameters
3. **MLX Optimized:** Native Apple Silicon optimization
4. **Note:** Voice blending not true cloning

### Quick Integration

**Create `kokoro_mlx_wrapper.py`:**

```python
"""
Kokoro-82M wrapper using MLX for Apple Silicon optimization.
"""
import numpy as np
from pathlib import Path
from logger_config import get_logger

logger = get_logger(__name__)


class KokoroMLXWrapper:
    """Wrapper for Kokoro-82M with MLX"""

    def __init__(self, device: str = "mps"):
        # MLX always uses Apple Silicon
        self.device = "mps"
        self.model = None
        self.sample_rate = 24000

        logger.info("Using Kokoro-82M with MLX (Apple Silicon optimized)")

    def load_model(self) -> bool:
        try:
            logger.info("Loading Kokoro-82M with MLX")

            from mlx_audio import load_model

            # Load Kokoro model
            self.model = load_model('kokoro-82m')

            logger.info("Kokoro-82M loaded successfully")
            return True

        except Exception as e:
            logger.error(f"Failed to load Kokoro-82M: {e}", exc_info=True)
            return False

    def generate_audio(self, text: str, **kwargs) -> np.ndarray:
        """Generate audio with Kokoro-82M"""
        if self.model is None:
            raise RuntimeError("Model not loaded")

        try:
            from mlx_audio import generate_audio

            audio = generate_audio(self.model, text)

            return audio

        except Exception as e:
            logger.error(f"Kokoro generation failed: {e}", exc_info=True)
            raise
```

**Note:** For true voice cloning with MLX, use CSM model:

```python
from mlx_audio import load_model, clone_voice

model = load_model('csm')
audio = clone_voice(model, text, reference_audio='sample.wav')
```

---

## Migration Strategy

### Phase 1: Testing (Week 1)
1. Install Fish Speech in separate environment
2. Test with sample PDFs
3. Compare quality with Higgs Audio
4. Validate MPS performance
5. Test with different reference audio samples

### Phase 2: Integration (Week 2)
1. Create wrapper class (fish_speech_wrapper.py)
2. Add CLI arguments to generate_audio_chunked.py
3. Implement engine selection logic
4. Add fallback to Higgs if cloning fails
5. Update config.py with new options

### Phase 3: Testing (Week 3)
1. Test default mode (ensure nothing breaks)
2. Test voice cloning mode
3. Test edge cases (invalid reference audio, etc.)
4. Benchmark performance vs Higgs Audio
5. Quality validation on long PDFs

### Phase 4: Documentation (Week 4)
1. Update README.md with voice cloning instructions
2. Add example reference audio requirements
3. Document CLI usage
4. Add troubleshooting guide
5. Create user guide for preparing reference audio

---

## Reference Audio Guidelines

### For Users: How to Record Reference Audio

**Minimum Requirements:**
- **Length:** 10-15 seconds (Fish Speech), 15 seconds (F5-TTS)
- **Format:** WAV or MP3
- **Quality:** Clear speech, no background noise
- **Content:** Natural reading, varied intonation
- **Language:** Match target language

**Recording Tips:**
```
1. Use quiet environment
2. Speak naturally (don't over-enunciate)
3. Include varied sentence types (questions, statements)
4. Avoid breathing sounds
5. No music or effects

Example script:
"Hello, this is a sample of my voice for text-to-speech cloning.
I'm recording this in a quiet room with clear pronunciation.
How does this sound? I hope it captures my natural speaking style well.
This should be enough for the AI to clone my voice accurately."
```

**Technical Specs:**
- Sample rate: 24000 Hz or 44100 Hz
- Bit depth: 16-bit or 24-bit
- Channels: Mono preferred (stereo okay)
- File size: <5 MB

### Validation Script

**Create `validate_reference_audio.py`:**

```python
"""
Validate reference audio for voice cloning.
"""
import librosa
import numpy as np
from pathlib import Path


def validate_reference_audio(audio_path: str) -> dict:
    """
    Validate reference audio meets requirements.

    Returns:
        dict with validation results
    """
    results = {
        "valid": True,
        "issues": [],
        "warnings": []
    }

    # Check file exists
    if not Path(audio_path).exists():
        results["valid"] = False
        results["issues"].append("File not found")
        return results

    try:
        # Load audio
        audio, sr = librosa.load(audio_path, sr=None)
        duration = len(audio) / sr

        # Check duration
        if duration < 10:
            results["valid"] = False
            results["issues"].append(f"Too short: {duration:.1f}s (need 10-15s)")
        elif duration > 30:
            results["warnings"].append(f"Long audio: {duration:.1f}s (only need 10-15s)")

        # Check sample rate
        if sr < 16000:
            results["warnings"].append(f"Low sample rate: {sr} Hz (recommend 24000 Hz)")

        # Check for silence
        rms = librosa.feature.rms(y=audio)[0]
        silence_ratio = np.sum(rms < 0.01) / len(rms)
        if silence_ratio > 0.3:
            results["warnings"].append(f"High silence ratio: {silence_ratio:.1%}")

        # Check for clipping
        if np.max(np.abs(audio)) > 0.95:
            results["warnings"].append("Audio may be clipping")

        # Summary
        print(f"✓ Duration: {duration:.1f} seconds")
        print(f"✓ Sample rate: {sr} Hz")
        print(f"✓ RMS energy: {np.mean(rms):.3f}")

        if results["issues"]:
            print(f"\n❌ Issues: {', '.join(results['issues'])}")
        if results["warnings"]:
            print(f"\n⚠️  Warnings: {', '.join(results['warnings'])}")

        return results

    except Exception as e:
        results["valid"] = False
        results["issues"].append(f"Error loading audio: {e}")
        return results


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python validate_reference_audio.py <audio_file>")
        sys.exit(1)

    audio_path = sys.argv[1]
    results = validate_reference_audio(audio_path)

    if results["valid"] and not results["warnings"]:
        print("\n✅ Reference audio is valid!")
    elif results["valid"]:
        print("\n⚠️  Reference audio is usable but has warnings")
    else:
        print("\n❌ Reference audio is not valid")
        sys.exit(1)
```

---

## Performance Comparison

### Benchmark Script

**Create `benchmark_engines.py`:**

```python
"""
Benchmark different TTS engines on Apple Silicon.
"""
import time
import torch
from pathlib import Path
from higgs_audio_wrapper import HiggsAudioWrapper
from fish_speech_wrapper import FishSpeechWrapper
from logger_config import get_logger

logger = get_logger(__name__)

SAMPLE_TEXT = """
This is a sample text for benchmarking text-to-speech engines.
We're testing the performance and quality of voice generation
on Apple Silicon using different models and optimization strategies.
"""


def benchmark_engine(engine_name: str, engine, iterations: int = 5):
    """Benchmark a TTS engine"""
    logger.info(f"Benchmarking {engine_name}...")

    times = []

    for i in range(iterations):
        start = time.time()

        audio = engine.generate_audio(SAMPLE_TEXT)

        end = time.time()
        elapsed = end - start
        times.append(elapsed)

        logger.info(f"  Iteration {i+1}: {elapsed:.3f}s")

    avg_time = sum(times) / len(times)
    audio_length = len(audio) / engine.sample_rate

    rtf = avg_time / audio_length

    logger.info(f"\n{engine_name} Results:")
    logger.info(f"  Average time: {avg_time:.3f}s")
    logger.info(f"  Audio length: {audio_length:.3f}s")
    logger.info(f"  RTF: {rtf:.3f}x")

    return {
        "engine": engine_name,
        "avg_time": avg_time,
        "audio_length": audio_length,
        "rtf": rtf
    }


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    logger.info(f"Using device: {device}")

    results = []

    # Benchmark Higgs Audio (current)
    higgs = HiggsAudioWrapper(device=device, voice_gender="female")
    if higgs.load_model():
        results.append(benchmark_engine("Higgs Audio V2", higgs))
        del higgs
        torch.mps.empty_cache()

    # Benchmark Fish Speech (voice cloning)
    reference_audio = "./reference_voices/narrator.wav"
    if Path(reference_audio).exists():
        fish = FishSpeechWrapper(device=device, reference_audio=reference_audio)
        if fish.load_model():
            results.append(benchmark_engine("Fish Speech V1.5", fish))
            del fish
            torch.mps.empty_cache()

    # Print comparison
    logger.info("\n" + "="*50)
    logger.info("BENCHMARK COMPARISON")
    logger.info("="*50)

    for result in results:
        logger.info(f"\n{result['engine']}:")
        logger.info(f"  Time: {result['avg_time']:.3f}s")
        logger.info(f"  RTF: {result['rtf']:.3f}x")

    # Winner
    if len(results) > 1:
        fastest = min(results, key=lambda x: x['rtf'])
        logger.info(f"\n🏆 Fastest: {fastest['engine']} (RTF {fastest['rtf']:.3f}x)")


if __name__ == "__main__":
    main()
```

---

## Deployment Checklist

### Before Production

- [ ] Test with sample PDFs (short and long)
- [ ] Validate audio quality matches expectations
- [ ] Benchmark performance vs current system
- [ ] Test with multiple reference audio samples
- [ ] Verify MPS fallback works
- [ ] Test edge cases (empty text, special characters)
- [ ] Validate memory usage on base M1 (8GB)
- [ ] Test batch processing with voice cloning
- [ ] Update documentation
- [ ] Create user guide for reference audio

### Production Configuration

```python
# Recommended config.py for production

class AudioConfig:
    # Engine selection
    DEFAULT_ENGINE = "higgs"  # Safe default
    VOICE_CLONE_ENGINE = "fish_speech"  # Best quality

    # Voice cloning
    ENABLE_VOICE_CLONING = False  # Opt-in
    MIN_REFERENCE_AUDIO_LENGTH = 10
    MAX_REFERENCE_AUDIO_LENGTH = 30

    # Performance
    MAX_WORDS_PER_CHUNK = 200  # Works for both engines
    SILENCE_GAP_SECONDS = 0.3

    # Fallback strategy
    FALLBACK_TO_DEFAULT_ON_ERROR = True
    MAX_CLONE_RETRIES = 2

    # MPS settings
    ENABLE_MPS_FALLBACK = True
    CLEAR_CACHE_FREQUENCY = 5  # Every 5 generations
```

---

## Next Steps

### Immediate (Today)
1. Choose primary engine (recommend: Fish Speech V1.5)
2. Install in test environment
3. Test with sample PDF + reference audio

### Short Term (This Week)
1. Implement wrapper class
2. Integrate with existing pipeline
3. Add CLI arguments
4. Test thoroughly

### Medium Term (Next Week)
1. Benchmark all engines
2. Choose final implementation
3. Update documentation
4. Create user guide

### Long Term (Future)
1. Add GUI for reference audio selection
2. Support multiple voice profiles
3. Voice profile management system
4. Automatic voice sample generation

---

## Conclusion

**Recommended Implementation Path:**

1. **Start with Fish Speech V1.5**
   - Production ready
   - Native MPS support
   - Excellent quality
   - Good documentation

2. **Keep Higgs Audio as default**
   - Working and tested
   - No reference audio needed
   - Reliable fallback

3. **Add voice cloning as opt-in**
   - Users provide reference audio
   - CLI flag: --enable-voice-clone
   - Transparent fallback if fails

4. **Future: Add F5-TTS or Kokoro**
   - F5-TTS for speed
   - Kokoro (MLX) for maximum Apple Silicon optimization

**Expected Results:**
- Current quality maintained (Higgs default)
- Voice cloning adds personalization
- MPS acceleration for both engines
- Minimal code changes
- Easy user adoption

---

## Support Resources

### Installation Help
- Fish Speech: https://docs.fish.audio/
- F5-TTS: https://github.com/SWivid/F5-TTS
- MLX-Audio: https://github.com/Blaizzy/mlx-audio

### Integration Questions
- Check existing MPS_OPTIMIZATION_GUIDE.md
- Review MPS_CODE_EXAMPLES.py
- See VOICE_CLONING_TTS_APPLE_SILICON_RESEARCH.md

### Troubleshooting
- Run check_mps.py verification
- Check PyTorch version (2.0+)
- Verify PYTORCH_ENABLE_MPS_FALLBACK=1
- Test reference audio with validate_reference_audio.py

---

**Ready to implement? Start with Fish Speech V1.5 installation and testing!**
