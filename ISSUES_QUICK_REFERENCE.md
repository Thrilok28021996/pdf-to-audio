# Quick Reference: Code Issues and Fixes

## High-Severity Issues (Address First)

### 1. Code Duplication
Multiple functions perform identical operations across files:

**Audio Normalization** (4 places)
```
- generate_audio.py:40-63
- generate_audio_chunked.py:82-105
- kokoro_audio_wrapper.py:343-349
- higgs_audio_wrapper.py:281-283
```
→ **Extract to**: `utils/audio.py:normalize_audio()`

**Device Selection** (4 places)
```
- generate_audio.py:25-37
- generate_audio_chunked.py:26-38
- kokoro_audio_wrapper.py:43-49
- higgs_audio_wrapper.py:30-36
```
→ **Extract to**: `utils/device.py:select_device()`

**Encoding Fallback** (2 places)
```
- generate_audio.py:95-101
- generate_audio_chunked.py:235-241
```
→ **Extract to**: `utils/io.py:read_text_file()`

### 2. Inconsistent Error Handling
**Problem**: Uses `print()` in some places, `logger` in others

**Files**:
- `higgs_audio_wrapper.py:236` - print() in exception
- `extract.py:163-164` - print() instead of logger
- `Kokoro/kokoro.py:155` - print() instead of logger

**Fix**: Replace all `print()` with `logger.info()` / `logger.error()`

### 3. Missing Bounds Checking
**Location**: `Kokoro/kokoro.py:321`
```python
ref_s = voicepack[len(chunk_tokens)]  # No bounds check!
```
**Fix**: Add validation:
```python
max_idx = len(voicepack) - 1
chunk_len = min(len(chunk_tokens), max_idx)
ref_s = voicepack[chunk_len]
```

### 4. Configuration Not Flexible
**Hard-coded values**:
- espeak paths in `kokoro_audio_wrapper.py:65-67` (macOS only!)
- Model paths in `kokoro_audio_wrapper.py:56-57`
- Sample rates across multiple files

**Fix**: Move to environment variables with fallbacks:
```python
ESPEAK_LIB = os.environ.get('PHONEMIZER_ESPEAK_LIBRARY', 
                             _get_default_espeak_lib())
```

---

## Medium-Severity Issues

### 5. Missing Abstract Interface
**Problem**: Can't swap between Kokoro and Higgs Audio without rewriting code

**Files**:
- `kokoro_audio_wrapper.py`
- `higgs_audio_wrapper.py`

**Fix**: Create base class:
```python
from abc import ABC, abstractmethod

class TTSWrapper(ABC):
    @abstractmethod
    def load_model(self) -> bool:
        pass
    
    @abstractmethod
    def generate_audio(self, text: str) -> np.ndarray:
        pass
```

### 6. Type Hints Missing
**Files with missing type hints**:
- `Kokoro/kokoro.py` (entire file)
- `kokoro_audio_wrapper.py:107` - return type
- `generate_audio_chunked.py:41` - return type

**Example fix**:
```python
def generate_audio(self, text: str, speed: float = 1.0) -> np.ndarray:
    ...
```

### 7. Broken Configuration System
**Current**: Static class with no overrides
**Files**:
- `config.py:53-57` - LoggingConfig
- `config.py:29-50` - PathConfig

**Fix**: Use environment variables:
```python
class LoggingConfig:
    LOG_LEVEL = os.environ.get('LOG_LEVEL', 'INFO')
    LOG_FILE = os.environ.get('LOG_FILE', 'pdf_to_audio.log')
```

### 8. Print/Logger Mixing
**Bad practices**:
- Line 236 in `higgs_audio_wrapper.py`: `print(f"Error...")` in exception
- Line 163 in `extract.py`: `print("No TOC found...")` instead of logger
- Line 345 in `extract.py`: `print("All content saved...")` instead of logger

**Fix Pattern**:
```python
# Bad
print("Processing file")

# Good
logger = get_logger(__name__)
logger.info("Processing file")
```

---

## Variable/Function Name Issues

### 9. Inconsistent Function Names
```
chunk_text()
chunk_text_by_lines()
split_text_into_chunks()
  → Pick one naming convention and use it everywhere
```

### 10. Bad Variable Names
**Location**: `extract.py:399`
```python
deduplicated_t = deduplicate_toc(toc)
# Should be:
deduplicated_toc = deduplicate_toc(toc)
```

### 11. Parameter Naming Mismatch
- HiggsAudioWrapper: `voice_style` parameter
- KokoroAudioWrapper: no voice_style, uses voice blending instead
- Inconsistent with each other

---

## File Structure Issues

### 12. Unclear Entry Points
**Current confusing state**:
- `clean.py` - imports from extract, but what's the difference?
- `extract.py` - PDF extraction core
- `generate_audio.py` vs `generate_audio_chunked.py` - both do similar things

**Recommendation**:
- Keep `extract.py` as core
- Deprecate `clean.py` or make it a CLI wrapper
- Consolidate `generate_audio.py` and `generate_audio_chunked.py`

### 13. Missing Utilities Module
Currently scattered:
- Utils in `higgs_audio_wrapper.py`
- Utils in `kokoro_audio_wrapper.py`
- Utils mixed with main code

**Create**:
```
utils/
├── __init__.py
├── audio.py          # normalize_audio(), etc
├── device.py         # select_device()
├── io.py             # read_text_file()
└── config.py         # Load from env/files
```

---

## Runtime/Logic Errors

### 14. Silent Chunk Failures
**Location**: `generate_audio_chunked.py:278-283`
```python
if audio_data is not None:
    chunk_audios.append(audio_data)
else:
    silence = np.zeros(...)
    chunk_audios.append(silence)  # Silent failure!
    logger.warning(f"Added silence for failed chunk {chunk_idx}")
```

**Problem**: Output audio has silent gaps but user sees warning message

**Fix**: Consider marking failed chunks or using shorter default silence duration

### 15. No Model Caching
Both wrappers reload models on each instantiation
- Inefficient for batch processing
- Wastes VRAM/memory

**Add**:
```python
class KokoroAudioWrapper:
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
```

### 16. No Context Manager
Large models not cleaned up properly

**Add**:
```python
def __enter__(self):
    self.load_model()
    return self

def __exit__(self, exc_type, exc_val, exc_tb):
    # Clean up
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
```

### 17. Assertions for Runtime Check
**Location**: `Kokoro/models.py:556`
```python
assert config.exists(), f'Config path...'
```

**Problem**: Disabled with `python -O`

**Fix**:
```python
if not config.exists():
    raise FileNotFoundError(f'Config not found: {config}')
```

---

## Documentation Issues

### 18. Missing Type Hints Summary
Files needing type hints:
- `Kokoro/kokoro.py` (entire file - no hints at all)
- `kokoro_audio_wrapper.py` - missing return types
- `Kokoro/models.py` - sparse hints

### 19. Incomplete Docstrings
- `Kokoro/kokoro.py:87` `chunk_text()` - no docstring
- `higgs_audio_wrapper.py:132` - missing parameter docs
- `Kokoro/kokoro.py:290` `generate()` - return type not documented

### 20. Magic Numbers Without Explanation
```python
ref_s[:, 128:]           # Why 128?
return x / np.sqrt(2)    # What's this normalization?
if m == 0:               # What's m?
```

**Fix**: Add comments explaining magic values

---

## Implementation Gaps

### 21. Voice Cloning Documented But Not Implemented
**Location**: `higgs_audio_wrapper.py:159-161`
```python
# NOTE: Voice prompts disabled for now due to audio encoding complexity
```

**Issue**: README mentions voice cloning but it's disabled

**Action**: Either implement or remove from docs

### 22. Progress Callbacks Not Used
**Location**: `extract.py:353`
- Defined as parameter
- Called at lines 372, 418 only
- Not used in most processing

**Action**: Implement throughout or remove

### 23. No Resume/Checkpoint
If `generate_audio_chunked.py` crashes:
- All chunks regenerated
- No progress saved
- Very inefficient

**Consider adding**:
- Checkpoint files listing completed chunks
- Skip already-generated files

---

## Platform-Specific Issues

### 24. macOS Paths Hard-Coded
**Location**: `kokoro_audio_wrapper.py:65-67`
```python
os.environ['PHONEMIZER_ESPEAK_LIBRARY'] = '/opt/homebrew/lib/libespeak-ng.dylib'
os.environ['PHONEMIZER_ESPEAK_PATH'] = '/opt/homebrew/bin/espeak-ng'
```

**Problem**: Breaks on Linux/Windows

**Fix**: Detect OS and set appropriate paths:
```python
import platform
import shutil

system = platform.system()
if system == 'Darwin':  # macOS
    lib_path = '/opt/homebrew/lib/libespeak-ng.dylib'
    bin_path = '/opt/homebrew/bin/espeak-ng'
elif system == 'Linux':
    lib_path = '/usr/lib/x86_64-linux-gnu/libespeak-ng.so'
    bin_path = shutil.which('espeak-ng')
```

---

## Summary: Fixes by Priority

### Must Fix (Critical)
1. Consolidate audio_normalize() duplication
2. Fix print/logger inconsistency  
3. Add bounds checking to voicepack access
4. Move hard-coded espeak paths to config

### Should Fix (High)
5. Create abstract TTS interface
6. Extract device selection to utils
7. Add type hints to key functions
8. Fix assertions → proper exceptions

### Nice to Have (Medium)
9. Add model caching/singleton
10. Implement context managers
11. Add progress tracking
12. Support resume/checkpointing

### Polish (Low)
13. Standardize docstring format
14. Add CLI --log-level option
15. Better magic number documentation
16. Test with multiprocessing

---

## File-by-File Change Summary

| File | Issues | Priority |
|------|--------|----------|
| `generate_audio.py` | Duplication, missing types | High |
| `generate_audio_chunked.py` | Duplication, silent failures | High |
| `kokoro_audio_wrapper.py` | Platform paths, duplication | High |
| `higgs_audio_wrapper.py` | print() vs logger, duplication | High |
| `Kokoro/kokoro.py` | Assertions, no types, globals | Medium |
| `extract.py` | print() vs logger, bad variable names | Medium |
| `config.py` | No env var support, hard-coded | Medium |
| `combine_audio.py` | Batch failure handling | Low |
| `clean.py` | Unclear purpose | Low |

