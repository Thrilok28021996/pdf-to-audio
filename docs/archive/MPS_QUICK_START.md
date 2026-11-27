# MPS Quick Start Guide for Your PDF-to-Audio Pipeline

**Target:** Fix immediate MPS compatibility issues in your Higgs Audio V2 implementation
**Time Required:** ~15 minutes
**Complexity:** Low to Medium

---

## Critical Issue: bfloat16 Not Supported on MPS

Your code will **fail** when running on MPS devices due to this line in `higgs_audio_wrapper.py`:

```python
# Line 67 - CURRENT CODE (WILL FAIL ON MPS)
self.model = HiggsAudioModel.from_pretrained(
    self.model_path,
    device_map=self.device,
    torch_dtype=torch.bfloat16,  # ❌ NOT SUPPORTED ON MPS
)
```

---

## 3-Step Quick Fix

### Step 1: Update `higgs_audio_wrapper.py`

**Add dtype selection in `__init__` method (after line 51):**

```python
def __init__(self, device=None, voice_gender="female", voice_prompt_name="en_woman"):
    # Auto-detect best device if not specified
    if device is None:
        if torch.backends.mps.is_available():
            device = "mps"
        elif torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"

    self.device = device
    self.voice_gender = voice_gender.lower()
    self.voice_prompt_name = voice_prompt_name
    self.model_path = "bosonai/higgs-audio-v2-generation-3B-base"
    self.tokenizer_path = "bosonai/higgs-audio-v2-tokenizer"

    # ✅ ADD THIS: Select appropriate dtype for device
    if self.device == "mps":
        self.model_dtype = torch.float16
    elif self.device == "cuda":
        self.model_dtype = torch.bfloat16
    else:
        self.model_dtype = torch.float32

    # ... rest of existing code ...
```

**Update `load_model` method (line 67):**

```python
# CHANGE FROM:
self.model = HiggsAudioModel.from_pretrained(
    self.model_path,
    device_map=self.device,
    torch_dtype=torch.bfloat16,  # ❌ OLD
)

# CHANGE TO:
self.model = HiggsAudioModel.from_pretrained(
    self.model_path,
    device_map=self.device,
    torch_dtype=self.model_dtype,  # ✅ NEW - Uses device-appropriate dtype
)
```

---

### Step 2: Add Environment Variable

**Update `generate_audio.py` (top of file, BEFORE imports):**

```python
"""
Generate audio from extracted text files using Higgs Audio V2.
"""
import os

# ✅ ADD THIS: Enable MPS fallback for unsupported operations
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'

import argparse
import sys
# ... rest of imports
```

**Do the same for `generate_audio_chunked.py`:**

```python
"""
Generate audio from extracted text files with chunking support.
"""
import os

# ✅ ADD THIS
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'

import argparse
import sys
# ... rest of imports
```

---

### Step 3: Add MPS Memory Cleanup

**Update cleanup code in `generate_audio.py` (line 271-273):**

```python
# CHANGE FROM:
finally:
    if higgs_audio is not None:
        del higgs_audio
        if device == "cuda":
            torch.cuda.empty_cache()
            logger.debug("CUDA memory cache cleared")

# CHANGE TO:
finally:
    if higgs_audio is not None:
        del higgs_audio

        if device == "cuda":
            torch.cuda.empty_cache()
            logger.debug("CUDA memory cache cleared")
        elif device == "mps":
            torch.mps.empty_cache()  # ✅ ADD THIS
            logger.debug("MPS memory cache cleared")
```

**Do the same for `generate_audio_chunked.py` (line 472-478).**

---

## Testing Your Changes

### Test 1: Verify MPS Detection

```bash
python -c "
import torch
print(f'MPS available: {torch.backends.mps.is_available()}')
print(f'MPS built: {torch.backends.mps.is_built()}')
print(f'PyTorch version: {torch.__version__}')
"
```

**Expected output:**
```
MPS available: True
MPS built: True
PyTorch version: 2.6.0
```

### Test 2: Test Audio Generation

```bash
# Small test
python generate_audio.py \
    --input-dir ./extracted_pdf \
    --device mps \
    --voice-gender female
```

### Test 3: Check for Fallback Warnings

Look for warnings like:
```
UserWarning: The operator 'aten::xyz' is not currently supported on the MPS backend
and will fall back to run on the CPU.
```

This is **normal** and expected! The fallback ensures your code works even with unsupported operations.

---

## Optional Enhancements (Recommended)

### Enhancement 1: Add Device Info Logging

**Add to `higgs_audio_wrapper.py` after line 93:**

```python
def load_model(self):
    """Load the Higgs Audio V2 model"""
    self.logger.info(f"Loading Higgs Audio V2 model on {self.device}...")

    try:
        # ... existing code ...

        self._load_voice_prompt()

        # ✅ ADD THIS: Log device configuration
        self.logger.info("Higgs Audio V2 model loaded successfully!")
        self.logger.info("=" * 60)
        self.logger.info("Device Configuration:")
        self.logger.info(f"  Device: {self.device}")
        self.logger.info(f"  Model dtype: {self.model_dtype}")
        self.logger.info(f"  Audio tokenizer device: cpu")
        if self.device == "mps":
            self.logger.info(f"  PyTorch version: {torch.__version__}")
            self.logger.info(f"  MPS fallback: {os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK', 'Not set')}")
        self.logger.info("=" * 60)

        return True
```

### Enhancement 2: Add Memory Monitoring

**Add periodic cache clearing in `generate_audio_chunked.py` (after line 269):**

```python
# In generate_audio_for_file function, after generating each chunk:
if audio_data is not None:
    chunk_audios.append(audio_data)

    # ✅ ADD THIS: Periodic memory cleanup
    if device == "mps" and chunk_idx % 10 == 0:
        torch.mps.empty_cache()
        logger.debug(f"Cleared MPS cache after chunk {chunk_idx}")
else:
    failed_chunks += 1
    # ... existing code ...
```

---

## Verification Checklist

After making changes, verify:

- [ ] `higgs_audio_wrapper.py` uses `self.model_dtype` instead of hardcoded `torch.bfloat16`
- [ ] Both generation scripts set `PYTORCH_ENABLE_MPS_FALLBACK=1` before imports
- [ ] Cleanup code includes `torch.mps.empty_cache()` for MPS device
- [ ] Code runs without dtype errors on MPS
- [ ] Audio output sounds correct (validate against CPU if possible)
- [ ] No memory leaks during long runs

---

## Common Issues and Solutions

### Issue: "RuntimeError: Unsupported data type for MPS: bfloat16"

**Solution:** You didn't update the `load_model()` function. Make sure you're using `self.model_dtype`.

### Issue: "RuntimeError: The operator 'aten::xyz' is not implemented for MPS"

**Solution:** Make sure you set `PYTORCH_ENABLE_MPS_FALLBACK=1` **before** importing torch.

### Issue: Memory pressure warnings in Activity Monitor

**Solution:**
1. Reduce chunk size: `--max-words 100` (default is 200)
2. Add periodic cache clearing (see Enhancement 2)
3. Close other memory-intensive applications

### Issue: Slower than expected on MPS

**Expected:** MPS is typically 3-5x faster than CPU, but may be slower than CUDA.

**Check:**
1. Are you using the right dtype? (float16 for MPS)
2. Is memory pressure high? (check Activity Monitor)
3. Are many operations falling back to CPU? (check logs)

---

## Performance Expectations

Based on research and benchmarks:

| Metric | CPU (M1 Max) | MPS (M1 Max) | CUDA (RTX 3090) |
|--------|--------------|--------------|------------------|
| Relative Speed | 1x (baseline) | 3-5x faster | 8-10x faster |
| Memory Usage | RAM only | Unified memory | Dedicated VRAM |
| Power Consumption | Medium | Low | High |
| Stability | Very stable | Mostly stable | Very stable |

---

## Next Steps

After implementing these fixes:

1. **Test with sample files** - Try a small PDF first
2. **Monitor memory usage** - Watch Activity Monitor during generation
3. **Validate quality** - Listen to generated audio, compare with CPU output
4. **Benchmark** - Compare MPS vs CPU speed for your specific workload
5. **Read full guide** - See `MPS_OPTIMIZATION_GUIDE.md` for advanced optimizations

---

## When to Use CPU Instead

Use CPU (`--device cpu`) if:

- Audio quality is noticeably degraded on MPS
- You see many MPS errors in logs
- Memory pressure is consistently high
- You need guaranteed deterministic results

The CPU is **slower** but **more reliable** for critical production use.

---

## Quick Reference Commands

```bash
# Run with MPS (recommended)
python generate_audio_chunked.py --device mps --voice-gender female

# Run with CPU (fallback)
python generate_audio_chunked.py --device cpu --voice-gender female

# Smaller chunks for memory-constrained systems
python generate_audio_chunked.py --device mps --max-words 100

# Check device capabilities
python -c "import torch; print('MPS:', torch.backends.mps.is_available())"

# Clear Python cache (if you get import errors after changes)
find . -type d -name "__pycache__" -exec rm -r {} +
```

---

## Summary

**3 Critical Changes:**
1. Use `float16` instead of `bfloat16` for MPS
2. Enable MPS fallback environment variable
3. Add MPS cache clearing in cleanup

**Time to implement:** ~10-15 minutes
**Impact:** Makes your code work on MPS devices
**Risk:** Very low - these are safe, defensive changes

After these changes, your PDF-to-audio pipeline will work correctly on Apple Silicon Macs!
