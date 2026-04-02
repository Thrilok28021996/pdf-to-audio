# PyTorch MPS Optimization Guide for Text-to-Speech on Apple Silicon

**Last Updated:** January 2025
**PyTorch Version:** 2.6.0
**Target Hardware:** Apple Silicon (M1/M2/M3) Macs
**Application:** Higgs Audio V2 Text-to-Speech Pipeline

---

## Table of Contents

1. [Executive Summary](#executive-summary)
2. [Common MPS Compatibility Issues](#common-mps-compatibility-issues)
3. [Operations Requiring CPU Fallback](#operations-requiring-cpu-fallback)
4. [Memory Management Best Practices](#memory-management-best-practices)
5. [Data Type Compatibility](#data-type-compatibility)
6. [Tensor Operations Special Handling](#tensor-operations-special-handling)
7. [Device Placement Strategies](#device-placement-strategies)
8. [Known Issues with Transformers](#known-issues-with-transformers)
9. [Audio Processing Considerations](#audio-processing-considerations)
10. [Recommended Code Improvements](#recommended-code-improvements)

---

## Executive Summary

PyTorch's MPS (Metal Performance Shaders) backend provides GPU acceleration on Apple Silicon, but it's still evolving with known limitations. Your current implementation (`higgs_audio_wrapper.py`) already includes some MPS-aware optimizations, but there are additional improvements to consider.

**Key Findings:**
- MPS support is **experimental** and not all operations are implemented
- **bfloat16 is NOT supported** on MPS (use float16 instead)
- **torch.compile() for MPS** is in early prototype stage (PyTorch 2.8+)
- Audio tokenizer operations may need CPU fallback
- Transformers library has known MPS compatibility issues

---

## 1. Common MPS Compatibility Issues

### 1.1 Non-Contiguous Tensor Bug (CRITICAL)

**Issue:** PyTorch's MPS backend has a kernel bug where certain operations (`addcmul_`, `addcdiv_`) silently fail when writing to non-contiguous output tensors.

**Affected PyTorch Versions:** Before 2.4
**Current Status:** Still affects random operations (`normal_`, `uniform_`) on macOS < 15

**Solution:**
```python
# Ensure tensors are contiguous before MPS operations
tensor = tensor.contiguous()
```

**Applied in your code:**
```python
# higgs_audio_wrapper.py, line 190
for k, v in batch.items():
    if isinstance(v, torch.Tensor):
        batch[k] = v.contiguous().to(self.device)  # Already implemented!
```

### 1.2 Missing Operations

**Common Missing Operations:**
- `aten::sgn.out` - Sign function
- `aten::isin.Tensor_Tensor_out` - Tensor membership testing (breaks T5 models)
- `cumsum` with int64 input
- Some 5D tensor operations in `scaled_dot_product_attention`

**Environment Variable Workaround:**
```bash
export PYTORCH_ENABLE_MPS_FALLBACK=1
```

**In Python (must be set BEFORE importing PyTorch):**
```python
import os
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'
import torch
```

### 1.3 Incorrect Numerical Results

**Issue:** Some transformer models produce different results on MPS vs CPU due to numerical precision differences.

**Reported Cases:**
- Text embedding models (June 2024)
- Transformer CausalLM models
- Training vs inference discrepancies

**Mitigation:**
- Validate outputs against CPU results during development
- Consider using CPU for final production runs if accuracy is critical

---

## 2. Operations Requiring CPU Fallback

### 2.1 Audio Processing Operations

Based on your Higgs Audio implementation, these operations may need CPU:

**Audio Tokenizer Operations:**
```python
# Current implementation (line 58-61)
audio_tokenizer_device = "cpu" if self.device == "mps" else self.device
self.audio_tokenizer = load_higgs_audio_tokenizer(
    self.tokenizer_path, device=audio_tokenizer_device
)
```
✅ **Already correctly using CPU for audio tokenizer on MPS!**

**Audio Decoding (line 216-222):**
```python
# Fix MPS compatibility: detach and move to CPU before decoding
if concat_audio_out_ids.device.type == "mps":
    concat_audio_out_ids_cpu = concat_audio_out_ids.detach().cpu()
else:
    concat_audio_out_ids_cpu = concat_audio_out_ids
```
✅ **Already implemented MPS-to-CPU transfer for decoding!**

### 2.2 Recommended Fallback Strategy

**Automatic Fallback Function:**
```python
def safe_mps_operation(func, tensor, fallback_to_cpu=True):
    """
    Execute operation with automatic CPU fallback if MPS fails.

    Args:
        func: Function to execute
        tensor: Input tensor
        fallback_to_cpu: Whether to fallback to CPU on error

    Returns:
        Result tensor
    """
    if tensor.device.type == "mps" and fallback_to_cpu:
        try:
            return func(tensor)
        except RuntimeError as e:
            if "MPS" in str(e) or "not currently supported" in str(e):
                logger.warning(f"MPS operation failed, falling back to CPU: {e}")
                tensor_cpu = tensor.cpu()
                result = func(tensor_cpu)
                return result.to("mps")
            raise
    else:
        return func(tensor)
```

---

## 3. Memory Management Best Practices

### 3.1 Unified Memory Architecture

Apple Silicon uses **unified memory** (shared between CPU and GPU), which has implications:

**Key Differences from CUDA:**
- No explicit GPU memory allocation
- Memory pressure affects the entire system
- Swapping to disk severely degrades performance

### 3.2 Memory Optimization Strategies

#### A. Set Memory Fraction Limit

```python
import torch

# Limit MPS memory to 80% of recommended maximum
torch.mps.set_per_process_memory_fraction(0.8)
```

#### B. Attention Slicing for Transformers

**For systems with < 64GB RAM:**
```python
from transformers import AutoModel

model = AutoModel.from_pretrained("model_name")

# Enable attention slicing to reduce memory pressure
if hasattr(model, 'enable_attention_slicing'):
    model.enable_attention_slicing()
```

**For Diffusion Models (if applicable):**
```python
from diffusers import DiffusionPipeline

pipe = DiffusionPipeline.from_pretrained("model_name")
pipe = pipe.to("mps")
pipe.enable_attention_slicing()  # ~20% memory reduction
```

#### C. Chunked Attention for Long Sequences

Your `generate_audio_chunked.py` already implements text chunking. For attention operations:

```python
def chunked_attention(query, key, value, chunk_size=512):
    """
    Compute attention in chunks to avoid Metal's buffer size limits.

    Args:
        query, key, value: Attention tensors
        chunk_size: Maximum sequence length per chunk

    Returns:
        Attention output
    """
    seq_len = query.size(1)

    if seq_len <= chunk_size or query.device.type != "mps":
        # Normal attention for short sequences or non-MPS devices
        return torch.nn.functional.scaled_dot_product_attention(query, key, value)

    # Chunked processing for long sequences on MPS
    outputs = []
    for i in range(0, seq_len, chunk_size):
        end = min(i + chunk_size, seq_len)
        chunk_output = torch.nn.functional.scaled_dot_product_attention(
            query[:, i:end],
            key[:, i:end],
            value[:, i:end]
        )
        outputs.append(chunk_output)

    return torch.cat(outputs, dim=1)
```

#### D. Explicit Memory Cleanup

**Update your cleanup code (line 271-273 in generate_audio.py):**
```python
finally:
    # Clean up resources
    if higgs_audio is not None:
        del higgs_audio

        if device == "cuda":
            torch.cuda.empty_cache()
            logger.debug("CUDA memory cache cleared")
        elif device == "mps":
            torch.mps.empty_cache()  # ADD THIS
            logger.debug("MPS memory cache cleared")
```

#### E. Environment Variables for Memory Control

```bash
# Set memory watermark ratio (0.0 = strict, 1.0 = lenient)
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0
```

---

## 4. Data Type Compatibility

### 4.1 Critical: bfloat16 NOT Supported on MPS

**Issue in your code (line 67):**
```python
self.model = HiggsAudioModel.from_pretrained(
    self.model_path,
    device_map=self.device,
    torch_dtype=torch.bfloat16,  # ⚠️ WILL FAIL ON MPS!
)
```

**Solution:**
```python
def select_dtype_for_device(device: str) -> torch.dtype:
    """
    Select appropriate dtype based on device.

    MPS does not support bfloat16 (as of PyTorch 2.6).
    Use float16 for MPS, bfloat16 for CUDA, float32 for CPU.
    """
    if device == "mps":
        return torch.float16  # FP16 supported on MPS
    elif device == "cuda":
        return torch.bfloat16  # BF16 optimal for CUDA
    else:
        return torch.float32  # FP32 for CPU

# Usage in HiggsAudioWrapper.__init__:
self.dtype = select_dtype_for_device(self.device)

# In load_model():
self.model = HiggsAudioModel.from_pretrained(
    self.model_path,
    device_map=self.device,
    torch_dtype=self.dtype,  # Device-appropriate dtype
)
```

### 4.2 Data Type Comparison

| Data Type | MPS Support | Precision | Memory | Use Case |
|-----------|-------------|-----------|--------|----------|
| float32 (FP32) | ✅ Yes | High | 4 bytes | CPU, high precision needed |
| float16 (FP16) | ✅ Yes | Medium | 2 bytes | **MPS recommended** |
| bfloat16 (BF16) | ❌ No (macOS Sonoma+ only in MPSGraph) | Medium | 2 bytes | CUDA only |
| float64 (FP64) | ❌ No | Very High | 8 bytes | Not supported |

### 4.3 Automatic Mixed Precision (AMP)

**For Training (if applicable):**
```python
from torch.cuda.amp import autocast

# MPS supports AMP with float16
with autocast(device_type='mps', dtype=torch.float16):
    output = model(input_data)
```

---

## 5. Tensor Operations Special Handling

### 5.1 View Operations and Memory Layout

**MPS Consideration:** View tensors share underlying storage. Ensure contiguous memory:

```python
def prepare_tensor_for_mps(tensor: torch.Tensor, device: str) -> torch.Tensor:
    """
    Prepare tensor for MPS device, ensuring proper memory layout.

    Args:
        tensor: Input tensor
        device: Target device

    Returns:
        Prepared tensor
    """
    if device == "mps":
        # Ensure contiguous memory before moving to MPS
        tensor = tensor.contiguous()

    return tensor.to(device)
```

### 5.2 In-Place Operations

**Avoid in-place operations on MPS when possible:**

```python
# Risky on MPS (especially for non-contiguous tensors)
tensor.add_(1.0)
tensor.mul_(2.0)

# Safer alternative
tensor = tensor + 1.0
tensor = tensor * 2.0
```

### 5.3 Reduction Operations

**Some reductions are slow on MPS:**

```python
import time

def benchmark_reduction(tensor, device):
    """Benchmark reduction performance."""
    start = time.time()
    result = tensor.sum()
    if device == "mps":
        torch.mps.synchronize()  # Wait for MPS operation
    elif device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.time() - start
    return result, elapsed

# For critical reductions on large tensors, consider CPU
if tensor.numel() > 1_000_000 and device == "mps":
    result = tensor.cpu().sum().to(device)
else:
    result = tensor.sum()
```

---

## 6. Device Placement Strategies

### 6.1 Mixed MPS/CPU Workflow

**Recommended Strategy for Your TTS Pipeline:**

```python
class OptimizedHiggsAudioWrapper(HiggsAudioWrapper):
    """
    Optimized wrapper with intelligent device placement.
    """

    def __init__(self, device=None, voice_gender="female", voice_prompt_name="en_woman"):
        super().__init__(device, voice_gender, voice_prompt_name)

        # Define which components should use which device
        self.model_device = device
        self.tokenizer_device = "cpu"  # Tokenizers always CPU
        self.audio_tokenizer_device = "cpu"  # Audio processing on CPU

    def load_model(self):
        """Load model with optimized device placement."""
        self.logger.info(f"Loading model on {self.model_device}...")

        try:
            # Audio tokenizer on CPU (already implemented correctly)
            self.audio_tokenizer = load_higgs_audio_tokenizer(
                self.tokenizer_path,
                device=self.audio_tokenizer_device
            )

            # Select dtype based on device
            model_dtype = torch.float16 if self.model_device == "mps" else torch.bfloat16

            # Main model on specified device
            self.model = HiggsAudioModel.from_pretrained(
                self.model_path,
                device_map=self.model_device,
                torch_dtype=model_dtype,
            )
            self.model.eval()

            # Tokenizer on CPU (text processing)
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)

            # Config on CPU
            self.config = AutoConfig.from_pretrained(self.model_path)

            # Initialize collator
            self.collator = HiggsAudioSampleCollator(
                whisper_processor=None,
                audio_in_token_id=self.config.audio_in_token_idx,
                audio_out_token_id=self.config.audio_out_token_idx,
                audio_stream_bos_id=self.config.audio_stream_bos_id,
                audio_stream_eos_id=self.config.audio_stream_eos_id,
                encode_whisper_embed=self.config.encode_whisper_embed,
                pad_token_id=self.config.pad_token_id,
                return_audio_in_tokens=self.config.encode_audio_in_tokens,
                use_delay_pattern=self.config.use_delay_pattern,
                round_to=1,
                audio_num_codebooks=self.config.audio_num_codebooks,
            )

            self._load_voice_prompt()

            self.logger.info(f"Model loaded successfully!")
            self.logger.info(f"  Model device: {self.model_device}")
            self.logger.info(f"  Model dtype: {model_dtype}")
            self.logger.info(f"  Audio tokenizer device: {self.audio_tokenizer_device}")

            return True

        except Exception as e:
            self.logger.error(f"Error loading model: {e}", exc_info=True)
            return False
```

### 6.2 Device-Agnostic Code Pattern

```python
def get_optimal_device() -> str:
    """
    Get optimal device with preference order: MPS > CUDA > CPU.

    Returns:
        Device string
    """
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return "mps"
    elif torch.cuda.is_available():
        return "cuda"
    else:
        return "cpu"

def move_batch_to_device(batch: dict, device: str) -> dict:
    """
    Move batch data to device with proper handling.

    Args:
        batch: Dictionary of tensors
        device: Target device

    Returns:
        Batch on target device
    """
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            # Ensure contiguous for MPS
            if device == "mps":
                batch[k] = v.contiguous().to(device)
            else:
                batch[k] = v.to(device)
    return batch
```

---

## 7. Known Issues with Transformers

### 7.1 Documented Issues (2024-2025)

| Issue | Status | Workaround |
|-------|--------|------------|
| T5 models crash on MPS | Open (Issue #31737) | Use transformers ~=4.39.0 or CPU |
| Incorrect inference results | Open (Issue #128435) | Validate against CPU outputs |
| macOS 14.4 regression | Fixed in PyTorch 2.2.0+ | Upgrade PyTorch |
| Non-contiguous tensor bugs | Partially fixed | Use `.contiguous()` |
| `isin` operator missing | Open | Enable MPS fallback |

### 7.2 Transformers-Specific Workarounds

```python
import os
import torch
from transformers import AutoModel

# Set environment before imports
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'

# For T5 models specifically
def load_t5_safe(model_name: str, device: str):
    """
    Load T5 model with MPS compatibility checks.
    """
    if device == "mps":
        # Check transformers version
        import transformers
        version = transformers.__version__

        if version >= "4.42.0":
            logger.warning(
                f"Transformers {version} has known MPS issues with T5. "
                f"Consider downgrading to 4.39.0 or using CPU."
            )
            # Optionally force CPU
            device = "cpu"

    model = AutoModel.from_pretrained(model_name)
    model = model.to(device)
    return model
```

### 7.3 Attention Mechanism Issues

**Scaled Dot Product Attention:**
```python
# May crash on MPS with 5D tensors
# GitHub Issue #103343

def safe_attention(query, key, value, device):
    """
    Compute attention with MPS safety checks.
    """
    if device == "mps" and query.dim() >= 5:
        # Move to CPU for high-dimensional attention
        q_cpu = query.cpu()
        k_cpu = key.cpu()
        v_cpu = value.cpu()

        output = torch.nn.functional.scaled_dot_product_attention(
            q_cpu, k_cpu, v_cpu
        )

        return output.to(device)
    else:
        return torch.nn.functional.scaled_dot_product_attention(
            query, key, value
        )
```

---

## 8. Audio Processing Considerations

### 8.1 NumPy/SciPy to Tensor Conversion

**Issue:** Large NumPy array conversions can cause memory corruption on MPS.

**Your current code (generate_audio.py, line 37-60):**
```python
def normalize_audio(audio_data: np.ndarray) -> np.ndarray:
    """Normalize audio data to int16 format."""
    if audio_data.dtype == np.int16:
        return audio_data

    max_val = np.max(np.abs(audio_data))
    if max_val > 0:
        normalized_audio = (
            audio_data / max_val * AudioConfig.MAX_AUDIO_VALUE
        ).astype("int16")
    else:
        normalized_audio = audio_data.astype("int16")

    return normalized_audio
```

✅ **This is correct - audio normalization stays in NumPy!**

**Safe Conversion Pattern:**
```python
def safe_numpy_to_tensor(array: np.ndarray, device: str) -> torch.Tensor:
    """
    Safely convert NumPy array to PyTorch tensor.

    For large arrays on MPS, this prevents memory corruption.

    Args:
        array: NumPy array
        device: Target device

    Returns:
        PyTorch tensor
    """
    # Always convert via CPU first
    tensor = torch.from_numpy(array)

    # For MPS, ensure contiguous and proper dtype
    if device == "mps":
        if tensor.dtype == torch.float64:
            tensor = tensor.float()  # Convert float64 to float32
        tensor = tensor.contiguous()

    return tensor.to(device)

def safe_tensor_to_numpy(tensor: torch.Tensor) -> np.ndarray:
    """
    Safely convert PyTorch tensor to NumPy array.

    Args:
        tensor: PyTorch tensor

    Returns:
        NumPy array
    """
    # Always move to CPU first
    if tensor.device.type != "cpu":
        tensor = tensor.cpu()

    # Detach from computational graph
    tensor = tensor.detach()

    return tensor.numpy()
```

### 8.2 Audio Tokenizer Device Placement

**Your current implementation (line 58-61) is optimal:**
```python
audio_tokenizer_device = "cpu" if self.device == "mps" else self.device
self.audio_tokenizer = load_higgs_audio_tokenizer(
    self.tokenizer_path, device=audio_tokenizer_device
)
```

✅ **Correct strategy:** Audio tokenizers use operations not well-supported on MPS.

### 8.3 Batch Processing for Audio

**Your chunked approach is excellent.** Additional optimization:

```python
def process_audio_chunks_optimized(
    chunks: List[str],
    higgs_audio: HiggsAudioWrapper,
    device: str
) -> List[np.ndarray]:
    """
    Process audio chunks with memory-efficient batching.

    Args:
        chunks: List of text chunks
        higgs_audio: Audio wrapper
        device: Device to use

    Returns:
        List of audio arrays
    """
    audio_outputs = []

    for i, chunk in enumerate(chunks):
        # Generate audio
        audio_data = higgs_audio.generate_audio(chunk)
        audio_outputs.append(audio_data)

        # Periodic memory cleanup on MPS
        if device == "mps" and (i + 1) % 10 == 0:
            torch.mps.empty_cache()

    return audio_outputs
```

### 8.4 SciPy Acceleration on Apple Silicon

**Install optimized NumPy/SciPy:**
```bash
# Use Accelerate framework for faster NumPy operations
conda install "libblas=*=*accelerate"

# Or with pip
pip install numpy --config-settings=setup-args="-Duse-accelerate=true"
```

**Verify Accelerate is being used:**
```python
import numpy as np
print(np.show_config())
# Should show "accelerate" or "veclib" in BLAS/LAPACK section
```

---

## 9. Device Placement Strategies (Advanced)

### 9.1 Pipeline Parallelism

**For complex multi-stage pipelines:**

```python
class PipelinedTTS:
    """
    TTS pipeline with optimized device placement.
    """

    def __init__(self):
        self.text_processor_device = "cpu"  # Text tokenization
        self.model_device = "mps"  # Main model
        self.audio_decoder_device = "cpu"  # Audio decoding

    def generate(self, text: str) -> np.ndarray:
        """Generate audio with pipelined device usage."""

        # Stage 1: Text processing (CPU)
        tokens = self.tokenize_on_cpu(text)

        # Stage 2: Model inference (MPS)
        embeddings = self.model_inference_on_mps(tokens)

        # Stage 3: Audio decoding (CPU)
        audio = self.decode_audio_on_cpu(embeddings)

        return audio
```

### 9.2 Automatic Device Selection with Profiling

```python
import time
from typing import Dict, Callable

def benchmark_device_performance(
    func: Callable,
    input_data: torch.Tensor,
    devices: List[str] = ["cpu", "mps"]
) -> Dict[str, float]:
    """
    Benchmark function performance across devices.

    Args:
        func: Function to benchmark
        input_data: Input tensor
        devices: Devices to test

    Returns:
        Dictionary of device -> execution time
    """
    results = {}

    for device in devices:
        if device == "mps" and not torch.backends.mps.is_available():
            continue
        if device == "cuda" and not torch.cuda.is_available():
            continue

        # Move data to device
        data = input_data.to(device)

        # Warmup
        for _ in range(3):
            _ = func(data)

        # Benchmark
        start = time.time()
        for _ in range(10):
            result = func(data)
            if device == "mps":
                torch.mps.synchronize()
            elif device == "cuda":
                torch.cuda.synchronize()
        elapsed = (time.time() - start) / 10

        results[device] = elapsed

    return results

# Usage
def select_best_device_for_operation(operation_type: str) -> str:
    """
    Select best device based on operation type.

    Args:
        operation_type: Type of operation (e.g., "attention", "tokenization")

    Returns:
        Best device string
    """
    # Pre-benchmarked results (run once, cache)
    device_preferences = {
        "tokenization": "cpu",  # CPU faster for tokenization
        "attention": "mps",  # MPS good for attention
        "audio_decode": "cpu",  # Audio decoding on CPU
        "model_forward": "mps",  # Model inference on MPS
    }

    return device_preferences.get(operation_type, "mps")
```

---

## 10. Recommended Code Improvements

### 10.1 Priority 1: Fix bfloat16 Issue

**File:** `higgs_audio_wrapper.py`
**Line:** 67

**Current Code:**
```python
self.model = HiggsAudioModel.from_pretrained(
    self.model_path,
    device_map=self.device,
    torch_dtype=torch.bfloat16,  # ⚠️ BREAKS ON MPS
)
```

**Recommended Fix:**
```python
def __init__(self, device=None, voice_gender="female", voice_prompt_name="en_woman"):
    # ... existing code ...

    # Select dtype based on device
    if self.device == "mps":
        self.model_dtype = torch.float16
    elif self.device == "cuda":
        self.model_dtype = torch.bfloat16
    else:
        self.model_dtype = torch.float32

def load_model(self):
    # ... existing code ...

    self.model = HiggsAudioModel.from_pretrained(
        self.model_path,
        device_map=self.device,
        torch_dtype=self.model_dtype,  # ✅ Device-appropriate dtype
    )
```

### 10.2 Priority 2: Add MPS Memory Cleanup

**File:** `generate_audio.py` and `generate_audio_chunked.py`
**Line:** 271-273 (generate_audio.py)

**Current Code:**
```python
finally:
    if higgs_audio is not None:
        del higgs_audio
        if device == "cuda":
            torch.cuda.empty_cache()
```

**Recommended Fix:**
```python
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

### 10.3 Priority 3: Add MPS Fallback Environment Variable

**File:** `generate_audio.py` and `generate_audio_chunked.py`
**Location:** Top of file, before imports

**Add:**
```python
"""
Generate audio from extracted text files using Higgs Audio V2.
"""
import os

# Enable MPS fallback for unsupported operations
# Must be set BEFORE importing torch
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'

import argparse
import sys
from pathlib import Path
# ... rest of imports
```

### 10.4 Priority 4: Add Device Info Logging

**File:** `higgs_audio_wrapper.py`
**Function:** `load_model()`

**Add after successful model loading:**
```python
def load_model(self):
    # ... existing code ...

    self.logger.info("Higgs Audio V2 model loaded successfully!")

    # Add device diagnostics
    self._log_device_info()

    return True

def _log_device_info(self):
    """Log device and configuration information."""
    self.logger.info("="*60)
    self.logger.info("Device Configuration:")
    self.logger.info(f"  Device: {self.device}")
    self.logger.info(f"  Model dtype: {self.model_dtype}")
    self.logger.info(f"  Audio tokenizer device: {self.audio_tokenizer.device if hasattr(self.audio_tokenizer, 'device') else 'cpu'}")

    if self.device == "mps":
        self.logger.info(f"  PyTorch version: {torch.__version__}")
        self.logger.info(f"  MPS available: {torch.backends.mps.is_available()}")
        self.logger.info(f"  MPS fallback enabled: {os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK', 'Not set')}")

    self.logger.info("="*60)
```

### 10.5 Priority 5: Add Validation Mode

**File:** `higgs_audio_wrapper.py`

**Add method for accuracy validation:**
```python
def validate_against_cpu(self, text: str, tolerance: float = 1e-3) -> bool:
    """
    Validate MPS output against CPU to ensure correctness.

    Args:
        text: Test text
        tolerance: Maximum acceptable difference

    Returns:
        True if outputs match within tolerance
    """
    if self.device == "cpu":
        self.logger.warning("Already using CPU, skipping validation")
        return True

    # Generate with current device (MPS)
    audio_mps = self.generate_audio(text, max_new_tokens=512)

    # Temporarily switch to CPU
    original_device = self.device
    self.device = "cpu"
    self.model = self.model.to("cpu")

    # Generate with CPU
    audio_cpu = self.generate_audio(text, max_new_tokens=512)

    # Restore original device
    self.device = original_device
    self.model = self.model.to(original_device)

    # Compare outputs
    diff = np.abs(audio_mps - audio_cpu).mean()
    max_diff = np.abs(audio_mps - audio_cpu).max()

    self.logger.info(f"Validation Results:")
    self.logger.info(f"  Mean absolute difference: {diff:.6f}")
    self.logger.info(f"  Max absolute difference: {max_diff:.6f}")

    is_valid = diff < tolerance
    if not is_valid:
        self.logger.warning(
            f"MPS output differs from CPU by {diff:.6f} (tolerance: {tolerance})"
        )
    else:
        self.logger.info("✓ MPS output validated against CPU")

    return is_valid
```

---

## Performance Expectations

### Typical Performance Metrics

Based on research and benchmarks:

| Metric | MPS (M1/M2/M3) | CUDA (RTX 3090) | CPU (M1 Max) |
|--------|----------------|-----------------|---------------|
| Epoch time (training) | 10-14s | 6-8s | 30-40s |
| Inference speedup | 3-5x vs CPU | 8-10x vs CPU | 1x baseline |
| Memory efficiency | Unified (good) | Dedicated (best) | RAM only |
| Power consumption | Low | High | Lowest |
| Maturity | Experimental | Production | Stable |

### When to Use Each Device

**Use MPS when:**
- ✅ Developing/testing on Mac
- ✅ Memory < 64GB (unified memory helps)
- ✅ Power efficiency important
- ✅ Model fits in memory
- ✅ Operations are supported

**Use CPU when:**
- ✅ MPS operations fail
- ✅ Accuracy is critical (validate first)
- ✅ Operation not supported on MPS
- ✅ Small batch sizes
- ✅ Text/audio tokenization

**Use CUDA when:**
- ✅ Production deployment
- ✅ Large-scale training
- ✅ Maximum performance needed
- ✅ Full operation support required

---

## Quick Reference: Common Fixes

### Issue: "MPS backend doesn't implement the operator 'aten::xyz'"

**Fix:**
```bash
export PYTORCH_ENABLE_MPS_FALLBACK=1
python your_script.py
```

### Issue: "BFloat16 is not supported on MPS"

**Fix:**
```python
# Change from:
torch_dtype=torch.bfloat16

# To:
torch_dtype=torch.float16 if device == "mps" else torch.bfloat16
```

### Issue: "RuntimeError: Expected all tensors to be on the same device"

**Fix:**
```python
# Ensure all tensors are on the same device
for k, v in batch.items():
    if isinstance(v, torch.Tensor):
        batch[k] = v.contiguous().to(device)
```

### Issue: Memory errors or slow performance

**Fix:**
```python
# Clear cache periodically
if device == "mps":
    torch.mps.empty_cache()

# Reduce batch size or chunk size
AudioConfig.MAX_WORDS_PER_CHUNK = 100  # Reduce from 200
```

### Issue: Different results on MPS vs CPU

**Fix:**
```python
# Validate critical operations on CPU
if accuracy_critical:
    tensor = tensor.cpu()
    result = operation(tensor)
    result = result.to("mps")
```

---

## Testing Checklist

Before deploying MPS-optimized code:

- [ ] Test with `PYTORCH_ENABLE_MPS_FALLBACK=1`
- [ ] Validate outputs against CPU (for sample inputs)
- [ ] Monitor memory usage (Activity Monitor → Memory Pressure)
- [ ] Test with various text lengths (short, medium, long)
- [ ] Verify audio quality (listen to samples)
- [ ] Check for memory leaks (multiple generation cycles)
- [ ] Test error handling (invalid inputs)
- [ ] Benchmark performance vs CPU
- [ ] Test with different voice styles/genders
- [ ] Verify chunk concatenation quality

---

## Additional Resources

### Official Documentation
- [PyTorch MPS Backend](https://pytorch.org/docs/stable/notes/mps.html)
- [Apple Metal PyTorch](https://developer.apple.com/metal/pytorch/)
- [PyTorch MPS Environment Variables](https://pytorch.org/docs/stable/mps_environment_variables.html)

### Key GitHub Issues
- [torch.compile on MPS tracker (#150121)](https://github.com/pytorch/pytorch/issues/150121)
- [MPS transformers inference issues (#128435)](https://github.com/pytorch/pytorch/issues/128435)
- [T5 MPS support (#31737)](https://github.com/huggingface/transformers/issues/31737)

### Community Resources
- [HuggingFace Apple Silicon Guide](https://huggingface.co/docs/transformers/en/perf_train_special)
- [PyTorch Forums - MPS Section](https://discuss.pytorch.org/c/mps/14)

---

## Conclusion

Your current implementation (`higgs_audio_wrapper.py`) already includes several MPS best practices:

✅ **What you're doing right:**
1. Audio tokenizer on CPU for MPS devices
2. Contiguous tensor handling before device transfer
3. MPS-to-CPU transfer for audio decoding
4. Device auto-detection

⚠️ **Critical fixes needed:**
1. **bfloat16 → float16** for MPS (Priority 1)
2. Add `torch.mps.empty_cache()` in cleanup
3. Set `PYTORCH_ENABLE_MPS_FALLBACK=1` environment variable

🚀 **Recommended enhancements:**
1. Add device configuration logging
2. Implement validation mode (MPS vs CPU)
3. Add memory usage monitoring
4. Consider chunked attention for very long texts

The MPS backend is suitable for development and moderate production use on Apple Silicon. For critical applications, validate against CPU outputs and be prepared to fallback to CPU for specific operations.
