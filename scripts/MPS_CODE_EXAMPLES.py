"""
PyTorch MPS Optimization Code Examples
Ready-to-use code snippets for Apple Silicon optimization
"""

import os
import torch
import numpy as np
from typing import Optional, Dict, List, Callable
import logging

# =============================================================================
# 1. ENVIRONMENT SETUP
# =============================================================================

def setup_mps_environment():
    """
    Set up environment variables for optimal MPS performance.
    Must be called BEFORE importing torch.
    """
    # Enable fallback to CPU for unsupported operations
    os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'

    # Memory management (optional)
    os.environ['PYTORCH_MPS_HIGH_WATERMARK_RATIO'] = '0.0'

    print("MPS environment configured")


# =============================================================================
# 2. DEVICE SELECTION
# =============================================================================

def get_optimal_device(prefer_mps: bool = True) -> str:
    """
    Get optimal device with preference order.

    Args:
        prefer_mps: Whether to prefer MPS over CUDA if both available

    Returns:
        Device string: "mps", "cuda", or "cpu"
    """
    if prefer_mps:
        # MPS > CUDA > CPU
        if torch.backends.mps.is_available() and torch.backends.mps.is_built():
            return "mps"
        elif torch.cuda.is_available():
            return "cuda"
        else:
            return "cpu"
    else:
        # CUDA > MPS > CPU
        if torch.cuda.is_available():
            return "cuda"
        elif torch.backends.mps.is_available() and torch.backends.mps.is_built():
            return "mps"
        else:
            return "cpu"


def get_device_info(device: str) -> Dict[str, str]:
    """
    Get detailed device information.

    Args:
        device: Device string

    Returns:
        Dictionary with device information
    """
    info = {
        "device": device,
        "pytorch_version": torch.__version__,
    }

    if device == "mps":
        info.update({
            "mps_available": str(torch.backends.mps.is_available()),
            "mps_built": str(torch.backends.mps.is_built()),
            "fallback_enabled": os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK', 'Not set'),
        })
    elif device == "cuda":
        info.update({
            "cuda_version": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A",
            "gpu_memory": f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB" if torch.cuda.is_available() else "N/A",
        })

    return info


# =============================================================================
# 3. DATA TYPE SELECTION
# =============================================================================

def select_dtype_for_device(device: str) -> torch.dtype:
    """
    Select appropriate dtype based on device.

    MPS does not support bfloat16 (as of PyTorch 2.6).
    Use float16 for MPS, bfloat16 for CUDA, float32 for CPU.

    Args:
        device: Target device

    Returns:
        Appropriate torch dtype
    """
    if device == "mps":
        return torch.float16  # FP16 supported on MPS
    elif device == "cuda":
        return torch.bfloat16  # BF16 optimal for CUDA (if supported)
    else:
        return torch.float32  # FP32 for CPU


def convert_dtype_safe(tensor: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
    """
    Safely convert tensor dtype with device-specific handling.

    Args:
        tensor: Input tensor
        target_dtype: Target dtype

    Returns:
        Converted tensor
    """
    # MPS doesn't support float64
    if tensor.device.type == "mps" and tensor.dtype == torch.float64:
        tensor = tensor.float()  # Convert to float32 first

    return tensor.to(target_dtype)


# =============================================================================
# 4. MEMORY MANAGEMENT
# =============================================================================

def set_mps_memory_limit(fraction: float = 0.8):
    """
    Set memory fraction limit for MPS.

    Args:
        fraction: Fraction of recommended maximum (0.0-1.0)
    """
    if torch.backends.mps.is_available():
        torch.mps.set_per_process_memory_fraction(fraction)
        print(f"MPS memory limit set to {fraction*100}%")


def clear_device_cache(device: str, logger: Optional[logging.Logger] = None):
    """
    Clear device memory cache.

    Args:
        device: Device string
        logger: Optional logger
    """
    if device == "cuda":
        torch.cuda.empty_cache()
        if logger:
            logger.debug("CUDA memory cache cleared")
    elif device == "mps":
        torch.mps.empty_cache()
        if logger:
            logger.debug("MPS memory cache cleared")


def periodic_cache_clear(iteration: int, device: str, interval: int = 10):
    """
    Periodically clear cache during long-running processes.

    Args:
        iteration: Current iteration number
        device: Device string
        interval: Clear every N iterations
    """
    if (iteration + 1) % interval == 0:
        clear_device_cache(device)


# =============================================================================
# 5. TENSOR OPERATIONS
# =============================================================================

def prepare_tensor_for_mps(tensor: torch.Tensor, device: str) -> torch.Tensor:
    """
    Prepare tensor for MPS device, ensuring proper memory layout.

    Args:
        tensor: Input tensor
        device: Target device

    Returns:
        Prepared tensor on target device
    """
    if device == "mps":
        # Ensure contiguous memory before moving to MPS
        tensor = tensor.contiguous()

        # MPS doesn't support float64
        if tensor.dtype == torch.float64:
            tensor = tensor.float()

    return tensor.to(device)


def move_batch_to_device(batch: Dict, device: str) -> Dict:
    """
    Move batch data to device with proper handling.

    Args:
        batch: Dictionary of tensors and other data
        device: Target device

    Returns:
        Batch with tensors on target device
    """
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            batch[k] = prepare_tensor_for_mps(v, device)
    return batch


def safe_mps_operation(
    func: Callable,
    tensor: torch.Tensor,
    fallback_to_cpu: bool = True,
    logger: Optional[logging.Logger] = None
) -> torch.Tensor:
    """
    Execute operation with automatic CPU fallback if MPS fails.

    Args:
        func: Function to execute
        tensor: Input tensor
        fallback_to_cpu: Whether to fallback to CPU on error
        logger: Optional logger

    Returns:
        Result tensor
    """
    if tensor.device.type == "mps" and fallback_to_cpu:
        try:
            return func(tensor)
        except RuntimeError as e:
            error_msg = str(e)
            if "MPS" in error_msg or "not currently supported" in error_msg:
                if logger:
                    logger.warning(f"MPS operation failed, falling back to CPU: {e}")

                tensor_cpu = tensor.cpu()
                result = func(tensor_cpu)
                return result.to("mps")
            raise
    else:
        return func(tensor)


# =============================================================================
# 6. NUMPY CONVERSION
# =============================================================================

def safe_numpy_to_tensor(
    array: np.ndarray,
    device: str,
    dtype: Optional[torch.dtype] = None
) -> torch.Tensor:
    """
    Safely convert NumPy array to PyTorch tensor.

    For large arrays on MPS, this prevents memory corruption.

    Args:
        array: NumPy array
        device: Target device
        dtype: Optional target dtype

    Returns:
        PyTorch tensor
    """
    # Always convert via CPU first
    tensor = torch.from_numpy(array)

    # Convert dtype if specified
    if dtype is not None:
        tensor = tensor.to(dtype)

    # For MPS, ensure proper dtype and contiguous memory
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


# =============================================================================
# 7. AUDIO PROCESSING SPECIFIC
# =============================================================================

def normalize_audio_safe(audio_data: np.ndarray, max_value: int = 32767) -> np.ndarray:
    """
    Normalize audio data to int16 format safely.

    Args:
        audio_data: Audio data array
        max_value: Maximum audio value (default: 32767 for int16)

    Returns:
        Normalized audio as int16 array
    """
    if audio_data.dtype == np.int16:
        return audio_data

    # Prevent division by zero
    max_val = np.max(np.abs(audio_data))
    if max_val > 0:
        normalized_audio = (audio_data / max_val * max_value).astype("int16")
    else:
        # Audio is silent, just convert type
        normalized_audio = audio_data.astype("int16")

    return normalized_audio


def decode_audio_on_cpu(
    audio_codes: torch.Tensor,
    decoder_func: Callable,
    original_device: str
) -> np.ndarray:
    """
    Decode audio codes on CPU (MPS-compatible pattern).

    Args:
        audio_codes: Encoded audio tensor
        decoder_func: Audio decoder function
        original_device: Original device to return to

    Returns:
        Decoded audio as numpy array
    """
    # Move to CPU for decoding
    if audio_codes.device.type == "mps":
        audio_codes_cpu = audio_codes.detach().cpu()
    else:
        audio_codes_cpu = audio_codes

    # Decode on CPU
    audio_waveform = decoder_func(audio_codes_cpu)

    # Convert to numpy
    if isinstance(audio_waveform, torch.Tensor):
        audio_waveform = audio_waveform.cpu().numpy()

    return audio_waveform


# =============================================================================
# 8. MODEL LOADING
# =============================================================================

def load_model_with_device_dtype(
    model_class,
    model_path: str,
    device: str,
    use_bfloat16: bool = False
):
    """
    Load model with appropriate dtype for device.

    Args:
        model_class: Model class to instantiate
        model_path: Path to model weights
        device: Target device
        use_bfloat16: Whether to prefer bfloat16 (CUDA only)

    Returns:
        Loaded model on device
    """
    # Select dtype based on device
    if device == "mps":
        dtype = torch.float16
    elif device == "cuda" and use_bfloat16:
        dtype = torch.bfloat16
    else:
        dtype = torch.float32

    # Load model
    model = model_class.from_pretrained(
        model_path,
        device_map=device,
        torch_dtype=dtype,
    )

    model.eval()

    return model, dtype


# =============================================================================
# 9. VALIDATION
# =============================================================================

def validate_mps_vs_cpu(
    func: Callable,
    input_data: torch.Tensor,
    tolerance: float = 1e-3,
    logger: Optional[logging.Logger] = None
) -> bool:
    """
    Validate MPS output against CPU to ensure correctness.

    Args:
        func: Function to validate
        input_data: Input tensor (on MPS)
        tolerance: Maximum acceptable difference
        logger: Optional logger

    Returns:
        True if outputs match within tolerance
    """
    if input_data.device.type != "mps":
        if logger:
            logger.warning("Input not on MPS, skipping validation")
        return True

    # Generate with MPS
    with torch.inference_mode():
        output_mps = func(input_data)

    # Generate with CPU
    input_cpu = input_data.cpu()
    with torch.inference_mode():
        output_cpu = func(input_cpu)

    # Move MPS output to CPU for comparison
    output_mps_cpu = output_mps.cpu() if isinstance(output_mps, torch.Tensor) else output_mps

    # Compare
    if isinstance(output_mps_cpu, torch.Tensor) and isinstance(output_cpu, torch.Tensor):
        diff = torch.abs(output_mps_cpu - output_cpu)
        mean_diff = diff.mean().item()
        max_diff = diff.max().item()
    else:
        # NumPy arrays
        diff = np.abs(output_mps_cpu - output_cpu)
        mean_diff = np.mean(diff)
        max_diff = np.max(diff)

    if logger:
        logger.info(f"MPS Validation:")
        logger.info(f"  Mean absolute difference: {mean_diff:.6f}")
        logger.info(f"  Max absolute difference: {max_diff:.6f}")

    is_valid = mean_diff < tolerance

    if not is_valid and logger:
        logger.warning(f"MPS output differs from CPU by {mean_diff:.6f} (tolerance: {tolerance})")
    elif logger:
        logger.info("✓ MPS output validated against CPU")

    return is_valid


# =============================================================================
# 10. PERFORMANCE MONITORING
# =============================================================================

import time

def benchmark_device_performance(
    func: Callable,
    input_data: torch.Tensor,
    devices: Optional[List[str]] = None,
    num_warmup: int = 3,
    num_iterations: int = 10
) -> Dict[str, float]:
    """
    Benchmark function performance across devices.

    Args:
        func: Function to benchmark
        input_data: Input tensor
        devices: List of devices to test (default: ["cpu", "mps"])
        num_warmup: Number of warmup iterations
        num_iterations: Number of timed iterations

    Returns:
        Dictionary of device -> execution time (seconds)
    """
    if devices is None:
        devices = ["cpu"]
        if torch.backends.mps.is_available():
            devices.append("mps")
        if torch.cuda.is_available():
            devices.append("cuda")

    results = {}

    for device in devices:
        # Skip unavailable devices
        if device == "mps" and not torch.backends.mps.is_available():
            continue
        if device == "cuda" and not torch.cuda.is_available():
            continue

        # Move data to device
        data = input_data.to(device)

        # Warmup
        for _ in range(num_warmup):
            _ = func(data)

        # Synchronize
        if device == "mps":
            torch.mps.synchronize()
        elif device == "cuda":
            torch.cuda.synchronize()

        # Benchmark
        start = time.time()
        for _ in range(num_iterations):
            result = func(data)

            # Ensure operation completes
            if device == "mps":
                torch.mps.synchronize()
            elif device == "cuda":
                torch.cuda.synchronize()

        elapsed = (time.time() - start) / num_iterations
        results[device] = elapsed

    return results


def log_device_info(device: str, logger: logging.Logger):
    """
    Log detailed device information.

    Args:
        device: Device string
        logger: Logger instance
    """
    logger.info("=" * 60)
    logger.info("Device Configuration:")
    logger.info(f"  Device: {device}")
    logger.info(f"  PyTorch version: {torch.__version__}")

    if device == "mps":
        logger.info(f"  MPS available: {torch.backends.mps.is_available()}")
        logger.info(f"  MPS built: {torch.backends.mps.is_built()}")
        logger.info(f"  MPS fallback enabled: {os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK', 'Not set')}")
        logger.info(f"  Recommended dtype: {select_dtype_for_device(device)}")
    elif device == "cuda":
        logger.info(f"  CUDA version: {torch.version.cuda}")
        logger.info(f"  GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"  GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    else:
        logger.info(f"  CPU: Using CPU backend")

    logger.info("=" * 60)


# =============================================================================
# 11. ATTENTION OPTIMIZATION
# =============================================================================

def chunked_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    chunk_size: int = 512,
    device: Optional[str] = None
) -> torch.Tensor:
    """
    Compute attention in chunks to avoid Metal's buffer size limits.

    Useful for long sequences on MPS.

    Args:
        query: Query tensor [batch, seq_len, dim]
        key: Key tensor [batch, seq_len, dim]
        value: Value tensor [batch, seq_len, dim]
        chunk_size: Maximum sequence length per chunk
        device: Device type (auto-detected if None)

    Returns:
        Attention output
    """
    if device is None:
        device = query.device.type

    seq_len = query.size(1)

    # Use normal attention for short sequences or non-MPS devices
    if seq_len <= chunk_size or device != "mps":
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


# =============================================================================
# 12. COMPLETE EXAMPLE: TTS MODEL WRAPPER
# =============================================================================

class MPSOptimizedTTSWrapper:
    """
    Example TTS wrapper with MPS optimizations.
    """

    def __init__(self, model_path: str, device: Optional[str] = None):
        """
        Initialize wrapper.

        Args:
            model_path: Path to model
            device: Target device (auto-selected if None)
        """
        # Setup environment (must be before torch import)
        setup_mps_environment()

        self.device = device or get_optimal_device()
        self.dtype = select_dtype_for_device(self.device)
        self.model_path = model_path

        # Component device assignments
        self.model_device = self.device
        self.audio_tokenizer_device = "cpu"  # Audio operations on CPU

        self.model = None
        self.audio_tokenizer = None

        print(f"Initialized TTS wrapper:")
        print(f"  Device: {self.device}")
        print(f"  Dtype: {self.dtype}")

    def load_model(self, model_class, tokenizer_loader):
        """
        Load model with optimized settings.

        Args:
            model_class: Model class
            tokenizer_loader: Tokenizer loading function
        """
        # Load main model
        self.model = model_class.from_pretrained(
            self.model_path,
            device_map=self.model_device,
            torch_dtype=self.dtype,
        )
        self.model.eval()

        # Load audio tokenizer on CPU (better for MPS)
        self.audio_tokenizer = tokenizer_loader(
            device=self.audio_tokenizer_device
        )

        print(f"Model loaded successfully on {self.device}")

    @torch.inference_mode()
    def generate_audio(self, text: str, max_tokens: int = 2048) -> np.ndarray:
        """
        Generate audio from text.

        Args:
            text: Input text
            max_tokens: Maximum tokens to generate

        Returns:
            Audio waveform as numpy array
        """
        # Tokenize (CPU operation)
        tokens = self._tokenize(text)

        # Prepare batch and move to device
        batch = {"input_ids": tokens}
        batch = move_batch_to_device(batch, self.device)

        # Generate on model device (MPS/CUDA)
        output = self.model.generate(**batch, max_new_tokens=max_tokens)

        # Decode audio on CPU
        audio = decode_audio_on_cpu(
            output,
            self.audio_tokenizer.decode,
            self.device
        )

        # Normalize
        audio = normalize_audio_safe(audio)

        return audio

    def _tokenize(self, text: str) -> torch.Tensor:
        """Tokenize text (always on CPU)."""
        # Tokenization logic here
        pass

    def cleanup(self):
        """Clean up resources."""
        del self.model
        clear_device_cache(self.device)


# =============================================================================
# 13. USAGE EXAMPLES
# =============================================================================

def example_basic_usage():
    """Example: Basic MPS setup and usage."""

    # Setup environment (do this FIRST, before any torch imports)
    setup_mps_environment()

    # Get device
    device = get_optimal_device()
    print(f"Using device: {device}")

    # Create tensor with proper dtype
    dtype = select_dtype_for_device(device)
    tensor = torch.randn(100, 100, dtype=dtype)

    # Move to device safely
    tensor = prepare_tensor_for_mps(tensor, device)

    # Perform operation
    result = tensor @ tensor.T

    # Convert to numpy safely
    result_np = safe_tensor_to_numpy(result)

    print(f"Result shape: {result_np.shape}")


def example_model_loading():
    """Example: Load model with device-appropriate dtype."""

    device = get_optimal_device()

    # This will automatically use:
    # - float16 on MPS
    # - bfloat16 on CUDA
    # - float32 on CPU
    dtype = select_dtype_for_device(device)

    print(f"Loading model with dtype={dtype} on device={device}")


def example_validation():
    """Example: Validate MPS output against CPU."""

    def simple_operation(x):
        return torch.nn.functional.relu(x + 1.0)

    # Create test data on MPS
    if torch.backends.mps.is_available():
        data = torch.randn(100, 100, device="mps")

        # Validate
        is_valid = validate_mps_vs_cpu(simple_operation, data, tolerance=1e-3)

        if is_valid:
            print("✓ Validation passed")
        else:
            print("✗ Validation failed - results differ")


if __name__ == "__main__":
    print("PyTorch MPS Optimization Examples")
    print("=" * 60)

    # Show device info
    device = get_optimal_device()
    info = get_device_info(device)
    print("\nDevice Information:")
    for key, value in info.items():
        print(f"  {key}: {value}")

    print("\nRecommended dtype:", select_dtype_for_device(device))
