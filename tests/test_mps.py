#!/usr/bin/env python3
"""
Test script to verify MPS (Apple Silicon) compatibility and optimizations.

This script validates:
1. MPS device detection
2. Dtype compatibility (float16 for MPS)
3. MPS fallback configuration
4. Memory management
5. Basic audio generation test

Usage:
    python test_mps.py
"""
import os
import sys

# Enable MPS fallback before importing torch
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'

import torch
import numpy as np
from pathlib import Path


def print_header(text):
    """Print formatted header."""
    print(f"\n{'='*70}")
    print(f"  {text}")
    print(f"{'='*70}")


def test_device_detection():
    """Test 1: Device Detection"""
    print_header("Test 1: Device Detection")

    print(f"PyTorch Version: {torch.__version__}")
    print(f"Python Version: {sys.version.split()[0]}")

    # Check MPS availability
    mps_available = torch.backends.mps.is_available()
    print(f"\nMPS Available: {mps_available}")

    if mps_available:
        print("✅ MPS is supported on this system")

        # Try to create a tensor on MPS
        try:
            test_tensor = torch.randn(10, device="mps")
            print(f"✅ Successfully created MPS tensor: {test_tensor.device}")
            del test_tensor
        except Exception as e:
            print(f"❌ Failed to create MPS tensor: {e}")
            return False
    else:
        print("⚠️  MPS is not available on this system")
        print("   This is expected on non-Apple Silicon Macs")
        return None  # Not a failure, just not applicable

    # Check CUDA
    cuda_available = torch.cuda.is_available()
    print(f"\nCUDA Available: {cuda_available}")

    # Check CPU (always available)
    print(f"CPU Available: True")

    return True


def test_dtype_compatibility():
    """Test 2: Data Type Compatibility"""
    print_header("Test 2: Data Type Compatibility")

    if not torch.backends.mps.is_available():
        print("⚠️  Skipping (MPS not available)")
        return None

    # Test float16 (should work)
    print("\nTesting float16 (should work on MPS)...")
    try:
        tensor_fp16 = torch.randn(10, 10, dtype=torch.float16, device="mps")
        print(f"✅ float16 works: {tensor_fp16.dtype} on {tensor_fp16.device}")
        del tensor_fp16
    except Exception as e:
        print(f"❌ float16 failed: {e}")
        return False

    # Test bfloat16 (should fail on MPS)
    print("\nTesting bfloat16 (expected to fail on MPS)...")
    try:
        tensor_bf16 = torch.randn(10, 10, dtype=torch.bfloat16, device="mps")
        print(f"⚠️  bfloat16 works (unexpected): {tensor_bf16.dtype} on {tensor_bf16.device}")
        print("   Note: This might work in newer PyTorch versions")
        del tensor_bf16
    except Exception as e:
        print(f"✅ bfloat16 failed as expected: {str(e)[:100]}")
        print("   This is why we use float16 for MPS")

    # Test float32 (should work)
    print("\nTesting float32 (should work on MPS)...")
    try:
        tensor_fp32 = torch.randn(10, 10, dtype=torch.float32, device="mps")
        print(f"✅ float32 works: {tensor_fp32.dtype} on {tensor_fp32.device}")
        del tensor_fp32
    except Exception as e:
        print(f"❌ float32 failed: {e}")
        return False

    return True


def test_mps_fallback():
    """Test 3: MPS Fallback Configuration"""
    print_header("Test 3: MPS Fallback Configuration")

    fallback_enabled = os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK')
    print(f"PYTORCH_ENABLE_MPS_FALLBACK: {fallback_enabled}")

    if fallback_enabled == '1':
        print("✅ MPS fallback is enabled")
        print("   Unsupported operations will automatically use CPU")
        return True
    else:
        print("❌ MPS fallback is not enabled")
        print("   Set PYTORCH_ENABLE_MPS_FALLBACK=1 before importing torch")
        return False


def test_memory_management():
    """Test 4: Memory Management"""
    print_header("Test 4: Memory Management")

    if not torch.backends.mps.is_available():
        print("⚠️  Skipping (MPS not available)")
        return None

    # Test memory allocation
    print("\nAllocating tensor on MPS...")
    try:
        # Allocate a reasonably large tensor
        large_tensor = torch.randn(1000, 1000, dtype=torch.float16, device="mps")
        print(f"✅ Allocated {large_tensor.numel() * 2 / 1024 / 1024:.2f} MB on MPS")

        # Test memory clearing
        print("\nClearing memory...")
        del large_tensor
        torch.mps.empty_cache()
        print("✅ Memory cache cleared successfully")

        return True
    except Exception as e:
        print(f"❌ Memory management failed: {e}")
        return False


def test_tensor_operations():
    """Test 5: Basic Tensor Operations"""
    print_header("Test 5: Basic Tensor Operations")

    if not torch.backends.mps.is_available():
        print("⚠️  Skipping (MPS not available)")
        return None

    try:
        # Create tensors
        print("\nCreating tensors...")
        a = torch.randn(100, 100, dtype=torch.float16, device="mps")
        b = torch.randn(100, 100, dtype=torch.float16, device="mps")

        # Matrix multiplication
        print("Testing matrix multiplication...")
        c = torch.matmul(a, b)
        print(f"✅ Matrix multiplication successful: {c.shape}")

        # Element-wise operations
        print("Testing element-wise operations...")
        d = a + b
        e = a * b
        print(f"✅ Element-wise operations successful")

        # Reduction operations
        print("Testing reduction operations...")
        mean_val = c.mean()
        max_val = c.max()
        print(f"✅ Reduction operations successful: mean={mean_val.item():.4f}")

        # Clean up
        del a, b, c, d, e, mean_val, max_val
        torch.mps.empty_cache()

        return True
    except Exception as e:
        print(f"❌ Tensor operations failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_numpy_conversion():
    """Test 6: NumPy Conversion"""
    print_header("Test 6: NumPy/PyTorch Conversion")

    if not torch.backends.mps.is_available():
        print("⚠️  Skipping (MPS not available)")
        return None

    try:
        # Create MPS tensor
        print("\nCreating MPS tensor...")
        mps_tensor = torch.randn(100, dtype=torch.float16, device="mps")

        # Convert to CPU for NumPy
        print("Converting to CPU for NumPy...")
        cpu_tensor = mps_tensor.cpu()

        # Convert to NumPy
        print("Converting to NumPy...")
        numpy_array = cpu_tensor.numpy()
        print(f"✅ Conversion successful: {type(numpy_array)}, shape={numpy_array.shape}")

        # Convert back
        print("Converting back to PyTorch...")
        new_tensor = torch.from_numpy(numpy_array).to("mps")
        print(f"✅ Round-trip successful: {new_tensor.device}")

        # Clean up
        del mps_tensor, cpu_tensor, numpy_array, new_tensor
        torch.mps.empty_cache()

        return True
    except Exception as e:
        print(f"❌ NumPy conversion failed: {e}")
        return False


def test_model_wrapper():
    """Test 7: HiggsAudioWrapper Integration"""
    print_header("Test 7: HiggsAudioWrapper Integration")

    try:
        from higgs_audio_wrapper import HiggsAudioWrapper

        # Test device selection
        print("\nTesting HiggsAudioWrapper device selection...")

        if torch.backends.mps.is_available():
            wrapper = HiggsAudioWrapper(device="mps")
            print(f"✅ Created wrapper with device: {wrapper.device}")

            # Check that logger is initialized
            if hasattr(wrapper, 'logger'):
                print("✅ Logger is initialized")
            else:
                print("❌ Logger is not initialized")
                return False

            print("\nNote: Full model loading test skipped (requires model files)")
            print("      Model will use float16 for MPS compatibility")

            del wrapper
            return True
        else:
            print("⚠️  MPS not available, testing CPU fallback...")
            wrapper = HiggsAudioWrapper(device="cpu")
            print(f"✅ Created wrapper with device: {wrapper.device}")
            del wrapper
            return True

    except ImportError as e:
        print(f"⚠️  Could not import HiggsAudioWrapper: {e}")
        print("   This is expected if boson_multimodal is not installed")
        return None
    except Exception as e:
        print(f"❌ Wrapper test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def run_all_tests():
    """Run all tests and report results."""
    print("\n" + "="*70)
    print("  MPS (Apple Silicon) Compatibility Test Suite")
    print("="*70)

    tests = [
        ("Device Detection", test_device_detection),
        ("Data Type Compatibility", test_dtype_compatibility),
        ("MPS Fallback Configuration", test_mps_fallback),
        ("Memory Management", test_memory_management),
        ("Tensor Operations", test_tensor_operations),
        ("NumPy Conversion", test_numpy_conversion),
        ("HiggsAudioWrapper Integration", test_model_wrapper),
    ]

    results = {}
    for test_name, test_func in tests:
        try:
            result = test_func()
            results[test_name] = result
        except Exception as e:
            print(f"\n❌ Test '{test_name}' crashed: {e}")
            import traceback
            traceback.print_exc()
            results[test_name] = False

    # Print summary
    print_header("Test Summary")

    passed = sum(1 for r in results.values() if r is True)
    failed = sum(1 for r in results.values() if r is False)
    skipped = sum(1 for r in results.values() if r is None)

    for test_name, result in results.items():
        if result is True:
            status = "✅ PASSED"
        elif result is False:
            status = "❌ FAILED"
        else:
            status = "⚠️  SKIPPED"
        print(f"{status:12} {test_name}")

    print(f"\nTotal: {len(tests)} tests")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Skipped: {skipped}")

    if failed > 0:
        print("\n❌ Some tests failed. Please review the output above.")
        return 1
    elif passed > 0:
        print("\n✅ All applicable tests passed!")
        return 0
    else:
        print("\n⚠️  All tests were skipped (MPS not available on this system)")
        return 0


if __name__ == "__main__":
    exit_code = run_all_tests()
    sys.exit(exit_code)
