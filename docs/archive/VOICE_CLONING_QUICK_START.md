# Voice Cloning TTS for Apple Silicon - Quick Start Guide

**Last Updated:** October 2025
**For:** Apple Silicon (M1/M2/M3/M4) Macs

---

## TL;DR - Top 3 Picks

### 1. F5-TTS (Best All-Around) ⭐
- **Why:** Fast (RTF 0.15), zero-shot, 15-second samples
- **Setup Time:** 15 minutes
- **Complexity:** Medium
- **Quality:** Excellent
- **Command:** See installation below

### 2. Fish Speech V1.5 (Production Ready) ⭐
- **Why:** Native MPS support, top quality (ELO 1339)
- **Setup Time:** 10 minutes
- **Complexity:** Easy
- **Quality:** Industry-leading
- **Command:** See installation below

### 3. Kokoro-82M (Fastest) ⭐
- **Why:** 40% faster with MLX, real-time on M1
- **Setup Time:** 5 minutes
- **Complexity:** Easy
- **Quality:** High
- **Note:** Voice blending, not true cloning

---

## One-Command Installations

### F5-TTS Setup
```bash
# Full installation
export PYTORCH_ENABLE_MPS_FALLBACK=1 && \
pip3 install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cpu && \
git clone https://github.com/SWivid/F5-TTS.git && \
cd F5-TTS && pip install -r requirements.txt

# Test it
python inference.py --device mps --text "Hello from F5-TTS" --ref-audio your_sample.wav
```

### Fish Speech V1.5 Setup
```bash
# Full installation
pip3 install torch torchvision torchaudio && \
git clone https://github.com/fishaudio/fish-speech.git && \
cd fish-speech && pip install -r requirements.txt

# Test it
python inference.py --device mps --text "Hello from Fish Speech"
```

### Kokoro-82M (MLX) Setup
```bash
# Full installation
pip install mlx mlx-audio

# Test it
python3 << EOF
from mlx_audio import load_model, generate_audio
model = load_model('kokoro-82m')
audio = generate_audio(model, 'Hello from Kokoro with MLX!')
print("Success!")
EOF
```

---

## Quick Comparison Table

| Feature | F5-TTS | Fish Speech V1.5 | Kokoro-82M |
|---------|--------|------------------|------------|
| **Cloning Type** | Zero-shot | Zero-shot | Voice blending |
| **Sample Length** | 15 seconds | 10-15 seconds | N/A |
| **Speed** | RTF 0.15 | Fast | 0.7x RT (fastest) |
| **Quality** | Excellent | Excellent (ELO 1339) | High |
| **MPS Support** | ✅ (needs config) | ✅ (native) | ✅ (MLX optimized) |
| **Setup Difficulty** | Medium | Easy | Easy |
| **Best For** | Balanced | Production | Speed |
| **Model Size** | Medium | Medium | 82M (small) |
| **Memory Usage** | Moderate | Low | Very Low |
| **Real-Time** | Near | Yes | Yes |

---

## Decision Tree

```
Do you need FASTEST inference?
  ├─ YES → Kokoro-82M with MLX
  └─ NO → Continue

Do you need PRODUCTION-READY reliability?
  ├─ YES → Fish Speech V1.5
  └─ NO → Continue

Do you need latest features & active development?
  ├─ YES → F5-TTS
  └─ NO → Fish Speech V1.5 (safest bet)
```

---

## Installation Troubleshooting

### Problem: "BFloat16 is not supported on MPS"
**Solution:**
```python
# Change this:
model = model.to(device="mps", dtype=torch.bfloat16)  # ❌ WRONG

# To this:
model = model.to(device="mps", dtype=torch.float16)  # ✅ CORRECT
```

### Problem: "Operation not implemented for MPS"
**Solution:**
```bash
# Add BEFORE running Python:
export PYTORCH_ENABLE_MPS_FALLBACK=1

# Or in Python code:
import os
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'
import torch  # Must be AFTER setting env var
```

### Problem: Model hangs on MPS
**Check:**
1. Is it XTTS-v2 or YourTTS? → These are BROKEN on MPS, use different model
2. Did you set `PYTORCH_ENABLE_MPS_FALLBACK=1`?
3. Try CPU mode to verify model works: `--device cpu`

### Problem: Out of memory
**Solutions:**
```python
# Clear cache periodically
torch.mps.empty_cache()

# Or reduce batch size / chunk size
config.max_chunk_size = 100  # smaller chunks
```

---

## Verification Script

Copy and run this to test your setup:

```python
#!/usr/bin/env python3
"""
Voice Cloning TTS - Apple Silicon MPS Verification Script
"""
import os
import torch

# Enable MPS fallback
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'

def check_mps():
    """Check if MPS is available"""
    print("=" * 50)
    print("Apple Silicon MPS Check")
    print("=" * 50)

    # PyTorch version
    print(f"PyTorch version: {torch.__version__}")

    # MPS availability
    mps_available = torch.backends.mps.is_available()
    print(f"MPS available: {mps_available}")

    if mps_available:
        # Test MPS tensor
        try:
            x = torch.randn(100, 100, device="mps")
            y = torch.matmul(x, x)
            print(f"✅ MPS test successful!")
            print(f"   Tensor device: {x.device}")
            print(f"   Tensor shape: {x.shape}")
            print(f"   Tensor dtype: {x.dtype}")
        except Exception as e:
            print(f"❌ MPS test failed: {e}")
    else:
        print("❌ MPS not available on this system")

    # CUDA check
    print(f"CUDA available: {torch.cuda.is_available()}")

    # Recommended device
    if mps_available:
        device = "mps"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"

    print(f"\n🎯 Recommended device: {device}")
    print("=" * 50)

if __name__ == "__main__":
    check_mps()
```

**Save as `check_mps.py` and run:**
```bash
python3 check_mps.py
```

**Expected output:**
```
==================================================
Apple Silicon MPS Check
==================================================
PyTorch version: 2.x.x
MPS available: True
✅ MPS test successful!
   Tensor device: mps:0
   Tensor shape: torch.Size([100, 100])
   Tensor dtype: torch.float32

CUDA available: False

🎯 Recommended device: mps
==================================================
```

---

## Performance Expectations

### M1 Base / M2 Base (8GB)
- **F5-TTS:** 3-5 seconds for 10-second audio
- **Fish Speech:** 2-4 seconds for 10-second audio
- **Kokoro-82M:** 0.7x real-time (7 seconds for 10-second audio)

### M1 Pro/Max / M2 Pro/Max (16GB+)
- **F5-TTS:** 2-3 seconds for 10-second audio
- **Fish Speech:** 1-2 seconds for 10-second audio
- **Kokoro-82M:** 0.5-0.6x real-time

### M3 Pro/Max / M4 (18GB+)
- **F5-TTS:** 1-2 seconds for 10-second audio
- **Fish Speech:** <1 second for 10-second audio
- **Kokoro-82M:** 0.4-0.5x real-time

**Note:** RTF (Real-Time Factor) - 0.5x means 5 seconds to generate 10 seconds of audio

---

## Common Use Cases

### Use Case 1: Audiobook Narration
**Recommended:** Fish Speech V1.5
- High quality needed ✓
- Long-form generation ✓
- Consistent voice ✓
- Production reliability ✓

### Use Case 2: Quick Voice Prototyping
**Recommended:** F5-TTS
- Fast iteration ✓
- Zero-shot from samples ✓
- Good quality ✓
- Latest features ✓

### Use Case 3: Real-Time Voice Applications
**Recommended:** Kokoro-82M (MLX)
- Sub-second latency ✓
- Reliable on M1 base ✓
- Low memory ✓
- Smooth performance ✓

### Use Case 4: Voice Cloning with Minimal Audio
**Recommended:** Seed-VC
- 1-second minimum sample ✓
- Real-time conversion ✓
- Singing voice support ✓

### Use Case 5: Production Chatbot/Assistant
**Recommended:** CosyVoice2-0.5B
- Ultra-low latency (150ms) ✓
- Streaming mode ✓
- Emotional control ✓
- Top quality (MOS 5.53) ✓

---

## Models to AVOID on Apple Silicon

### ❌ XTTS-v2
- **Reason:** Hangs on MPS, marked "wontfix"
- **Alternative:** F5-TTS or Fish Speech V1.5

### ❌ YourTTS
- **Reason:** Same Coqui TTS issues as XTTS-v2
- **Alternative:** F5-TTS or Seed-VC

### ❌ Any Coqui TTS Models
- **Reason:** MPS compatibility broken, company defunct
- **Alternative:** Modern alternatives with active development

---

## Next Steps

1. **Choose your model** based on use case
2. **Run verification script** to check MPS
3. **Install chosen model** using one-command setup
4. **Test with sample audio**
5. **Validate quality** against CPU if critical
6. **Integrate into your application**

---

## Advanced Configuration

### Optimize for M1/M2 Base (8GB)
```python
# Use smaller chunks
config.max_chunk_size = 100

# Clear cache frequently
import torch
torch.mps.empty_cache()

# Use float16
model = model.to(dtype=torch.float16)
```

### Optimize for M1/M2/M3 Pro/Max (16GB+)
```python
# Larger chunks for better quality
config.max_chunk_size = 300

# Enable attention optimizations
model.enable_attention_slicing()

# Use float16 for speed
model = model.to(dtype=torch.float16)
```

### Batch Processing Script
```python
import os
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'

import torch
from pathlib import Path

device = "mps" if torch.backends.mps.is_available() else "cpu"

# Load model once
model = load_model(device=device, dtype=torch.float16)

# Process multiple files
text_files = Path("./texts").glob("*.txt")

for text_file in text_files:
    with open(text_file) as f:
        text = f.read()

    # Generate audio
    audio = model.generate(text)

    # Save
    output_path = f"./audio/{text_file.stem}.wav"
    save_audio(audio, output_path)

    # Clear cache periodically
    torch.mps.empty_cache()

print("Batch processing complete!")
```

---

## Support & Resources

### Official Documentation
- **F5-TTS:** https://github.com/SWivid/F5-TTS
- **Fish Audio:** https://docs.fish.audio/
- **MLX-Audio:** https://github.com/Blaizzy/mlx-audio
- **PyTorch MPS:** https://pytorch.org/docs/stable/notes/mps.html

### Community
- **PyTorch Forums (MPS):** https://discuss.pytorch.org/c/mps/14
- **GitHub Issues:** Check model repositories
- **Reddit:** r/MachineLearning, r/LocalLLaMA

### Getting Help
1. Check model's GitHub Issues
2. Search PyTorch MPS discussions
3. Verify PyTorch version is up to date
4. Test with CPU to isolate MPS issues
5. Share MPS verification script output when asking for help

---

## FAQ

**Q: Which is truly the best?**
A: For most users: Fish Speech V1.5 (production ready) or F5-TTS (latest features)

**Q: Can I use multiple models?**
A: Yes! Install all three and use each for different purposes

**Q: Do I need a Pro/Max Mac?**
A: No, base M1/M2 works fine. Pro/Max is faster but not required

**Q: Is CUDA required?**
A: No! These work on Apple Silicon MPS. CUDA is for NVIDIA GPUs

**Q: Can I train models on Apple Silicon?**
A: Some models yes (GPT-SoVITS), but inference is more common use case

**Q: How much RAM needed?**
A: 8GB minimum, 16GB+ recommended for best experience

**Q: Is it as fast as CUDA?**
A: No, CUDA is faster. But MPS is 3-5x faster than CPU

**Q: Can I use for commercial projects?**
A: Check each model's license (most are Apache 2.0 or MIT)

---

## Quick Reference Commands

```bash
# Check MPS availability
python3 -c "import torch; print(torch.backends.mps.is_available())"

# Install PyTorch (stable)
pip3 install torch torchvision torchaudio

# Install PyTorch (nightly - for latest MPS fixes)
pip3 install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cpu

# Set MPS fallback (temporary)
export PYTORCH_ENABLE_MPS_FALLBACK=1

# Set MPS fallback (permanent)
echo 'export PYTORCH_ENABLE_MPS_FALLBACK=1' >> ~/.zshrc

# Clear MPS cache (in Python)
torch.mps.empty_cache()

# Check system info
system_profiler SPHardwareDataType | grep "Chip"
```

---

**Ready to start?** Pick a model, run the installation, and start generating!

For detailed analysis of all 16+ models, see: `VOICE_CLONING_TTS_APPLE_SILICON_RESEARCH.md`
