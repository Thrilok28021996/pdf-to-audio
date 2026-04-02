# F5-TTS Quick Start Guide

## 🚀 Get Started in 3 Steps

### Step 1: Install F5-TTS-MLX

```bash
pip install git+https://github.com/lucasnewman/f5-tts-mlx.git
```

### Step 2: Test Installation

```bash
python f5_audio_wrapper.py
```

This generates 6 test audio files with different emotions.

### Step 3: Generate Audio

```bash
# Basic usage (same command as before!)
python generate_audio.py --voice-gender female --input-dir ./extracted_pdf

# With chunking for long texts
python generate_audio_chunked.py --voice-gender female --input-dir ./extracted_pdf
```

---

## ✨ New Feature: Emotion Tags

Add emotion tags to your text files for expressive audio:

```text
[happy] Welcome to the show!
[excited] This is going to be amazing!
[calm] Let me explain this carefully.
[sad] Unfortunately, things didn't work out.
```

**Supported Tags:**
- `[happy]` - Joyful, positive
- `[sad]` - Sorrowful, melancholic
- `[angry]` - Frustrated, upset
- `[excited]` - Enthusiastic, thrilled
- `[calm]` - Peaceful, soothing

---

## 📊 What Changed?

### Before (Higgs Audio V2)
```
RAM Usage:    16-24 GB (uses most of your RAM!)
Speed:        2-5 sec/chunk
Emotion:      9.5/10 (best)
Mac Optimized: ❌ CPU only
```

### After (F5-TTS-MLX)
```
RAM Usage:    4-6 GB (frees 10+ GB!)
Speed:        ~4 sec/chunk
Emotion:      8.5/10 (excellent)
Mac Optimized: ✅ Native MLX
```

**Result:** 75% less RAM, similar quality, Mac-optimized!

---

## 🎯 Common Commands

```bash
# Generate audio
python generate_audio.py --voice-gender female

# With chunking (for long texts)
python generate_audio_chunked.py --voice-gender female --max-words 300

# Custom output directory
python generate_audio.py --audio-dir my_audio --input-dir ./books

# Test the wrapper
python f5_audio_wrapper.py
```

---

## ⚙️ Configuration

### Quantization (RAM/Quality Trade-off)

```bash
# 4-bit (default) - 4-6 GB RAM ⭐ Recommended
export PDF2AUDIO_F5_QUANTIZATION=4

# 8-bit - 6-8 GB RAM (better quality)
export PDF2AUDIO_F5_QUANTIZATION=8

# Full precision - 8-10 GB RAM (best quality)
export PDF2AUDIO_F5_QUANTIZATION=None
```

### Voice Settings

```bash
# Female voice (default)
python generate_audio.py --voice-gender female

# Male voice
python generate_audio.py --voice-gender male
```

---

## 🐛 Troubleshooting

### "Module not found"
```bash
pip install git+https://github.com/lucasnewman/f5-tts-mlx.git
```

### "Slow generation"
First load takes 10-15 seconds (downloads model).
After that: 5-10 seconds load + 4 sec/chunk generation.

### "Out of memory"
Should NOT happen! F5-TTS only uses 4-6 GB.
Check other apps or try:
```bash
export PDF2AUDIO_F5_QUANTIZATION=4
```

---

## 📖 More Information

- **Full Migration Guide**: `MIGRATION_TO_F5TTS.md`
- **Detailed Comparison**: `COMPLETE_ANALYSIS_SUMMARY.md`
- **All TTS Options**: `EMOTIONAL_TTS_OPTIONS_MAC_16GB.md`

---

## ✅ Summary

**What you get:**
- ✅ 8.5/10 emotional quality (vs 9.5/10 Higgs)
- ✅ 4-6 GB RAM usage (vs 16-24 GB Higgs)
- ✅ Native Mac optimization (MLX)
- ✅ Emotion tagging support
- ✅ Same commands and workflow

**Installation:** One command: `pip install git+https://github.com/lucasnewman/f5-tts-mlx.git`

**Ready to go!** 🎉
