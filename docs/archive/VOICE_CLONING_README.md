# Voice Cloning TTS Research for Apple Silicon
## Complete Research Package

**Research Date:** October 31, 2025
**Target Platform:** Apple Silicon (M1/M2/M3/M4) with MPS
**Total Analysis:** 16+ TTS models with voice cloning capabilities

---

## 📚 Documentation Overview

This research package contains **comprehensive analysis of voice cloning TTS models** optimized for Apple Silicon, specifically for your PDF-to-audio project.

### Total Content: ~84KB across 3 documents

---

## 📖 Document Guide

### 1. Quick Start Guide (START HERE!)
**File:** `VOICE_CLONING_QUICK_START.md`
**Size:** 11 KB
**Read Time:** 10 minutes

**What's Inside:**
- Top 3 model recommendations
- One-command installations
- Quick comparison table
- Common troubleshooting
- MPS verification script
- Performance expectations

**Start here if you:** Want to get up and running quickly

---

### 2. Comprehensive Research Report
**File:** `VOICE_CLONING_TTS_APPLE_SILICON_RESEARCH.md`
**Size:** 50 KB
**Read Time:** 30-45 minutes

**What's Inside:**
- Executive summary with rankings
- Detailed analysis of 16+ models:
  - F5-TTS
  - Fish Speech V1.5
  - Kokoro-82M
  - GPT-SoVITS
  - Seed-VC
  - CosyVoice2
  - OpenVoice v2
  - VALL-E X
  - RVC
  - XTTS-v2 (broken on MPS)
  - YourTTS (broken on MPS)
  - Tortoise-TTS
  - Bark
  - StyleTTS2
  - MetaVoice-1B
  - Pheme
- Apple Silicon compatibility status
- MPS best practices
- Performance benchmarks
- Installation guides
- Troubleshooting guide
- Decision matrix

**Read this if you:** Need detailed analysis and comparison

---

### 3. Implementation Plan for Your Project
**File:** `VOICE_CLONING_IMPLEMENTATION_PLAN.md`
**Size:** 23 KB
**Read Time:** 20-30 minutes

**What's Inside:**
- Current system analysis
- Integration architecture options
- Complete Fish Speech V1.5 integration code
- Alternative implementations (F5-TTS, Kokoro-MLX)
- Migration strategy (4-phase plan)
- Reference audio guidelines
- Validation scripts
- Benchmark scripts
- Production deployment checklist
- Next steps roadmap

**Read this if you:** Ready to implement voice cloning in your PDF-to-audio project

---

## 🎯 Quick Navigation

### If you want to...

**Just get started quickly**
→ Read: `VOICE_CLONING_QUICK_START.md`
→ Run: One-command installation
→ Time: 15 minutes

**Understand all options in depth**
→ Read: `VOICE_CLONING_TTS_APPLE_SILICON_RESEARCH.md`
→ Study: Model comparison table
→ Time: 45 minutes

**Integrate into your PDF-to-audio project**
→ Read: `VOICE_CLONING_IMPLEMENTATION_PLAN.md`
→ Follow: Phase 1-4 implementation plan
→ Time: 1-4 weeks (depending on scope)

**Compare models side-by-side**
→ See: Model comparison table in research report
→ Check: Quick comparison in quick start guide

**Troubleshoot MPS issues**
→ Run: MPS verification script (quick start guide)
→ Read: Troubleshooting section (research report)
→ Check: MPS best practices (research report)

---

## 🏆 Top Recommendations Summary

Based on comprehensive research of 16+ models:

### #1. F5-TTS ⭐⭐⭐⭐⭐
**Best for:** Balanced speed, quality, and features
- ✅ Zero-shot cloning (15-second samples)
- ✅ Fast inference (RTF 0.15)
- ✅ MPS compatible (with configuration)
- ✅ Active development (v1 released 2025)
- ⚠️ Requires MPS fallback setup

### #2. Fish Speech V1.5 ⭐⭐⭐⭐⭐
**Best for:** Production-ready applications
- ✅ Native MPS support
- ✅ Top quality (ELO 1339)
- ✅ Zero-shot cloning (10-15-second samples)
- ✅ Proven reliability
- ✅ Multilingual support

### #3. Kokoro-82M (MLX) ⭐⭐⭐⭐⭐
**Best for:** Maximum speed on Apple Silicon
- ✅ Fastest (0.7x RT on M1 Air)
- ✅ MLX-optimized (40% faster than PyTorch)
- ✅ Lightweight (82M parameters)
- ✅ Real-time capable
- ⚠️ Voice blending, not true cloning

### ❌ Avoid on Apple Silicon
- **XTTS-v2** - MPS support broken, marked "wontfix"
- **YourTTS** - Same Coqui TTS issues as XTTS-v2
- **All Coqui TTS family** - MPS compatibility broken

---

## 📊 Quick Comparison Table

| Feature | F5-TTS | Fish Speech V1.5 | Kokoro-82M |
|---------|--------|------------------|------------|
| **Cloning** | Zero-shot | Zero-shot | Voice blending |
| **Sample** | 15s | 10-15s | N/A |
| **Speed** | RTF 0.15 | Fast | 0.7x RT ⚡ |
| **Quality** | Excellent | Excellent | High |
| **MPS** | ✅ (setup) | ✅ (native) | ✅ (MLX) |
| **Setup** | Medium | Easy | Easy |
| **Best For** | Balanced | Production | Speed |

---

## 🚀 One-Command Quick Start

### Option 1: Fish Speech V1.5 (Recommended for Production)
```bash
pip3 install torch torchvision torchaudio && \
git clone https://github.com/fishaudio/fish-speech.git && \
cd fish-speech && pip install -r requirements.txt
```

### Option 2: F5-TTS (Recommended for Latest Features)
```bash
export PYTORCH_ENABLE_MPS_FALLBACK=1 && \
pip3 install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cpu && \
git clone https://github.com/SWivid/F5-TTS.git && \
cd F5-TTS && pip install -r requirements.txt
```

### Option 3: Kokoro-82M (Recommended for Speed)
```bash
pip install mlx mlx-audio
```

---

## ✅ MPS Verification

Run this to verify your Apple Silicon setup:

```python
import os
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'
import torch

print(f"MPS available: {torch.backends.mps.is_available()}")
print(f"PyTorch version: {torch.__version__}")

if torch.backends.mps.is_available():
    x = torch.randn(100, 100, device="mps")
    print("✅ MPS working!")
else:
    print("❌ MPS not available")
```

**Expected output:**
```
MPS available: True
PyTorch version: 2.x.x
✅ MPS working!
```

---

## 🔧 Common Issues & Quick Fixes

### Issue: "BFloat16 is not supported on MPS"
```python
# Change from:
dtype = torch.bfloat16  # ❌

# To:
dtype = torch.float16 if device == "mps" else torch.bfloat16  # ✅
```

### Issue: "Operation not implemented for MPS"
```bash
export PYTORCH_ENABLE_MPS_FALLBACK=1  # Run before Python
```

### Issue: Model hangs on MPS
**Check:**
1. Are you using XTTS-v2 or YourTTS? → Use different model
2. Did you set MPS fallback? → See above
3. Try CPU first: `--device cpu`

---

## 📈 Performance Expectations

### Apple Silicon Performance (Typical)

**M1/M2 Base (8GB):**
- F5-TTS: 3-5s for 10s audio
- Fish Speech: 2-4s for 10s audio
- Kokoro-82M: 7s for 10s audio (0.7x RT)

**M1/M2/M3 Pro/Max (16GB+):**
- F5-TTS: 2-3s for 10s audio
- Fish Speech: 1-2s for 10s audio
- Kokoro-82M: 5-6s for 10s audio

**M4 (18GB+):**
- F5-TTS: 1-2s for 10s audio
- Fish Speech: <1s for 10s audio
- Kokoro-82M: 4-5s for 10s audio

---

## 📝 Research Methodology

### Sources Analyzed
- 8 targeted web searches
- 50+ sources reviewed:
  - Official documentation (PyTorch, Apple, HuggingFace)
  - GitHub repositories and issues
  - Community forums and discussions
  - Academic papers and benchmarks
  - Independent evaluations (TTS Arena)

### Models Evaluated
- **16 primary models** with detailed analysis
- **4 additional models** with overview
- **Focus:** Voice cloning capability + Apple Silicon MPS compatibility

### Testing Criteria
1. Voice cloning capability (zero-shot, few-shot, many-shot)
2. Audio sample length requirements
3. MPS/Apple Silicon compatibility
4. Inference speed benchmarks
5. Quality assessment
6. Installation complexity
7. Specific MPS issues and workarounds
8. Suitability for Apple Silicon

---

## 🎓 Key Findings

### Apple Silicon TTS Landscape (2024-2025)

**Good News:**
- ✅ Multiple excellent voice cloning options available
- ✅ MPS support improving in PyTorch 2.x
- ✅ MLX framework offers native Apple Silicon optimization
- ✅ 3-5x speedup over CPU typical for MPS
- ✅ Real-time inference possible on base M1

**Challenges:**
- ⚠️ MPS compatibility varies widely by model
- ⚠️ Some popular models (XTTS-v2) have broken MPS support
- ⚠️ bfloat16 not supported on MPS (must use float16)
- ⚠️ Some operations require CPU fallback
- ⚠️ Documentation often lacks Apple Silicon specifics

**Best Practices:**
1. Always set `PYTORCH_ENABLE_MPS_FALLBACK=1`
2. Use float16 for MPS (not bfloat16)
3. Keep audio operations on CPU when possible
4. Clear MPS cache periodically
5. Validate output against CPU for critical applications
6. Consider MLX framework for maximum Apple Silicon optimization

---

## 🔮 Future Outlook

### 2025 Trends
- **MLX Adoption:** More models optimizing for Apple's native MLX
- **Streaming TTS:** Ultra-low latency models gaining popularity
- **Smaller Models:** Efficient models (82M-500M params) trending
- **Better MPS Support:** PyTorch improving with each release
- **On-Device Focus:** Privacy-preserving local inference

### Upcoming Developments
- PyTorch 2.8+: Better torch.compile() for MPS
- Kokoro: 4-bit quantization (Q4 2025)
- MLX-Audio: Expanding model support
- Fish Speech: Continued improvements

---

## 🛠️ Implementation Roadmap

### For Your PDF-to-Audio Project

**Phase 1: Testing (Week 1)**
1. Install Fish Speech V1.5
2. Test with sample PDFs
3. Compare quality with current Higgs Audio
4. Validate MPS performance
5. Test with reference audio samples

**Phase 2: Integration (Week 2)**
1. Create wrapper class (fish_speech_wrapper.py)
2. Add CLI arguments
3. Implement engine selection logic
4. Add fallback mechanism
5. Update configuration

**Phase 3: Testing (Week 3)**
1. Test default mode
2. Test voice cloning mode
3. Test edge cases
4. Benchmark performance
5. Quality validation

**Phase 4: Documentation (Week 4)**
1. Update README
2. Add usage examples
3. Document CLI usage
4. Troubleshooting guide
5. User guide for reference audio

---

## 📚 Additional Resources

### Your Existing MPS Research
- `MPS_README.md` - MPS overview and quick reference
- `MPS_OPTIMIZATION_GUIDE.md` - Comprehensive MPS optimization
- `MPS_CODE_EXAMPLES.py` - Ready-to-use code snippets
- `MPS_QUICK_START.md` - 15-minute MPS fix guide
- `RESEARCH_SUMMARY.md` - MPS research findings

### Official Documentation
- **PyTorch MPS:** https://pytorch.org/docs/stable/notes/mps.html
- **Apple Metal:** https://developer.apple.com/metal/pytorch/
- **F5-TTS:** https://github.com/SWivid/F5-TTS
- **Fish Audio:** https://docs.fish.audio/
- **MLX-Audio:** https://github.com/Blaizzy/mlx-audio

### Community
- **PyTorch Forums (MPS):** https://discuss.pytorch.org/c/mps/14
- **HuggingFace Models:** https://huggingface.co/models?pipeline_tag=text-to-speech
- **TTS Arena:** Independent model evaluations

---

## 📞 Support

### If You Need Help

1. **Quick issues:** Check troubleshooting section in quick start guide
2. **MPS problems:** Run verification script, check MPS best practices
3. **Model selection:** See decision matrix in research report
4. **Integration:** Follow implementation plan step-by-step
5. **Performance:** Check benchmark expectations, optimize configuration

### Common Questions

**Q: Which model should I choose?**
A: Fish Speech V1.5 for production, F5-TTS for latest features, Kokoro-82M for speed

**Q: Do I need a Pro/Max Mac?**
A: No, base M1/M2 works. Pro/Max is faster but not required.

**Q: Will this work with my Higgs Audio setup?**
A: Yes! Keep Higgs as default, add voice cloning as optional feature.

**Q: How long to implement?**
A: 1-4 weeks depending on scope (see implementation plan)

---

## 📦 File Structure

```
pdf-to-audio/
├── VOICE_CLONING_README.md                          # This file
├── VOICE_CLONING_QUICK_START.md                     # Quick start guide
├── VOICE_CLONING_TTS_APPLE_SILICON_RESEARCH.md     # Full research
├── VOICE_CLONING_IMPLEMENTATION_PLAN.md             # Integration guide
│
├── MPS_README.md                                     # Your MPS research
├── MPS_OPTIMIZATION_GUIDE.md                        # MPS optimization
├── MPS_CODE_EXAMPLES.py                             # MPS code examples
├── MPS_QUICK_START.md                               # MPS quick fixes
├── RESEARCH_SUMMARY.md                              # MPS research summary
│
├── higgs_audio_wrapper.py                           # Current TTS (working)
├── generate_audio.py                                # Current audio gen
├── generate_audio_chunked.py                        # Chunked generation
├── ...
```

---

## ✨ Summary

### What You Have

**3 comprehensive documents totaling 84KB:**

1. **Quick Start** (11KB) - Get running in 15 minutes
2. **Full Research** (50KB) - Deep analysis of 16+ models
3. **Implementation Plan** (23KB) - Step-by-step integration guide

**Plus your existing MPS research** for optimization.

### Next Steps

1. **Read:** Quick Start Guide (10 minutes)
2. **Choose:** Fish Speech V1.5 (recommended for your use case)
3. **Install:** Run one-command installation
4. **Test:** With sample PDF + reference audio
5. **Integrate:** Follow implementation plan
6. **Deploy:** Phase 1-4 over 4 weeks

### Expected Outcome

**Before:** PDF → Higgs Audio → Standard voices
**After:** PDF → Higgs Audio (default) OR Voice Cloning (optional) → Personalized voices

**Benefits:**
- ✅ Keep current working system
- ✅ Add voice cloning as opt-in feature
- ✅ MPS acceleration for both engines
- ✅ Production-ready quality
- ✅ User provides reference audio (10-15 seconds)

---

## 🎉 Conclusion

You now have **comprehensive research and implementation guides** for adding voice cloning to your PDF-to-audio project on Apple Silicon.

**Top recommendation:** Start with **Fish Speech V1.5** for production-ready voice cloning with native MPS support.

**Ready to start?** Open `VOICE_CLONING_QUICK_START.md` and run the one-command installation!

---

**Research Completed:** October 31, 2025
**Total Models Analyzed:** 16+ with voice cloning capability
**Documents Created:** 3 (84KB total)
**Estimated Implementation Time:** 1-4 weeks
**Recommended Model:** Fish Speech V1.5

**Questions?** Check the quick start guide or implementation plan for detailed answers!
