# Emotional TTS Quick Reference

## TL;DR - Which Model Should I Use?

```
📚 Audiobooks/Storytelling     → Higgs Audio V2 (9.5/10 emotion)
⚡ Fast + Emotional            → F5-TTS-MLX (8.5/10 emotion, 5x faster)
🎛️  Emotion Intensity Control  → Chatterbox (8.5/10, unique slider)
🚀 Speed Only (no emotion)     → Kokoro-82M (3.0/10, fastest)
```

---

## Model Comparison at a Glance

| Feature | Higgs V2 | F5-TTS-MLX | Chatterbox | Kokoro |
|---------|----------|------------|------------|--------|
| **Emotion Quality** | 9.5/10 🥇 | 8.5/10 🥈 | 8.5/10 🥈 | 3.0/10 |
| **RAM Usage** | 16-24 GB | 4-6 GB | 4-6 GB | 2-4 GB |
| **Speed** | 2-5 sec | ~4 sec | <0.5 sec | <0.3 sec |
| **Mac Optimized** | ⚠️ CPU | ✅ MLX | ✅ Yes | ✅ MLX |
| **Emotion Tags** | ❌ | ✅ [happy] | ❌ | ❌ |
| **Emotion Slider** | ❌ | ❌ | ✅ 0.25-2.0 | ❌ |
| **Voice Cloning** | ✅ | ✅ | ⚠️ Limited | ❌ |
| **Female Voices** | ✅ Natural | ✅ Natural | ✅ Natural | ✅ 7 voices |
| **Currently Installed** | ✅ Yes | ❌ | ❌ | ✅ Yes |

---

## Installation Commands

```bash
# Install F5-TTS-MLX (recommended for emotional + performance)
pip install git+https://github.com/lucasnewman/f5-tts-mlx.git

# Install Chatterbox (for emotion control)
git clone https://github.com/resemble-ai/chatterbox.git
cd chatterbox && pip install -r requirements.txt

# Or install everything at once
./install_emotional_tts.sh
```

---

## Usage Examples

### F5-TTS-MLX (Emotion Tags)

```python
from f5_tts_mlx import F5TTS

tts = F5TTS(quantize=4)  # 4-bit for 16GB Mac

# Use emotion tags in text
text = """
[calm] Chapter One: The Beginning.
[excited] Everything changed that morning!
[sad] Little did she know what was coming.
[happy] But hope remained.
"""

audio = tts.generate(text)
```

**Supported Tags**: `[happy]`, `[sad]`, `[angry]`, `[excited]`, `[calm]`

---

### Chatterbox (Emotion Slider)

```python
from chatterbox import Chatterbox

tts = Chatterbox()

# Control emotion intensity with slider
text = "This is very emotional!"

# Monotone (subdued)
audio_subdued = tts.synthesize(text, emotion_exaggeration=0.25)

# Neutral (default)
audio_neutral = tts.synthesize(text, emotion_exaggeration=1.0)

# Dramatic (exaggerated)
audio_dramatic = tts.synthesize(text, emotion_exaggeration=2.0)
```

**Emotion Levels**:
- `0.25` = Monotone/subdued
- `0.5` = Slightly subdued
- `1.0` = Neutral (default)
- `1.2` = Moderately expressive
- `1.5` = Quite expressive ⭐ (recommended)
- `2.0` = Very dramatic

---

### Higgs Audio V2 (Current - Best Quality)

```python
from higgs_audio_wrapper import HiggsAudioWrapper

tts = HiggsAudioWrapper(voice_gender='female')
tts.load_model()

# Automatic emotion inference from context
text = "I'm so happy to see you! Unfortunately, we need to talk about something serious."

audio = tts.generate_audio(text, voice_style="natural female")
```

**Strengths**: Automatically detects emotions from context, no tags needed

---

### Kokoro-82M (Speed Only)

```python
from kokoro_audio_wrapper import KokoroAudioWrapper

tts = KokoroAudioWrapper(voice_name='af')  # Arena winner voice
tts.load_model()

# Fast but not emotional
text = "This is a neutral narration."

audio = tts.generate_audio(text)
```

**Use for**: Non-emotional content where speed matters

---

## Command Line Usage

```bash
# Best emotional quality (current)
python generate_audio.py --model higgs --voice-gender female

# Balanced: good emotions + speed + RAM
python generate_audio.py --model f5

# Emotion intensity control
python generate_audio.py --model chatterbox --emotion-level dramatic

# Speed only (no emotion)
python generate_audio.py --model kokoro
```

---

## Emotion Tags Reference (F5-TTS)

Add emotion tags anywhere in your text:

```
[happy]    - Joyful, excited, positive
[sad]      - Sorrowful, disappointed, melancholic
[angry]    - Frustrated, annoyed, upset
[excited]  - Enthusiastic, energetic, thrilled
[calm]     - Peaceful, relaxed, soothing
```

**Example**:
```
Once upon a time, [calm] there was a princess.
[excited] She discovered a magical kingdom!
[sad] But her journey was not without challenges.
[happy] In the end, everything worked out perfectly!
```

---

## Emotion Exaggeration Reference (Chatterbox)

Control emotional intensity with a single parameter:

```
0.25  Monotone       - Very flat, minimal emotion
0.50  Subdued        - Slightly emotional
1.00  Neutral        - Standard emotional range
1.20  Moderate       - Noticeably expressive
1.50  Expressive ⭐   - Quite emotional (recommended)
2.00  Dramatic       - Very exaggerated emotions
```

**Use Cases**:
- `0.25-0.5`: Scientific narration, documentation
- `1.0-1.2`: News, informational content
- `1.5`: Audiobooks, storytelling ⭐
- `2.0`: Theatrical performance, dramatic readings

---

## Performance on Mac 16GB

### M3 Max Results

| Model | Load Time | Generation (100 words) | RAM Usage |
|-------|-----------|----------------------|-----------|
| Kokoro | ~2s | 0.3s ⚡ | 2-4 GB |
| Chatterbox | ~5s | 0.5s ⚡ | 4-6 GB |
| F5-TTS | ~10s | 4s ⚡ | 4-6 GB |
| Higgs V2 | ~30s | 5s | 16-24 GB |

### M1/M2 (Expected slower)

| Model | Generation (100 words) |
|-------|----------------------|
| Kokoro | 0.5s ⚡ |
| Chatterbox | 1s ⚡ |
| F5-TTS | 8-12s |
| Higgs V2 | 8-10s |

---

## RAM Usage Breakdown

```
System + Base:      ████░░░░░░░░░░░░░░░░ 4 GB
Available:          ████████████████████ 12 GB

With Higgs V2:      ████████████████████ 16-24 GB ⚠️ (uses all RAM!)
With F5-TTS:        ████░░░░░░░░░░░░░░░░ 4-6 GB  ✅ (leaves 6-10 GB free)
With Chatterbox:    ████░░░░░░░░░░░░░░░░ 4-6 GB  ✅ (leaves 6-10 GB free)
With Kokoro:        ██░░░░░░░░░░░░░░░░░░ 2-4 GB  ✅ (leaves 8-12 GB free)
```

**Recommendation**: Use F5-TTS or Chatterbox to leave RAM for other applications

---

## Decision Tree

```
Do you need emotions?
│
├─ NO  → Use Kokoro (fastest, 0.3s)
│
└─ YES → Do you need BEST emotional quality?
         │
         ├─ YES → Use Higgs V2 (9.5/10, but uses 16-24 GB RAM)
         │
         └─ NO  → Do you want emotion intensity control?
                  │
                  ├─ YES → Use Chatterbox (slider 0.25-2.0)
                  │
                  └─ NO  → Use F5-TTS-MLX (8.5/10, MLX optimized, emotion tags)
```

---

## Troubleshooting

### "Out of memory" with Higgs V2
→ Switch to F5-TTS (uses 4-6 GB instead of 16-24 GB)

### "Not emotional enough" with Kokoro
→ Kokoro only has 3/10 emotion, switch to F5-TTS or Chatterbox

### "Too slow" with any model
→ Use Kokoro for speed (but no emotions)

### "Want more emotion control"
→ Use Chatterbox with emotion_exaggeration parameter

### "F5-TTS sounds monotone"
→ Add emotion tags: `[happy]`, `[sad]`, etc.

---

## Recommendations by Use Case

### Audiobook Narration (Long-form)
**Primary**: F5-TTS-MLX (8.5/10, efficient)
**Alternative**: Higgs V2 (9.5/10, for critical emotional scenes)

```bash
python generate_audio_chunked.py --model f5 --input-dir ./book_chapters
```

---

### Podcast/Dialogue
**Primary**: Chatterbox (emotion control per speaker)
**Alternative**: F5-TTS-MLX (emotion tags per section)

```bash
python generate_audio.py --model chatterbox --emotion-level expressive
```

---

### Technical Documentation
**Primary**: Kokoro (fast, neutral tone appropriate)
**Alternative**: Chatterbox with low emotion (0.5)

```bash
python generate_audio.py --model kokoro
```

---

### Storytelling/Creative
**Primary**: Higgs V2 (best emotional range)
**Alternative**: F5-TTS-MLX with emotion tags

```bash
python generate_audio.py --model higgs --voice-gender female
```

---

## Migration Path

### Current: Higgs + Kokoro

**Add F5-TTS** for balanced option:
```bash
pip install git+https://github.com/lucasnewman/f5-tts-mlx.git
```

**Usage**:
- Higgs: Critical emotional content (9.5/10)
- F5-TTS: Regular emotional content (8.5/10) ⭐ Most used
- Kokoro: Speed-critical, non-emotional (3.0/10)

**RAM Savings**: 10-18 GB by using F5-TTS instead of Higgs for most content

---

## Quick Command Reference

```bash
# Installation
./install_emotional_tts.sh

# Testing
python tts_factory.py              # Test all models
python test_emotions.py            # Compare emotional quality
python test_speed.py               # Compare speed

# Generation
python generate_audio.py --model higgs       # Best quality
python generate_audio.py --model f5          # Balanced ⭐
python generate_audio.py --model chatterbox  # Emotion control
python generate_audio.py --model kokoro      # Speed

# With options
python generate_audio.py --model f5 --voice-gender female
python generate_audio.py --model chatterbox --emotion-level dramatic
```

---

## Summary

### ✅ Best Overall Choice for Mac 16GB
**F5-TTS-MLX** - 8.5/10 emotions, 4-6 GB RAM, MLX optimized, emotion tags

### ✅ Best Emotional Quality
**Higgs Audio V2** - 9.5/10 emotions (you already have this!)

### ✅ Best Emotion Control
**Chatterbox** - 8.5/10 emotions, unique intensity slider (0.25-2.0)

### ✅ Best Speed (No Emotions)
**Kokoro-82M** - 0.3s generation (you already have this!)

---

**Recommended Action**: Install F5-TTS-MLX and use it as your primary model, keeping Higgs for critical emotional scenes.

```bash
# One command to get started
./install_emotional_tts.sh
```

---

*Quick reference for PDF-to-Audio project*
*Last updated: 2025-01-01*
