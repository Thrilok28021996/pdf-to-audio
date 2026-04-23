# PDF / EPUB to Audiobook

Convert PDF and EPUB books to audiobook audio using natural TTS voices.

## Install

```bash
pip install -r requirements.txt

# Pick the TTS model(s) you want:
pip install chatterbox-tts                                        # Chatterbox (recommended)
pip install git+https://github.com/lucasnewman/f5-tts-mlx.git   # F5-TTS
brew install espeak-ng                                            # Kokoro dependency (macOS)
```

---

## Pipeline

```
book.pdf / book.epub
      ↓  clean.py
extracted_pdf/BookName/{01_chapter.txt, 02_chapter.txt, ...}
      ↓  generate_audio.py
extracted_pdf/BookName/audio/{01_chapter.wav, 02_chapter.wav, ...}
      ↓  combine_audio.py
extracted_pdf/BookName/audio/combined_audio.wav
```

### Step 1 — Extract text

```bash
python clean.py book.pdf
python clean.py book.epub
```

Options:
```
--extract-mode chapters   Split by TOC/chapters (default)
--extract-mode whole      Single file
--no-toc                  Skip TOC detection
--output-dir DIR          Output base directory (default: extracted_pdf)
```

### Step 2 — Generate audio

```bash
python generate_audio.py extracted_pdf/BookName/
```

Options:
```
--model chatterbox|f5|kokoro   TTS model (default: chatterbox)
--device mps|cuda|cpu          Device (default: mps)
--audio-dir DIR                Output subdir name (default: audio)
--max-words N                  Words per chunk (default: model-appropriate)
```

### Step 3 — Combine chapters

```bash
python combine_audio.py extracted_pdf/BookName/audio/
```

Output: `extracted_pdf/BookName/audio/combined_audio.wav`

---

## TTS Models

| Model | Best for | Speed | Voice control |
|---|---|---|---|
| **Chatterbox** | Storytelling, emotion control, voice clone | Medium | High |
| **F5-TTS** | Stable long-form, voice clone | Medium | Medium |
| **Kokoro** | Fast batch, multiple built-in voices | Fast | Low |

---

## Chatterbox

Default model. Natural male voice with emotion control.

### Basic

```bash
python generate_audio.py extracted_pdf/Book/ --model chatterbox
```

### Calm / sensuous narration

```bash
python generate_audio.py extracted_pdf/Book/ \
  --model chatterbox \
  --exaggeration 0.35 \
  --cfg-weight 0.3
```

| Parameter | Range | Effect |
|---|---|---|
| `--exaggeration` | 0.0–1.0 | Emotion intensity. 0.2–0.4 = calm/intimate. 0.7+ = dramatic. |
| `--cfg-weight` | 0.0–1.0 | Guidance tightness. 0.2–0.3 = relaxed/natural. 0.6+ = precise. |

Tuning guide:
```
Calm bedtime narration   : --exaggeration 0.2 --cfg-weight 0.2
Sensuous storytelling    : --exaggeration 0.35 --cfg-weight 0.3  ← default
Engaging adventure       : --exaggeration 0.5 --cfg-weight 0.4
Dramatic thriller        : --exaggeration 0.7 --cfg-weight 0.5
```

### Speed control

Applies to all models. Uses time-stretching — pitch stays the same.

```bash
python generate_audio.py extracted_pdf/Book/ --speed 0.85
```

```
--speed 0.75   very slow, meditative
--speed 0.85   slow, calm
--speed 0.9    slightly slow (default)
--speed 1.0    natural model speed
--speed 1.1    slightly faster
```

### Voice cloning

Clone any voice from a 5–10 second audio clip.

```bash
python generate_audio.py extracted_pdf/Book/ \
  --model chatterbox \
  --reference-audio narrator.wav \
  --exaggeration 0.35
```

Reference audio rules:
- 5–10 seconds is ideal
- WAV or MP3 both accepted — auto-converted to 24kHz mono WAV internally
- Clear speech — no music, no background noise
- Style matters: calm reference → calm output

**Getting a reference clip:**

```bash
# Record yourself (macOS)
sox -d -r 24000 -c 1 my_voice.wav trim 0 8

# Trim from any MP3 (e.g. LibriVox or Audible sample)
ffmpeg -i sample.mp3 -ss 5 -t 8 -ar 24000 -ac 1 reference.wav
```

Free voice sources:
- [LibriVox](https://librivox.org) — public domain audiobooks, many voices
- Audible sample previews (~90s, trim to 8s)
- Record yourself

---

## Kokoro

Fastest option. Multiple built-in female voices, no reference clip needed.

```bash
python generate_audio.py extracted_pdf/Book/ \
  --model kokoro \
  --voice-name bf_isabella
```

Available voices:

| Voice | Character |
|---|---|
| `af` | American female — warm mix (default) |
| `af_bella` | American female — Bella, smooth |
| `af_sarah` | American female — Sarah, clear |
| `af_sky` | American female — Sky |
| `af_nicole` | American female — Nicole |
| `bf_emma` | British female — Emma |
| `bf_isabella` | British female — Isabella, elegant |

Blend voices for custom tone:
```python
from kokoro_audio_wrapper import KokoroAudioWrapper

custom = KokoroAudioWrapper.blend_voices({
    'bf_isabella.pt': 0.6,
    'af_bella.pt': 0.4,
}, output_name='my_narrator.pt')
```

---

## F5-TTS

Stable long-form narration with voice cloning. Apple Silicon native.

```bash
python generate_audio.py extracted_pdf/Book/ \
  --model f5 \
  --voice-gender female \
  --reference-audio narrator.wav
```

---

## MP3 output

The pipeline outputs WAV. Convert after:

```bash
# Single file
ffmpeg -i combined_audio.wav -q:a 2 audiobook.mp3

# All chapters at once
for f in extracted_pdf/Book/audio/*.wav; do
  ffmpeg -i "$f" -q:a 2 "${f%.wav}.mp3"
done
```

Reference audio for voice cloning can be MP3 directly — no conversion needed.

---

## EPUB notes

EPUB extraction follows the spine (reading order). Chapters are titled from heading tags or TOC. Output is identical to PDF — same `generate_audio.py` command works unchanged.

If a book has no TOC or has front matter you want to skip:
```bash
python clean.py book.epub --extract-mode whole   # single file
python clean.py book.epub --no-toc               # ignore TOC, one file per spine item
```

---

## Full example

```bash
# 1. Extract
python clean.py "Adventures of Sherlock Holmes.epub"

# 2. Generate (calm male voice)
python generate_audio.py "extracted_pdf/Adventures of Sherlock Holmes/" \
  --model chatterbox \
  --exaggeration 0.35 \
  --cfg-weight 0.3

# 3. Combine
python combine_audio.py "extracted_pdf/Adventures of Sherlock Holmes/audio/"

# 4. Optional: convert to MP3
ffmpeg -i "extracted_pdf/Adventures of Sherlock Holmes/audio/combined_audio.wav" \
  -q:a 2 sherlock.mp3
```


python generate_audio.py '/Volumes/personal/programmingFolders/pdf-to-audio/extracted_pdf/Dead Heat_ An Alpha and Omega Novel -- Briggs, Patricia -- Alpha and Omega 4, 2015 -- Little, Brown Book Group Limited -- isbn13 9780356501628 -- 8a83be1e42cd6b6a2325256a97ce2d49 -- Anna’s Archive' --reference-audio /Volumes/personal/programmingFolders/pdf-to-audio/female_clip.wav
