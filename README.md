# PDF / EPUB to Audiobook

Convert PDF and EPUB books to high-quality audiobook audio.

Three TTS backends: **Qwen3-TTS** (default), **F5-TTS**, **Kokoro**

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt
pip install mlx-audio                                            # Qwen3-TTS (default)

# 2. Extract text from book
python clean.py "MyBook.epub"

# 3. Generate audio
python generate_audio.py "extracted_pdf/MyBook/"

# 4. Combine chapters into one file
python combine_audio.py "extracted_pdf/MyBook/audio/"

# 5. (Optional) Convert to MP3
ffmpeg -i "extracted_pdf/MyBook/audio/combined_audio.wav" -q:a 2 audiobook.mp3
```

---

## Install

```bash
pip install -r requirements.txt
```

Install the TTS backend(s) you want to use:

```bash
# Qwen3-TTS — default, Apple MLX native, ~1.5 GB RAM
pip install mlx-audio

# F5-TTS — voice cloning, Apple MLX native, ~5 GB RAM
pip install git+https://github.com/lucasnewman/f5-tts-mlx.git

# Kokoro — fastest, built-in voices, ~300 MB RAM
brew install espeak-ng   # macOS dependency
```

---

## Pipeline

```
book.pdf / book.epub
      ↓  clean.py          — extract and clean text per chapter
extracted_pdf/BookName/{01_chapter.txt, 02_chapter.txt, ...}
      ↓  generate_audio.py — synthesize speech for each chapter
extracted_pdf/BookName/audio/{01_chapter.wav, 02_chapter.wav, ...}
      ↓  combine_audio.py  — join all chapters into one file
extracted_pdf/BookName/audio/combined_audio.wav
```

---

## Step 1 — Extract text

```bash
python clean.py book.pdf
python clean.py book.epub
```

| Option | Default | Description |
|---|---|---|
| `--extract-mode` | `chapters` | `chapters` splits by TOC, `whole` produces one file |
| `--no-toc` | — | Ignore TOC, one file per spine item |
| `--output-dir` | `extracted_pdf` | Output base directory |

---

## Step 2 — Generate audio

```bash
python generate_audio.py extracted_pdf/BookName/
```

| Option | Default | Description |
|---|---|---|
| `--model` | `qwen3` | `qwen3`, `f5`, `kokoro` |
| `--voice-name` | `Chelsie` | Voice name (model-specific, see below) |
| `--voice-gender` | `female` | F5-TTS only: `male`, `female` |
| `--reference-audio` | — | Path to voice clone reference clip (F5-TTS) |
| `--reference-text` | — | Transcript of reference clip (F5-TTS) |
| `--speed` | `1.0` | Playback speed 0.5–1.5, pitch-preserving |
| `--max-words` | auto | Words per synthesis chunk |
| `--device` | `cpu` | `cpu`, `mps`, `cuda` — ignored for MLX models |
| `--audio-dir` | `audio` | Output subdirectory name |

---

## Step 3 — Combine chapters

```bash
python combine_audio.py extracted_pdf/BookName/audio/
```

Output: `extracted_pdf/BookName/audio/combined_audio.wav`

---

## TTS Models

| Model | RAM | Voice clone | Backend |
|---|---|---|---|
| **Qwen3-TTS** (default) | ~1.5 GB | No | Apple MLX native |
| **F5-TTS** | ~5 GB | Yes | Apple MLX native |
| **Kokoro** | ~300 MB | No | PyTorch (MPS on Mac) |

---

## Qwen3-TTS

Default model. Native Apple MLX — no PyTorch, no memory bloat.
Consistent, warm narrator tone across long chapters.

### Basic usage

```bash
python generate_audio.py extracted_pdf/Book/
```

### Choose a voice

`--voice-name` selects the speaker. These are built-in voices:

| Voice | Character |
|---|---|
| `Chelsie` | Female, warm (default) |
| `Emily` | Female, clear |
| `Jessica` | Female, expressive |
| `Madison` | Female, bright |
| `Eric` | Male, measured |
| `Ethan` | Male, clear |
| `Lucas` | Male, deep |

```bash
python generate_audio.py extracted_pdf/Book/ --voice-name Emily
python generate_audio.py extracted_pdf/Book/ --voice-name Lucas
```

### Notes

- Voice cloning is **not supported** by this model. Use `--model f5` for that.
- Low temperature (0.1) is applied internally for consistent tone across chunks.
- For the 1.7B model (higher quality, ~6 GB): edit `qwen3_tts_wrapper.py` and set `DEFAULT_MODEL = _MODEL_1B7`.

---

## F5-TTS

MLX-native F5-TTS with **zero-shot voice cloning** — clone any voice from a short audio clip.

### Install

```bash
pip install git+https://github.com/lucasnewman/f5-tts-mlx.git
```

### Basic usage (default voice)

```bash
python generate_audio.py extracted_pdf/Book/ --model f5
```

### Voice cloning

Provide a 3–10 second reference clip and its transcript:

```bash
python generate_audio.py extracted_pdf/Book/ \
  --model f5 \
  --reference-audio narrator.wav \
  --reference-text "Exact words spoken in the clip."
```

- Reference audio can be **any format** (MP3, M4A, WAV, MOV) — converted automatically via ffmpeg.
- `--reference-text` is strongly recommended. Without it, cloning quality degrades.
- The cloned voice is used for all chapters in the run.

### Getting a reference clip

```bash
# Trim 8 seconds from any audio file
ffmpeg -i sample.mp3 -ss 5 -t 8 -ar 24000 -ac 1 reference.wav

# Record yourself (macOS)
sox -d -r 24000 -c 1 my_voice.wav trim 0 8
```

Free voice sources:
- [LibriVox](https://librivox.org) — public domain audiobooks, many narrator voices

### Notes

- 4-bit quantization is applied by default to fit in 16 GB RAM.
- Generation is slower than Qwen3 — about 2–3× longer per chunk.

---

## Kokoro

Fastest model. Multiple built-in voices, no reference clip needed.
Uses PyTorch with MPS fallback on Apple Silicon.

### Install

```bash
brew install espeak-ng
```

Kokoro model files must be present at `Kokoro/kokoro-v1_0.pth` and `Kokoro/voices/`.

### Basic usage

```bash
python generate_audio.py extracted_pdf/Book/ --model kokoro
```

### Choose a voice

| Voice | Character |
|---|---|
| `af` | American female — default warm mix |
| `af_bella` | American female — smooth |
| `af_sarah` | American female — clear |
| `af_sky` | American female — airy |
| `af_nicole` | American female — expressive |
| `bf_emma` | British female — natural |
| `bf_isabella` | British female — elegant |

```bash
python generate_audio.py extracted_pdf/Book/ --model kokoro --voice-name bf_isabella
python generate_audio.py extracted_pdf/Book/ --model kokoro --voice-name af_sarah
```

### Notes

- Fastest of the three — good for quick drafts or lower-end hardware.
- No voice cloning. Voice is fixed to built-in voice packs.
- RAM peak during chunk generation is normal (~500 MB spike per chunk); PyTorch reuses the allocation.

---

## Speed control

Applies to all models. Pitch stays unchanged.

```bash
python generate_audio.py extracted_pdf/Book/ --speed 0.85
```

| Speed | Effect |
|---|---|
| `0.75` | Very slow, meditative |
| `0.85` | Slow, calm narration |
| `1.0` | Natural pace (default) |
| `1.15` | Slightly faster |
| `1.3` | Fast, dense text |

---

## Text normalization

Applied automatically before synthesis:

| Input | Spoken |
|---|---|
| `Mr. Smith` | Mister Smith |
| `Dr. Lee` | Doctor Lee |
| `1990` | nineteen ninety |
| `$5` | five dollars |
| `75%` | seventy-five percent |
| `3rd` | third |
| `—` | pause |
| `…` | pause |

---

## MP3 output

```bash
# Single file
ffmpeg -i combined_audio.wav -q:a 2 audiobook.mp3

# All chapter WAVs in a directory
for f in extracted_pdf/Book/audio/*.wav; do
  ffmpeg -i "$f" -q:a 2 "${f%.wav}.mp3"
done
```

---

## EPUB notes

EPUB extraction follows the spine (reading order). Chapter titles come from heading tags or TOC entries. All `generate_audio.py` commands work unchanged.

```bash
python clean.py book.epub                        # default: split by chapters
python clean.py book.epub --extract-mode whole   # single file, no chapter split
python clean.py book.epub --no-toc               # ignore TOC, one file per spine item
```

---

## Full examples

### Default — Qwen3-TTS, Chelsie voice

```bash
python clean.py "Adventures of Sherlock Holmes.epub"
python generate_audio.py "extracted_pdf/Adventures of Sherlock Holmes/"
python combine_audio.py "extracted_pdf/Adventures of Sherlock Holmes/audio/"
ffmpeg -i "extracted_pdf/Adventures of Sherlock Holmes/audio/combined_audio.wav" -q:a 2 sherlock.mp3
```

### F5-TTS with voice cloning

```bash
python clean.py "My Book.epub"
python generate_audio.py "extracted_pdf/My Book/" \
  --model f5 \
  --reference-audio my_narrator.wav \
  --reference-text "The exact words spoken in the reference clip."
python combine_audio.py "extracted_pdf/My Book/audio/"
```

### Kokoro — fastest run

```bash
python clean.py "My Book.epub"
python generate_audio.py "extracted_pdf/My Book/" --model kokoro --voice-name af_bella --speed 1.1
python combine_audio.py "extracted_pdf/My Book/audio/"
```
