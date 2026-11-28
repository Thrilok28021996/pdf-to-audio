# PDF / EPUB to Audiobook

Convert PDF and EPUB books to audiobook audio, with **zero-shot voice cloning**.

Four TTS backends: **Qwen3-TTS** (default — also the cloning default), **F5-TTS**,
**Voxtral**, **Kokoro**.

| Model | RAM | Voice cloning | Backend | Use it for |
|---|---|---|---|---|
| **`qwen3`** (default) | ~2.5 GB | **Yes** — 5 s clip + transcript | Apple MLX | Everything; fastest of the cloners |
| **`zonos`** | ~0.9 GB | **Yes** — clip only, no transcript | Apple MLX (44.1 kHz) | Most human-sounding delivery measured here |
| **`f5`** | ~5 GB | **Yes** — zero-shot | Apple MLX | Maximum clone fidelity, slower, tight on 16 GB |
| **`voxtral`** | ~3.5 GB | No (not in the MLX port) | Apple MLX | Preset voices only, high quality |
| **`kokoro`** | ~300 MB | No | PyTorch (CPU/MPS) | Fast drafts, no cloning |

---

## Quick Start (this machine: Apple Silicon, 16 GB)

```bash
cd pdf-to-audio
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # core + mlx-audio (qwen3, zonos, voxtral)

# Whole book in one command: extract (if needed) -> every chapter -> join -> MP3
python make_audiobook.py MyBook.epub --voice-profile thrilok --mp3

# Or already-extracted chapters
python make_audiobook.py extracted_pdf/MyBook --voice-profile thrilok --mp3
```

Re-running is safe: finished chapters are skipped, an interrupted chapter resumes
from its chunk cache. A full book takes hours — run it in the background:

```bash
nohup .venv/bin/python make_audiobook.py extracted_pdf/MyBook --mp3 > render.log 2>&1 &
tail -f render.log
```

### Step by step, when you want control

```bash
python clean.py "MyBook.epub"                          # 1. text
python generate_audio.py extracted_pdf/MyBook/ --voice-profile thrilok   # 2. audio
python combine_audio.py extracted_pdf/MyBook/audio/    # 3. one file
ffmpeg -i extracted_pdf/MyBook/audio/combined_audio.wav -q:a 2 audiobook.mp3
```

> Always run from the activated venv. If you launch Python from a shell that
> exports its own `PYTHONPATH`, clear it first (`unset PYTHONPATH`), otherwise a
> foreign `numpy`/`scipy` shadows the venv's and imports fail.

> Model weights land in `$HF_HOME` (this machine: `/Volumes/personal/huggingface`,
> set in `~/.zshrc`). Launching from a shell without it drops ~2.5 GB into
> `~/.cache/huggingface` instead — export `HF_HOME=/Volumes/personal/huggingface`
> in non-login shells (cron, scripts, editors) to keep the boot disk clean.

Optional backends:

```bash
pip install git+https://github.com/lucasnewman/f5-tts-mlx.git   # f5
pip install torch && brew install espeak-ng                      # kokoro
```

---

## Voice cloning

Two models can clone: **`qwen3`** (recommended) and **`f5`**.
Both need the same two things:

1. a **3–10 second reference clip** (any format — MP3, M4A, WAV, MOV);
2. the **exact transcript of that clip**, as `--reference-text`.

The transcript is not optional. Without it the model drifts back to a generic
voice and the whole run is wasted, so `generate_audio.py` refuses to start.

### Saved voice profiles (recommended)

Stop retyping the clip path and transcript. They live in `voices.json`:

```json
{
  "thrilok": {
    "model": "qwen3",
    "reference_audio": "samples/thrilok_self.wav",
    "reference_text": "The Take Smart Notes principle is based on established psychological insight and draws from a tried and tested note-taking technique. …",
    "speed": 0.8
  }
}
```

```bash
python generate_audio.py extracted_pdf/Book/ --voice-profile thrilok
```

Shipped profiles: `thrilok` (default — Qwen3 1.7B clone), `thrilok-zonos`
(ZONOS3-Mini, same clip), `thrilok-f5` (F5), `preset-serena` (no cloning).
Relative paths resolve against the repo root. Explicit flags override the profile,
so `--voice-profile thrilok --speed 0.9` works.

The reference is now 29.9 s (`samples/thrilok_self.wav`). Length is the single
biggest lever on clone fidelity — the 4.86 s clip this replaced produced a clone
**19.7% flat** in pitch; the 29.9 s clip produces **−0.6%**. If you switch clips,
keep them 20 s or longer.

### Accepted configuration

Blind same-content A/B (two 7 s human segments, two clone segments reading the same
words, beep-announced): **the listener could not separate them.** That is the
acceptance bar for casual listening, so these settings are frozen:

| | |
|---|---|
| Backend / checkpoint | `qwen3` → `Qwen3-TTS-12Hz-1.7B-Base-8bit` |
| Reference | `samples/thrilok_self.wav`, 29.9 s, exact transcript |
| Speed / temperature | `0.8` (~162 WPM) / `0.3` |
| Chunking | 100 words max, micro-chunks < 20 words merged forward |
| Joins | trim + text-aware gaps + 180 ms tail decay |

Measured against the human reference: pitch drift +0.6%, F0 IQR 27.5 vs 24.5,
WER 0.00, no drift over 25 chunks. The one remaining gap is fine pitch
micro-variation (1.45 vs 2.40 Hz) — inaudible on speakers and earbuds, audible on
good headphones, and **not** fixable by temperature (tested 0.3/0.55/0.8: flat).

### Or pass the clip directly

```bash
python generate_audio.py extracted_pdf/Book/ \
  --model qwen3 \
  --reference-audio samples/thrilok_self.wav \
  --reference-text "The Take Smart Notes principle is based on established psychological insight and draws from a tried and tested note-taking technique."
```

The cloned voice is used for every chunk in the run. Do **not** also pass
`--voice-name` — preset speakers and reference audio are mutually exclusive in
Qwen3-TTS, and the wrapper drops the speaker automatically when cloning.

### Making a reference clip

```bash
# Trim 8 s out of any recording, 24 kHz mono
ffmpeg -i sample.mp3 -ss 5 -t 8 -ar 24000 -ac 1 samples/reference.wav

# Record yourself (macOS)
sox -d -r 24000 -c 1 samples/my_voice.wav trim 0 8
```

Then write down exactly what was said — read a sentence you can transcribe
perfectly. Public-domain narration to sample: [LibriVox](https://librivox.org).

### Which one to pick on 16 GB

Measured on this machine (same reference voice, 31-word passage; WER =
whisper-large-v3-turbo transcription error against the input text, F0 = median
pitch vs the reference):

| Model | Reference | Pitch drift | WER | Speed | RAM |
|---|---|---|---|---|---|
| `qwen3` 0.6B Base | 4.95 s | **−23%** | 0.00 | 1.0× realtime | ~1.5 GB |
| `qwen3` 0.6B Base | 26.7 s | +8% | 0.00 | 1.35× realtime | ~1.5 GB |
| `qwen3` 1.7B Base (8-bit) | 26.7 s | **−0.9%** | 0.00 | 1.27× realtime | ~2.5 GB |
| `f5` | 4.95 s | +62% | 0.10 | 2.9× realtime | ~5 GB |
| `f5` | 26.7 s | −2% | **0.53** | 10× realtime | ~5 GB |

Read that table as: **reference-clip length beats model choice.** A 5 s clip
costs you a fifth of your pitch register no matter which model you use; a 27 s
clip puts qwen3-1.7B within 1% of the reference. F5 tracks pitch well but garbles
long references and is 10× slower than realtime on this machine — fine for a
trailer, not for twelve chapters.

So the defaults here are:

- **`--voice-profile narrator-f`** — qwen3 **1.7B** Base on the 26.7 s reference,
  `speed 0.8` (≈162 WPM). Cloning defaults to 1.7B now: same speed class as 0.6B,
  but it tracks the reference register within 1% instead of 8%.
- **`PDF2AUDIO_QWEN3_MODEL=...0.6B-Base-bf16`** — drop to 0.6B for drafts.
- **`--ref-mode xvector`** — condition on a speaker embedding instead of an ICL
  prompt: no transcript needed, but on this reference it measured *flatter*
  (F0 IQR 13.6 vs 19.6), so icl stays the default.
- **`f5`** — only if you specifically want its timbre on short material, and only
  with a short (3–15 s) reference.

Qwen3 outputs ~200 WPM at `speed 1.0`, which is too brisk for narration — the
profiles ship with `speed 0.8` for that reason.

### Beyond qwen3 — other 2026 cloners, measured

Same reference clip (26.7 s), same sentence, same metrics. `F0 IQR` is pitch
variation inside the utterance — the reference (a human) scores 19.2, and a flat
reading is the single most reliable "sounds synthetic" tell:

| Model | License | Pitch drift | F0 IQR | WER | WPM | RTF | Disk |
|---|---|---|---|---|---|---|---|
| *human reference* | — | — | 19.2 | — | — | — | — |
| `qwen3` 1.7B (icl) | Apache-2.0 | −0.9% | 19.6 | 0.00 | 219 | **1.27×** | 2.9 GB |
| `zonos3-mini` | Apache-2.0 | **+0.3%** | **33.3** | 0.00 | 180 | 1.95× | 0.9 GB |
| `chatterbox-multilingual-v3` | MIT | −0.9% | 10.5 | 0.00 | 189 | 3.22× | 3.2 GB |
| `vibevoice-1.5B` | MIT | −17.6% | 63.5 | 0.00 | 188 | 2.03× | 2.7 GB |

All four are intelligible and clone the register acceptably except VibeVoice,
which is dynamic to the point of drifting. **ZONOS3-Mini is the most human-sounding
of the batch** — near-perfect register plus more intonation movement than the
human clip itself, at 0.9 GB and 44.1 kHz. Chatterbox is the steadiest (which is
pleasant for twelve chapters, less "alive"), qwen3 is the fastest, and VibeVoice
is built for 90-minute multi-speaker material rather than single-narrator books.

Only `qwen3`, `f5`, `voxtral` and `kokoro` have wrappers in this repo today. The
others are one adapter each — `mlx_audio.tts.utils.load_model(repo)` then
`model.generate(text=..., ref_audio=...)`.

Deliberately left out: **Audio8-TTS-Realistic-0.6B** (top of the public TTS Arena
for naturalness, 0.6B, Apache-2.0) has no MLX/mlx-audio path — it would need a
separate runtime, which is the only reason it isn't in the table. **Higgs Audio v3**
(4B) is the strongest quality-wise but ships under a research licence and needs
~8 GB; **IndexTTS-2** and **Fish Audio S2** have restrictive weight licences that
make publishing narration risky.

### How long does the clone stay consistent?

Measured on a real 2,163-word chapter (21 chunks / 15.5 min for zonos, 25 chunks /
13.7 min for qwen3), speaker similarity = ECAPA-VoxCeleb cosine against the
reference clip:

| | mean sim | per-chunk σ | slope | first third → last third | F0 drift |
|---|---|---|---|---|---|
| *human control (clip in 2 s windows)* | 0.720 | 0.082 | +0.0035 | ±0.010 | — |
| `zonos` | 0.716 | 0.068 | −0.0013 (r²=0.013) | 0.726 → 0.725 | −6 Hz (r²=0.07) |
| `qwen3` 1.7B | 0.698 | 0.032 | +0.0019 (r²=0.18) | 0.682 → 0.710 | −3 Hz (r²=0.03) |

**There is no cumulative drift, in either model.** That is structural, not luck:
every chunk is re-conditioned on the reference clip and nothing is fed back — no
previous chunk, no running state, no accumulated context. Compare that with
generation that continues from its own last output, where similarity measurably
falls (0.87 → 0.65 over 15 chunks in published MLX Qwen3 long-form experiments).

The variation that does exist is per-chunk *jitter*, not decay: zonos swings
±0.068 (about the same as the human control's own ±0.082 and slightly less),
qwen3 is the tightest at ±0.032. Both slopes sit under r²=0.2, i.e. indistinguishable
from noise, and the first-to-last difference is smaller than one standard
deviation of the human clip.

Literature agrees on the shape of the problem: speaker similarity "drifts down
for every system" when measured per chunk, but the gold human reference drifts too
— so the metric has an inherent negative bias (arXiv:2610.06057). Qwen3-TTS is
reported as holding up better than most under naive chunking and best-in-class on
boundary pitch/energy continuity (arXiv:2606.18485). The real consistency risk in
this pipeline is therefore **not the model going stale over chapters** — it's
(a) chunk-boundary prosody resets, since each chunk starts a fresh sentence, and
(b) a reference clip whose pacing gets copied wholesale.

Practical consequence: a 12-chapter, 7-hour book stays inside qwen3's
0.70 ± 0.09 (3σ) and zonos's 0.72 ± 0.20 band with no trend, and the two models
can be A/B'd per chapter without the voice "aging" between them.

---

## Pipeline

```
book.pdf / book.epub
      ↓  make_audiobook.py   one command: all of the below, resumable
      ↓  clean.py            extract + clean text per chapter
extracted_pdf/BookName/{01_chapter.txt, 02_chapter.txt, ...}
      ↓  generate_audio.py   chunk → synthesize → cache each chunk → assemble
extracted_pdf/BookName/audio/{01_chapter.wav, ...}      ← finished chapters
extracted_pdf/BookName/audio/01_chapter_chunks/         ← resume cache
      ↓  combine_audio.py    join chapters (streams, never loads the book)
extracted_pdf/BookName/audio/combined_audio.wav
      ↓  ffmpeg              audiobook MP3
```

Chunks are written to disk as they are generated, so an interrupted run resumes
where it stopped, and chapter assembly streams chunk → filter → int16 straight to
the output file. A one-hour chapter therefore costs no more RAM than a one-minute
one (the old path built ~700 MB of float32 in memory, which is what pushed F5
runs into swap on 16 GB).

Deleting `*_chunks/` is safe once a chapter WAV exists — that is pure cache.

---

## Step 0 — one command for the whole book

```bash
python make_audiobook.py extracted_pdf/BookName --voice-profile thrilok --mp3
```

| Option | Default | Description |
|---|---|---|
| `book` | — | `.pdf` / `.epub` (extracts first) or a directory of chapter `.txt` |
| `--voice-profile` | `thrilok` | Profile from `voices.json` |
| `--model` | profile's | Override backend (`qwen3`/`zonos`/`f5`/`kokoro`/`voxtral`) |
| `--speed` | profile's | Override playback speed |
| `--max-words` | model default | Words per synthesis chunk |
| `--audio-dir` | `audio` | Per-chapter output subdir |
| `--skip` | `characters.txt`, `plot_outline.txt`, `generation_log.txt` | Extra `.txt` to ignore |
| `--mp3` | off | Also encode 192 kbps MP3 with a title tag |
| `--force` | off | Re-render chapters that already exist |
| `--dry-run` | off | Print the exact commands, run nothing |

It prints chapter/word counts and an estimated duration up front, then runs the
three stages. Resumable at both levels: finished chapters are skipped, and a
half-finished chapter continues from its chunk cache.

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
| `--model` | `qwen3` | `qwen3`, `zonos`, `f5`, `voxtral`, `kokoro` |
| `--voice-profile` | — | Named voice from `voices.json` |
| `--voice-name` | `Chelsie` | Preset voice (model-specific); ignored when cloning |
| `--reference-audio` | — | Voice-clone reference clip (qwen3 / f5) |
| `--reference-text` | — | Exact transcript of the clip — **required** for cloning |
| `--speed` | `1.0` | Playback speed 0.5–1.5, pitch-preserving |
| `--max-words` | auto | Words per synthesis chunk (qwen3 100, f5 200, kokoro 150, voxtral 200) |
| `--tts-temperature` | `0.3` | Qwen3 sampling temperature; `0.0` collapses long chunks into silence |
| `--device` | `cpu` / auto | PyTorch device for `qwen3`/`kokoro`; ignored by MLX models |
| `--audio-dir` | `audio` | Output subdirectory name |
| `--force` | off | Delete cached chunks and regenerate |

### Chunk joins — why they stop sounding stitched

Assembly is where a chunked narration either reads or rattles. Three things
happen at every join:

1. **Silence trim.** Each chunk is trimmed of its own lead/tail silence. TTS chunks
   end with wildly different amounts of dead air; leaving it in means the code
   "adds 0.42 s" but the real pause wanders. Trimming first made the measured
   pause lengths match the configured ones.
2. **Text-aware pauses.** The gap that follows a chunk is sized by what the text
   says: comma `0.18 s`, sentence `0.42 s`, paragraph `1.05 s`, scene break
   `1.8 s` (`PDF2AUDIO_GAP_*` overrides).
3. **Tail decay across the seam.** Instead of cutting to digital silence in one
   sample, the last 180 ms fades out into the gap (`PDF2AUDIO_BRIDGE_MS`), so
   energy decays across the join instead of stopping dead.

Measured on a synthetic worst case (chunks whose pitch and trailing silence differ
by design), the abruptest speech→silence drop fell from **174 dB in one 10 ms frame
to 20 dB spread over the fade**; on real speech it went 10.1 → 9.5 dB with
**2.35 s of dead air removed**. On a 5-paragraph demo the four paragraph gaps came
out at **1.16 / 1.15 / 1.15 / 1.14 s** — deterministic to ±10 ms, where the old
code produced whatever the model happened to leave behind.

What this does *not* do is carry prosody: pitch still resets per chunk, because
every chunk is generated independently from the reference.

### Speed, and F5's built-in pace

`--speed` time-stretches the finished chunk (pitch preserved). F5 *also* has a
model-side speaking rate, `F5_PACE` (default `0.78` ≈ 160 WPM — 1.0 sounds like a
rushed 248 WPM), set with an env var:

```bash
PDF2AUDIO_F5_PACE=0.85 python generate_audio.py extracted_pdf/Book/ --model f5
```

Pace is handed to F5 only while `--speed` stays at 1.0, so the two never stack
into an unusable 0.6×. Every setting that changes audio — model, voice, reference
transcript, speed, temperature, chunk size — is part of the chunk-cache
fingerprint, so changing any of them regenerates instead of mixing voices.

---

## Step 3 — Combine chapters

```bash
python combine_audio.py extracted_pdf/BookName/audio/
```

Output: `extracted_pdf/BookName/audio/combined_audio.wav`

---

## Preset voices (no cloning)

### Qwen3-TTS — `--voice-name`

Two different checkpoints back this model, picked automatically:

| Mode | Checkpoint | RAM | Notes |
|---|---|---|---|
| cloning (a reference clip is given) | `0.6B-Base` | ~1.5 GB | presets don't exist here |
| preset (no clip) | `0.6B-CustomVoice` | ~1.5 GB | separate ~1.2 GB download, once |

Preset speakers: `serena` (default), `vivian`, `uncle_fu`, `ryan`, `aiden`,
`ono_anna`, `sohee`, `eric`, `dylan`. Old names from earlier builds
(`Chelsie`, `Jessica`, `Madison`, `Emily`, `Ethan`, `Lucas`) are aliased onto
these, so existing commands keep working.

```bash
python generate_audio.py extracted_pdf/Book/ --voice-name ryan
```

Bigger clone model (~2.5 GB quantized, higher quality — already on disk here):

```bash
PDF2AUDIO_QWEN3_MODEL=mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit \
  python generate_audio.py extracted_pdf/Book/ --voice-profile narrator-f
```

Low temperature (0.3) keeps tone consistent across chunks. The wrapper also
detects degenerate output (silence, or a chunk that runs to the token cap),
resamples with a fresh seed, then splits the chunk before failing loudly.

### Kokoro — `--voice-name`

`af` (default mix), `af_bella`, `af_sarah`, `af_sky`, `af_nicole`, `bf_emma`,
`bf_isabella`.

```bash
python generate_audio.py extracted_pdf/Book/ --model kokoro --voice-name bf_isabella
```

Needs `Kokoro/kokoro-v1_0.pth` and `Kokoro/voices/` (already in this repo) plus
`espeak-ng`.

### Voxtral — `--voice-name`

`casual_female`, `cheerful_female`, `neutral_female`, `casual_male`,
`neutral_male`, plus French, Spanish, German, Italian, Portuguese, Dutch, Hindi
and Arabic voices. 6-bit quantized by default (~3.5 GB, noticeably less hiss than
4-bit).

```bash
python generate_audio.py extracted_pdf/Book/ --model voxtral --voice-name neutral_male
```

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

Paragraph breaks survive normalization (they drive paragraph/scene pauses at
assembly). Only runs of spaces and tabs are collapsed — never newlines.

---

## Audio shape

- 24 kHz mono; chapters are written as 16-bit PCM WAV.
- Each chunk: 80 Hz high-pass (state carried across chunks, so no seams) →
  peak normalized to −0.4 dBFS.
- Chunk-level loudness is equalized before saving, so chapters don't drift in
  perceived volume.

---

## MP3 output

```bash
ffmpeg -i combined_audio.wav -q:a 2 audiobook.mp3

for f in extracted_pdf/Book/audio/*.wav; do
  ffmpeg -i "$f" -q:a 2 "${f%.wav}.mp3"
done
```

---

## EPUB notes

EPUB extraction follows the spine (reading order). Chapter titles come from
heading tags or TOC entries. All `generate_audio.py` commands work unchanged.

```bash
python clean.py book.epub                        # chapters (default)
python clean.py book.epub --extract-mode whole   # one file
python clean.py book.epub --no-toc               # one file per spine item
```

---

## Layout

```
clean.py / extract.py / extract_epub.py   text extraction
generate_audio.py                         chunking, caching, synthesis, assembly
qwen3_tts_wrapper.py                      Qwen3-TTS via mlx-audio (+ cloning)
zonos_tts_wrapper.py                      ZONOS3-Mini via mlx-audio (+ cloning, 44.1 kHz)
f5_audio_wrapper.py                       F5-TTS-MLX (+ cloning)
voxtral_tts_wrapper.py                    Voxtral via mlx-audio (presets only)
kokoro_audio_wrapper.py                   Kokoro-82M via PyTorch
combine_audio.py                          join chapter WAVs
utils.py                                  join/trim/fade, normalization, helpers
config.py                                 env-overridable settings (PDF2AUDIO_*)
voices.json                               saved voice-clone profiles
samples/                                  reference clips
tools/                                    karaoke video renderers (optional)
```

`config.py` knobs (all overridable with `PDF2AUDIO_*` env vars):
`TEMPERATURE`, `SILENCE_GAP_SECONDS` (0.3), `TARGET_DBFS`, `F5_QUANTIZATION` (4),
`F5_PACE` (0.78), `LOG_LEVEL`, `OUTPUT_DIR`.
