# samples/

Reference clips for voice cloning. Media only — nothing here is load-bearing.

| File | What it is |
|---|---|
| `thrilok_ref.wav` | **The clone reference.** 4.86 s, 24 kHz mono PCM, ~170 Hz |
| `voice_preview_female.wav` | 26.7 s alternate reference — a longer clip holds pitch better (numbers in the root README) |
| `voice_preview_female.mp3` | Original MP3 the WAV above was converted from |

Transcripts live in `voices.json`, not here.

## Rules for a new reference clip

1. **Container must match the extension.** Two files were mislabelled early on —
   a `.wav` that was really M4A (`soundfile` refused it: "Format not recognised")
   and an `.mp3` that was really a MOV. Convert, never rename:

   ```bash
   ffmpeg -i whatever.m4a -ar 24000 -ac 1 -c:a pcm_s16le samples/name.wav
   file samples/name.wav   # expect: RIFF ... WAVE audio, PCM 16 bit, mono 24000 Hz
   ```

2. **Longer is better.** A 5 s clip loses roughly a fifth of the pitch register;
   25 s+ holds it within a few percent. 8–30 s of clean speech, no music.

3. **Transcript must be exact.** Auto-transcribe, then read it back once:

   ```bash
   ffmpeg -y -i samples/name.wav -ar 16000 -ac 1 /tmp/probe.wav
   # faster-whisper large-v3-turbo, passing a float32 array (not a path —
   # its file loader breaks on huggingface_hub 2.x)
   ```
