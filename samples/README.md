# samples/

Reference clips for voice cloning. Media only — nothing here is load-bearing.

| File | What it is |
|---|---|
| `thrilok_self.wav` | **The clone reference.** 29.9 s, 24 kHz mono PCM, ~149 Hz, decoded from `thrilok-self.mp3` (48 kHz ALAC) |
| `thrilok-self.mp3` | Original recording (actually ALAC-in-M4A, despite the extension) |
| `voice_preview_female.wav` | Alternate reference, 26.7 s |
| `voice_preview_female.mp3` | Original MP3 the WAV above was converted from |
| `demo_thrilok_self.wav` | 5-paragraph render from `thrilok_self.wav`, new joins |
| `ab_thrilok_self.wav` | 11 s real voice → 11 s clone, same sentence flow |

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
