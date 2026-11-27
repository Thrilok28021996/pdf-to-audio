# samples/

Reference clips for voice cloning, plus demo renders. Everything here is media —
gitignored, never load-bearing for the code.

| File | What it is |
|---|---|
| `female_clip_24k.wav` | 4.95 s, 24 kHz mono PCM — the canonical reference for `narrator-f` |
| `thrilok_ref.wav` | 4.86 s, 24 kHz mono PCM — second take of the same line, ~170 Hz |
| `clone_ab_test.wav` | A/B render: reference clip → qwen3 clone → preset voice (Serena) |
| `demo_clone_serena-qwen3.wav` | Full-pipeline output, cloned voice |
| `demo_preset_qwen3.wav` | Full-pipeline output, preset voice |
| `cover-*.png` | Book cover art |

## Reference clip rules

Cloning needs a clip the TTS backend can decode **and** a transcript you are sure
of. Both failure modes bit us here, so:

1. **Container must match the extension.** Two of the original files were
   mislabelled — a `thrilok.wav` that was really M4A (`soundfile` refused it with
   "Format not recognised") and a `female_clip.mp3` that was really a MOV. Always
   convert rather than rename:

   ```bash
   ffmpeg -i whatever.m4a -ar 24000 -ac 1 -c:a pcm_s16le samples/name.wav
   file samples/name.wav      # expect: RIFF ... WAVE audio, PCM 16 bit, mono 24000 Hz
   ```

2. **Transcript must be exact.** Auto-transcribe and then read it back once:

   ```bash
   ffmpeg -y -i samples/name.wav -ar 16000 -ac 1 /tmp/probe.wav
   # faster-whisper large-v3-turbo; pass a float32 array, not a path —
   # faster-whisper's file loader breaks on huggingface_hub 2.x
   ```
