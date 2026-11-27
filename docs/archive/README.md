# Archive

Historical notes, kept for reference only — **not** a description of the current
code. These were written around the Higgs Audio V2 / PyTorch-MPS era, which the
project no longer uses (the pipeline is MLX-native now). `README.md` at the repo
root is authoritative.

| File | Why it's stale |
|---|---|
| `MPS_*.md`, `RESEARCH_SUMMARY.md` | PyTorch MPS tuning for Higgs Audio V2 — removed from the project; MLX handles Metal directly |
| `VOICE_CLONING_*.md` | Plans written against Higgs Audio V2; cloning now ships in `qwen3_tts_wrapper.py` and `f5_audio_wrapper.py` |
| `IMPLEMENTATION_COMPLETE.md`, `KOKORO_VOICE_BLENDING_GUIDE.md` | Kokoro status notes from Oct 2025; current usage is in the root README |
| `*.sh` | Pointed at a conda env (`/Volumes/personal/conda_envs/audio`) that is no longer used; the venv + `requirements.txt` replaced them |
