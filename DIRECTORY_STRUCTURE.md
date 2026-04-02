# Directory Structure

## Overview

```
pdf-to-audio/
├── README.md                           # Main documentation
├── requirements.txt                    # Python dependencies
├── .gitignore                         # Git ignore rules
│
├── Core Processing Pipeline
│   ├── extract.py                     # PDF text extraction
│   ├── clean.py                       # Text cleaning & formatting
│   ├── generate_audio_chunked.py      # Audio generation (batched)
│   ├── generate_audio.py              # Audio generation (single)
│   └── combine_audio.py               # Combine audio files
│
├── TTS Wrappers
│   ├── kokoro_audio_wrapper.py        # Kokoro TTS (NEW - Fast!)
│   └── higgs_audio_wrapper.py         # Higgs Audio (Legacy)
│
├── Configuration
│   ├── config.py                      # App configuration
│   └── logger_config.py               # Logging setup
│
├── docs/                              # Documentation
│   ├── KOKORO_VOICE_BLENDING_GUIDE.md          # Voice blending guide
│   ├── VOICE_CLONING_README.md                 # Voice cloning overview
│   ├── VOICE_CLONING_QUICK_START.md            # Quick start guide
│   ├── VOICE_CLONING_TTS_APPLE_SILICON_RESEARCH.md  # Research (16+ models)
│   ├── VOICE_CLONING_IMPLEMENTATION_PLAN.md    # Integration plan
│   ├── IMPLEMENTATION_COMPLETE.md              # Implementation summary
│   ├── MPS_OPTIMIZATION_GUIDE.md               # Apple Silicon guide
│   ├── MPS_QUICK_START.md                      # MPS quick start
│   ├── MPS_README.md                           # MPS documentation
│   └── RESEARCH_SUMMARY.md                     # Research summary
│
├── tests/                             # Test scripts
│   ├── test_mps.py                    # MPS functionality tests
│   └── test_single_chunk.py           # Single chunk tests
│
├── scripts/                           # Example scripts
│   └── MPS_CODE_EXAMPLES.py           # MPS code examples
│
├── Kokoro/                            # Kokoro TTS Model
│   ├── kokoro-v1_0.pth               # Model weights (312 MB, gitignored)
│   ├── models.py                      # Model architecture
│   ├── kokoro.py                      # Generation functions
│   ├── istftnet.py                    # Audio decoder
│   ├── plbert.py                      # BERT phoneme encoder
│   ├── config.json                    # Model config
│   ├── README.md                      # Kokoro documentation
│   └── voices/                        # Voice embeddings
│       ├── af.pt                      # Default (Bella+Sarah 50/50)
│       ├── af_bella.pt                # American - Bella
│       ├── af_sarah.pt                # American - Sarah
│       ├── af_sky.pt                  # American - Sky
│       ├── af_nicole.pt               # American - Nicole
│       ├── bf_emma.pt                 # British - Emma
│       ├── bf_isabella.pt             # British - Isabella
│       ├── am_*.pt                    # American male voices
│       ├── bm_*.pt                    # British male voices
│       ├── preset_soft_narrator.pt    # Preset: Soft narrator
│       ├── preset_energetic_narrator.pt  # Preset: Energetic
│       ├── preset_balanced_narrator.pt   # Preset: Balanced
│       └── preset_transatlantic.pt    # Preset: US/UK blend
│
├── higgs-audio/                       # Higgs Audio (Legacy, gitignored)
│   └── (model files and code)
│
└── extracted_pdf/                     # Generated files (gitignored)
    ├── <pdf_name>_full_text.txt      # Extracted text
    ├── kokoro_audio/                  # Kokoro-generated audio
    │   ├── <pdf_name>_chunks/        # Individual chunks
    │   └── <pdf_name>_full_text.wav  # Combined audio
    └── higgs_audio/                   # Higgs-generated audio (legacy)
```

## File Descriptions

### Core Scripts

| File | Purpose | Status |
|------|---------|--------|
| `extract.py` | Extract text from PDF using PyMuPDF | ✅ Production |
| `clean.py` | Clean and format extracted text | ✅ Production |
| `generate_audio_chunked.py` | Generate audio with chunking | ✅ Production |
| `generate_audio.py` | Generate audio (single file) | ⚠️ Legacy |
| `combine_audio.py` | Combine audio chunks | ✅ Production |

### TTS Wrappers

| File | Model | Speed | Quality | Status |
|------|-------|-------|---------|--------|
| `kokoro_audio_wrapper.py` | Kokoro-82M | 5-20x faster | Excellent | ✅ **Recommended** |
| `higgs_audio_wrapper.py` | Higgs Audio V2 | Baseline | Excellent | ⚠️ Legacy |

### Configuration

| File | Purpose |
|------|---------|
| `config.py` | Central configuration (chunk size, temperature, etc.) |
| `logger_config.py` | Logging setup (console + file) |

### Documentation Structure

```
docs/
├── Getting Started
│   ├── README.md (root)               # Main quick start
│   └── VOICE_CLONING_QUICK_START.md   # 15-min quick start
│
├── User Guides
│   ├── KOKORO_VOICE_BLENDING_GUIDE.md # Complete voice blending guide
│   └── VOICE_CLONING_README.md        # Voice cloning overview
│
├── Technical
│   ├── IMPLEMENTATION_COMPLETE.md     # Implementation details
│   ├── VOICE_CLONING_IMPLEMENTATION_PLAN.md  # Integration plans
│   └── VOICE_CLONING_TTS_APPLE_SILICON_RESEARCH.md  # Deep research
│
└── Apple Silicon
    ├── MPS_OPTIMIZATION_GUIDE.md      # Optimization guide
    ├── MPS_QUICK_START.md             # Quick start
    ├── MPS_README.md                  # Overview
    └── RESEARCH_SUMMARY.md            # Summary
```

## Generated Outputs

### During Processing

```
extracted_pdf/
└── <pdf_filename>/
    ├── <pdf_name>_full_text.txt              # Raw extracted text
    ├── <pdf_name>_cleaned.txt                # Cleaned text (optional)
    │
    └── kokoro_audio/                         # Kokoro output
        ├── <pdf_name>_chunks/
        │   ├── chunk_0000.wav
        │   ├── chunk_0001.wav
        │   └── ...
        └── <pdf_name>_full_text.wav          # Final combined audio
```

### Audio Output Details

| Format | Specifications |
|--------|---------------|
| Sample Rate | 24,000 Hz |
| Channels | Mono (1) |
| Bit Depth | 16-bit |
| Codec | PCM (WAV) |
| Quality | Lossless |

## Development Structure

### Tests
```
tests/
├── test_mps.py              # MPS backend tests (7 tests)
└── test_single_chunk.py     # Single chunk generation test
```

### Scripts
```
scripts/
└── MPS_CODE_EXAMPLES.py     # Example code for MPS usage
```

## Ignored Files (.gitignore)

### Generated Content
- `extracted_pdf/` - All extraction outputs
- `Kokoro/kokoro-v1_0.pth` - Model file (312 MB)
- `higgs-audio/` - Legacy model
- `*.wav`, `*.mp3`, `*.ogg` - Audio files

### Python
- `__pycache__/` - Python cache
- `*.pyc`, `*.pyo`, `*.pyd` - Compiled Python
- `.Python`, `*.so` - System files

### Development
- `.vscode/`, `.idea/` - IDE settings
- `*.swp`, `*~` - Editor temp files
- `.DS_Store`, `Thumbs.db` - OS files

### Logs
- `logs/` - Log directory
- `*.log` - Log files
- `/tmp/audio_gen.log` - Temp logs

## Model Sizes

| Model/Directory | Size | Notes |
|----------------|------|-------|
| `Kokoro/kokoro-v1_0.pth` | 312 MB | Gitignored, download from HF |
| `Kokoro/voices/*.pt` | ~512 KB each | Committed to repo |
| `higgs-audio/` | ~11.5 GB | Gitignored, optional |
| `extracted_pdf/` | Varies | Generated content |

## Installation Footprint

### Minimal (Kokoro only)
- Model: 312 MB
- Voices: ~5 MB (10 voices)
- Code: ~5 MB
- **Total: ~320 MB**

### Full (with Higgs)
- Kokoro: 320 MB
- Higgs: 11.5 GB
- **Total: ~12 GB**

## Quick Navigation

### For Users
1. Start: `README.md`
2. Voice Blending: `docs/KOKORO_VOICE_BLENDING_GUIDE.md`
3. Troubleshooting: Check docs/

### For Developers
1. Code: Root directory
2. Tests: `tests/`
3. Examples: `scripts/`
4. Technical Docs: `docs/`

### For Voice Cloning
1. Overview: `docs/VOICE_CLONING_README.md`
2. Quick Start: `docs/VOICE_CLONING_QUICK_START.md`
3. Research: `docs/VOICE_CLONING_TTS_APPLE_SILICON_RESEARCH.md`
4. Implementation: `docs/VOICE_CLONING_IMPLEMENTATION_PLAN.md`

---

**Last Updated:** October 31, 2025
**Version:** 1.0 with Kokoro voice blending
