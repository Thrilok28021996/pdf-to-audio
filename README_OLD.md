# PDF to Audio Converter

A professional-grade Python application for converting PDF documents to natural-sounding audio files using the Higgs Audio V2 text-to-speech model.

## Features

- **PDF Text Extraction**: Intelligent extraction with table of contents support
- **Chapter-based Processing**: Automatic chapter detection and splitting
- **High-Quality TTS**: Natural-sounding audio using Higgs Audio V2
- **Chunked Processing**: Handles long texts by intelligent sentence-based chunking
- **GPU Acceleration**: Supports CUDA, MPS (Apple Silicon), and CPU
- **Robust Error Handling**: Comprehensive error recovery and logging
- **CLI Interface**: Full command-line support for all operations
- **Security**: Path traversal protection and input validation

## Requirements

- Python 3.8+
- PyTorch 2.0+
- **ffmpeg** (required for audio file combination)
- CUDA-capable GPU (optional, for acceleration)
- Apple Silicon Mac (optional, for MPS acceleration)

## Installation

1. **Clone the repository**:
```bash
git clone <repository-url>
cd pdf-to-audio
```

2. **Install ffmpeg** (required for combine_audio.py):
```bash
# macOS
brew install ffmpeg

# Ubuntu/Debian
sudo apt-get install ffmpeg

# Windows
# Download from https://ffmpeg.org/ and add to PATH
```

3. **Install Python dependencies**:
```bash
pip install -r requirements.txt
```

4. **Verify installation**:
```bash
python3 -c "import torch; print('PyTorch installed:', torch.__version__)"
ffmpeg -version
```

## Usage

### 1. Extract Text from PDF

Extract text from a PDF file with automatic chapter detection:

```bash
python clean.py /path/to/your/document.pdf
```

**Options**:
```bash
python clean.py /path/to/document.pdf \
  --use-toc               # Use table of contents (default: True)
  --extract-mode chapters # Mode: chapters, pages, or full
  --output-dir extracted_pdf  # Output directory
```

**Examples**:
```bash
# Extract with TOC-based chapters
python clean.py book.pdf

# Extract as single file
python clean.py book.pdf --extract-mode full

# Custom output directory
python clean.py book.pdf --output-dir my_output
```

### 2. Generate Audio (Simple)

For shorter texts or when you don't need chunking:

```bash
python generate_audio.py
```

**Options**:
```bash
python generate_audio.py \
  --input-dir ./extracted_pdf  # Input directory with text files
  --audio-dir higgs_audio      # Output directory name
  --voice-gender female        # Voice: male or female
  --device mps                 # Device: cpu, cuda, or mps
```

**Examples**:
```bash
# Use default settings
python generate_audio.py

# Male voice on CPU
python generate_audio.py --voice-gender male --device cpu

# Custom directories
python generate_audio.py --input-dir my_texts --audio-dir my_audio
```

### 3. Generate Audio (Chunked)

For longer texts, recommended for best results:

```bash
python generate_audio_chunked.py
```

**Options**:
```bash
python generate_audio_chunked.py \
  --input-dir ./extracted_pdf  # Input directory with text files
  --audio-dir higgs_audio      # Output directory name
  --voice-gender female        # Voice: male or female
  --device mps                 # Device: cpu, cuda, or mps
  --max-words 200              # Words per chunk (default: 200)
```

**Examples**:
```bash
# Use default settings
python generate_audio_chunked.py

# Smaller chunks for faster processing
python generate_audio_chunked.py --max-words 100

# GPU acceleration with male voice
python generate_audio_chunked.py --device cuda --voice-gender male
```

### 4. Combine Audio Files

Merge multiple audio files into a single file:

```bash
python combine_audio.py /path/to/audio/directory
```

**Options**:
```bash
python combine_audio.py /path/to/audio \
  -o output.wav          # Output file path
  -p "*.wav"            # File pattern to match
```

**Examples**:
```bash
# Combine all WAV files
python combine_audio.py ./extracted_pdf/higgs_audio

# Custom output file
python combine_audio.py ./audio -o combined_audiobook.wav

# Match specific pattern
python combine_audio.py ./audio -p "chapter*.wav"
```

## Complete Workflow Example

```bash
# 1. Extract text from PDF
python clean.py mybook.pdf --extract-mode chapters

# 2. Generate audio with chunking
python generate_audio_chunked.py \
  --input-dir extracted_pdf/mybook \
  --voice-gender female \
  --device mps

# 3. (Optional) Combine all chapters into one file
python combine_audio.py extracted_pdf/mybook/higgs_audio \
  -o mybook_complete.wav
```

## Configuration

Edit `config.py` to customize default settings:

```python
class AudioConfig:
    MAX_WORDS_PER_CHUNK = 200     # Words per chunk
    TEMPERATURE = 0.3              # TTS temperature
    MAX_NEW_TOKENS = 2048          # Max tokens per generation
    SILENCE_GAP_SECONDS = 0.3      # Silence between chunks
    DEFAULT_VOICE_GENDER = "female"

class PDFConfig:
    HEADER_THRESHOLD = 50          # Header exclusion threshold
    FOOTER_THRESHOLD = 50          # Footer exclusion threshold
    MAX_FILE_SIZE = 100 * 1024 * 1024  # 100 MB limit
```

## Directory Structure

```
pdf-to-audio/
├── clean.py                    # PDF extraction script
├── extract.py                  # PDF extraction logic
├── generate_audio.py           # Simple audio generation
├── generate_audio_chunked.py   # Chunked audio generation
├── combine_audio.py            # Audio file combiner
├── higgs_audio_wrapper.py      # TTS model wrapper
├── config.py                   # Configuration settings
├── logger_config.py            # Logging setup
├── requirements.txt            # Python dependencies
├── .gitignore                  # Git ignore rules
├── README.md                   # This file
├── extracted_pdf/              # Extracted text (created)
│   └── <book_name>/
│       ├── 01_chapter1.txt
│       ├── 02_chapter2.txt
│       └── higgs_audio/
│           ├── 01_chapter1.wav
│           └── 02_chapter2.wav
└── logs/                       # Application logs (created)
    └── pdf_to_audio.log
```

## Device Selection

The application automatically selects the best available device:

1. **MPS** (Apple Silicon Macs - M1, M2, M3, M4)
   - **Optimized for Apple Silicon** with automatic dtype selection
   - Uses float16 for MPS compatibility (auto-converted from bfloat16)
   - Automatic fallback to CPU for unsupported operations
   - Memory management optimized for unified architecture
   - **3-5x faster than CPU** on Apple Silicon
   - Best for M1 Pro/Max, M2 Pro/Max/Ultra, M3 Pro/Max

2. **CUDA** (NVIDIA GPUs)
   - Fastest on NVIDIA hardware
   - Uses bfloat16 for optimal performance
   - Requires CUDA toolkit
   - **1.5-3x faster than MPS**

3. **CPU** (Fallback)
   - Works on all systems
   - Most reliable for production
   - Slower but consistent results

**Check your device**:
```bash
python3 -c "import torch; print('MPS available:', torch.backends.mps.is_available())"
python3 -c "import torch; print('CUDA available:', torch.cuda.is_available())"
```

### MPS (Apple Silicon) Notes

The application includes specific optimizations for Apple Silicon:

- **Automatic dtype conversion**: bfloat16 → float16 for MPS compatibility
- **Fallback enabled**: Unsupported operations automatically use CPU
- **Memory management**: MPS cache clearing after processing
- **Audio tokenizer**: Runs on CPU for stability (known MPS limitation)
- **Best practices**: All MPS-specific workarounds are handled automatically

**Performance expectations on Apple Silicon:**
- M1/M2 Base: 3-4x faster than CPU
- M1/M2 Pro/Max: 4-5x faster than CPU
- M3 Pro/Max: 5-6x faster than CPU (improved Metal support)

**Known limitations:**
- Some transformer operations fall back to CPU (automatic, transparent)
- Audio decoding runs on CPU for reliability (already implemented)
- Slightly slower than CUDA but significantly faster than CPU

## Troubleshooting

### Import Errors

```bash
# Install missing packages
pip install -r requirements.txt

# Update packages
pip install --upgrade torch numpy scipy soundfile
```

### Memory Issues

For large PDFs or long generations:

```bash
# Reduce chunk size
python generate_audio_chunked.py --max-words 100

# Use CPU instead of GPU
python generate_audio_chunked.py --device cpu
```

### Audio Quality Issues

- **Choppy audio**: Increase `SILENCE_GAP_SECONDS` in `config.py`
- **Unnatural pauses**: Reduce `MAX_WORDS_PER_CHUNK` in `config.py`
- **Garbled speech**: Check text extraction quality in extracted .txt files

### Path Issues

```bash
# Use absolute paths
python clean.py /absolute/path/to/document.pdf

# Or navigate to directory first
cd /path/to/pdfs
python /path/to/clean.py document.pdf
```

## Performance Tips

1. **Use GPU acceleration** when available (MPS or CUDA)
2. **Process in batches** for multiple PDFs
3. **Adjust chunk size** based on available memory
4. **Monitor logs** in `logs/pdf_to_audio.log` for issues
5. **Skip existing files** - scripts automatically skip already processed files

## Security Features

- **Path Traversal Protection**: Validates all file paths
- **Input Validation**: Checks PDF file size and type
- **Sanitized Filenames**: Removes dangerous characters
- **Error Boundaries**: Isolated error handling per file

## Logging

Logs are automatically created in `logs/pdf_to_audio.log`:

```bash
# View logs in real-time
tail -f logs/pdf_to_audio.log

# Search for errors
grep "ERROR" logs/pdf_to_audio.log
```

## Advanced Usage

### Batch Processing

Process multiple PDFs:

```bash
for pdf in *.pdf; do
  python clean.py "$pdf"
  python generate_audio_chunked.py --input-dir "extracted_pdf/$(basename "$pdf" .pdf)"
done
```

### Custom Voice Configuration

Modify `higgs_audio_wrapper.py` to add custom voices or adjust TTS parameters.

### Integration

Import as a library:

```python
from extract import extract_book
from generate_audio_chunked import main as generate_audio

# Extract PDF
output_dir = extract_book('book.pdf')

# Generate audio
generate_audio(input_dir=output_dir, device='mps')
```

## Known Limitations

- **PDF Quality**: Extraction quality depends on source PDF
- **Scanned PDFs**: OCR not included, use external tools first
- **Languages**: Currently optimized for English
- **File Size**: Limited to 100MB PDFs by default (configurable)

## Contributing

Contributions welcome! Areas for improvement:

- Add OCR support for scanned PDFs
- Multi-language support
- Web interface
- Batch processing GUI
- Additional TTS engines
- Unit tests

## License

This project is provided as-is for educational and personal use.

## Support

For issues, questions, or contributions:

1. Check the troubleshooting section
2. Review logs in `logs/pdf_to_audio.log`
3. Open an issue with:
   - Error message
   - Command used
   - Python version
   - Operating system

## Changelog

### Version 2.0 (Current)
- Added comprehensive CLI support
- Implemented security fixes
- Added proper error handling
- Optimized memory usage
- Added type hints and documentation
- Implemented logging system
- Added configuration management

### Version 1.0
- Initial release
- Basic PDF extraction
- Simple audio generation

---

**Made with dedication for audiobook enthusiasts**
