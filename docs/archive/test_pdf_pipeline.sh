#!/bin/bash

# Set environment
export PHONEMIZER_ESPEAK_LIBRARY=/opt/homebrew/lib/libespeak-ng.dylib
export PHONEMIZER_ESPEAK_PATH=/opt/homebrew/bin/espeak-ng
export PYTORCH_ENABLE_MPS_FALLBACK=1
PYTHON=/Volumes/personal/conda_envs/audio/bin/python3

echo "═══════════════════════════════════════════════════════════"
echo "🧪 Testing Complete PDF to Audio Pipeline"
echo "═══════════════════════════════════════════════════════════"
echo

# Create a simple test PDF-like text file
mkdir -p extracted_pdf/test_document
cat > extracted_pdf/test_document/test_document_full_text.txt << 'TESTTEXT'
This is a comprehensive test of the PDF to audio conversion system.

The Kokoro text to speech engine is designed to be fast and efficient. It uses the StyleTTS2 architecture with only 82 million parameters.

This makes it much smaller than traditional TTS systems, while maintaining excellent voice quality.

The voice blending feature allows you to create custom voices by mixing existing voices with adjustable weights.
TESTTEXT

echo "✓ Created test text file"
echo

# Test PDF to audio conversion
echo "🎵 Converting text to audio with Kokoro..."
$PYTHON generate_audio_chunked.py \
  --input-dir ./extracted_pdf/test_document \
  --max-words 30 \
  2>&1 | grep -E "(INFO|✓|Error|Processing|Generated)" | head -20

echo
echo "═══════════════════════════════════════════════════════════"
echo "✅ Pipeline Test Results:"
echo "═══════════════════════════════════════════════════════════"

# Check if audio was generated
if [ -d "extracted_pdf/test_document/kokoro_audio" ]; then
    echo "✓ Output directory created"
    ls -lh extracted_pdf/test_document/kokoro_audio/*.wav 2>/dev/null | head -5
    
    # Check combined audio
    if [ -f "extracted_pdf/test_document/kokoro_audio/test_document_full_text.wav" ]; then
        SIZE=$(ls -lh extracted_pdf/test_document/kokoro_audio/test_document_full_text.wav | awk '{print $5}')
        echo "✓ Final audio file: $SIZE"
    fi
else
    echo "❌ Output directory not created"
fi

echo
