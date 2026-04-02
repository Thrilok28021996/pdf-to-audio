#!/bin/bash

# Set environment variables
export PHONEMIZER_ESPEAK_LIBRARY=/opt/homebrew/lib/libespeak-ng.dylib
export PHONEMIZER_ESPEAK_PATH=/opt/homebrew/bin/espeak-ng
export PYTORCH_ENABLE_MPS_FALLBACK=1

# Use conda python
PYTHON=/Volumes/personal/conda_envs/audio/bin/python3

echo "═══════════════════════════════════════════════════════════"
echo "🧪 Testing Kokoro Voice Blending System"
echo "═══════════════════════════════════════════════════════════"
echo

# Test 1: List voices
echo "📋 Test 1: Listing available voices..."
$PYTHON kokoro_audio_wrapper.py --list-voices
echo

# Test 2: Generate with standard voice
echo "🎤 Test 2: Generating audio with standard voice (af_bella)..."
$PYTHON kokoro_audio_wrapper.py \
  --text "This is a test of the Kokoro text to speech system." \
  --voice af_bella \
  --output /tmp/test_bella.wav
echo

# Test 3: Generate with custom blend
echo "🎭 Test 3: Creating custom voice blend (70% Bella, 30% Sarah)..."
$PYTHON kokoro_audio_wrapper.py \
  --blend "af_bella.pt:0.7,af_sarah.pt:0.3" \
  --text "This is a custom blended voice combining Bella and Sarah." \
  --output /tmp/test_blend.wav
echo

# Test 4: Generate with preset
echo "🎵 Test 4: Using preset voice (soft narrator)..."
$PYTHON kokoro_audio_wrapper.py \
  --text "This is the soft narrator preset, perfect for audiobooks." \
  --voice preset_soft_narrator \
  --output /tmp/test_preset.wav
echo

# Verify outputs
echo "═══════════════════════════════════════════════════════════"
echo "✅ Test Results:"
echo "═══════════════════════════════════════════════════════════"
ls -lh /tmp/test_*.wav 2>/dev/null || echo "❌ No audio files generated"
echo
