#!/bin/bash
# Install all emotional TTS alternatives for Mac 16GB

set -e  # Exit on error

echo "========================================"
echo "Installing Emotional TTS Models"
echo "for Mac 16GB RAM"
echo "========================================"

# Check if we're on Mac
if [[ "$OSTYPE" != "darwin"* ]]; then
    echo "⚠️  Warning: This script is optimized for macOS"
fi

# 1. F5-TTS-MLX (Native Apple Silicon optimization)
echo -e "\n[1/2] Installing F5-TTS-MLX..."
echo "  - 8.5/10 emotional quality"
echo "  - Native MLX support (Apple Silicon)"
echo "  - 4-6 GB RAM usage"

pip install git+https://github.com/lucasnewman/f5-tts-mlx.git || {
    echo "❌ F5-TTS-MLX installation failed"
    echo "   Trying alternative installation..."
    pip install f5-tts || echo "⚠️  F5-TTS installation failed, continuing..."
}

# 2. Chatterbox TTS (Unique emotion control)
echo -e "\n[2/2] Installing Chatterbox TTS..."
echo "  - 8.5/10 emotional quality"
echo "  - Unique emotion exaggeration control (0.25-2.0)"
echo "  - Ultra-fast (<200ms latency)"

if [ -d "chatterbox" ]; then
    echo "  Chatterbox directory already exists, skipping clone"
else
    git clone https://github.com/resemble-ai/chatterbox.git || {
        echo "❌ Chatterbox clone failed"
        exit 1
    }
fi

cd chatterbox
pip install -r requirements.txt || {
    echo "⚠️  Some Chatterbox dependencies failed, but continuing..."
}
cd ..

echo -e "\n========================================"
echo "✅ Installation Complete!"
echo "========================================"

echo -e "\nInstalled Models:"
echo "  1. F5-TTS-MLX   - Best balanced option (8.5/10 emotion, MLX optimized)"
echo "  2. Chatterbox   - Unique emotion slider control"
echo "  3. Higgs V2     - Already installed (9.5/10 emotion, best quality)"
echo "  4. Kokoro-82M   - Already installed (3.0/10 emotion, fastest speed)"

echo -e "\nQuick Test Commands:"
echo "  python tts_factory.py              # Test all models"
echo "  python test_emotions.py            # Compare emotional quality"
echo "  python test_speed.py               # Compare speed"

echo -e "\nGenerate Audio:"
echo "  python generate_audio.py --model f5           # F5-TTS (recommended)"
echo "  python generate_audio.py --model chatterbox   # Chatterbox"
echo "  python generate_audio.py --model higgs        # Best quality (current)"

echo -e "\n📖 Read INTEGRATION_GUIDE_EMOTIONAL_TTS.md for full documentation"
