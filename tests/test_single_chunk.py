#!/usr/bin/env python3
"""Test single chunk generation to verify the fix"""
import os
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'

from higgs_audio_wrapper import HiggsAudioWrapper
from logger_config import get_logger
import numpy as np
from scipy.io.wavfile import write

logger = get_logger(__name__)

def main():
    # Simple test text
    test_text = "Hello world. This is a test of the Higgs Audio text to speech system."

    logger.info("Initializing Higgs Audio...")
    higgs = HiggsAudioWrapper(device="mps")

    logger.info("Loading model...")
    if not higgs.load_model():
        logger.error("Failed to load model")
        return 1

    logger.info("Generating audio...")
    try:
        audio_data = higgs.generate_audio(test_text)
        logger.info(f"Generated audio shape: {audio_data.shape}, dtype: {audio_data.dtype}")

        # Normalize to int16
        max_val = np.max(np.abs(audio_data))
        if max_val > 0:
            audio_int16 = (audio_data / max_val * 32767).astype(np.int16)
        else:
            audio_int16 = audio_data.astype(np.int16)

        # Save test file
        output_file = "/tmp/test_higgs_output.wav"
        write(output_file, higgs.sample_rate, audio_int16)
        logger.info(f"✓ Audio generated successfully and saved to {output_file}")
        logger.info(f"  Duration: {len(audio_int16) / higgs.sample_rate:.2f} seconds")

        return 0

    except Exception as e:
        logger.error(f"✗ Failed to generate audio: {e}", exc_info=True)
        return 1

if __name__ == "__main__":
    exit(main())
