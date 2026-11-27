#!/usr/bin/env python3
"""
Karaoke-style audiobook video generator using PIL for subtitle rendering.
Usage: python make_karaoke_video.py <chapter_wav> [output_mp4]
"""

import sys
import os
import subprocess
from PIL import Image, ImageDraw, ImageFont

# ── Configuration ──────────────────────────────────────────────
FPS = 15
WIDTH = 1920
HEIGHT = 1080
FONT_SIZE = 52
MARGIN_BOTTOM = 120
BG_TOP = (10, 10, 26)
BG_BOTTOM = (26, 26, 46)
HIGHLIGHT_COLOR = (0, 255, 255)  # Cyan
TEXT_COLOR = (255, 255, 255)     # White
OUTLINE_COLOR = (0, 0, 0)
MAX_WORDS_PER_LINE = 8
MAX_LINE_DURATION = 4.0


def transcribe_with_timestamps(wav_path: str) -> list[dict]:
    """Transcribe audio using faster-whisper, return word-level timestamps."""
    from faster_whisper import WhisperModel

    print("Loading Whisper model (base)...")
    model = WhisperModel("base", device="cpu", compute_type="int8")

    print("Transcribing...")
    segments, info = model.transcribe(
        wav_path,
        word_timestamps=True,
        vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=500),
    )

    words = []
    for segment in segments:
        if segment.words:
            for word in segment.words:
                words.append({
                    "word": word.word.strip(),
                    "start": word.start,
                    "end": word.end,
                })

    print(f"  → {len(words)} words transcribed")
    return words


def group_words_into_lines(words: list[dict]) -> list[dict]:
    """Group words into subtitle lines."""
    lines = []
    i = 0
    while i < len(words):
        line_words = [words[i]]
        line_start = words[i]["start"]
        line_end = words[i]["end"]
        j = i + 1

        while j < len(words):
            w = words[j]
            if len(line_words) >= MAX_WORDS_PER_LINE:
                break
            if w["end"] - line_start > MAX_LINE_DURATION and len(line_words) >= 3:
                break
            if line_words[-1]["word"].endswith((".", "!", "?", ",")):
                if len(line_words) >= 3:
                    break
            line_words.append(w)
            line_end = w["end"]
            j += 1

        lines.append({
            "words": line_words,
            "start": line_start,
            "end": line_end,
        })
        i = j

    return lines


def get_font(size: int) -> ImageFont.FreeTypeFont:
    """Load a nice font, fallback to default."""
    font_paths = [
        "/System/Library/Fonts/Inter.ttc",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/SFNSText.ttf",
        "/Library/Fonts/Arial.ttf",
    ]
    for fp in font_paths:
        if os.path.exists(fp):
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                continue
    return ImageFont.load_default()


def render_karaoke_frame(
    draw: ImageDraw.ImageDraw,
    font: ImageFont.FreeTypeFont,
    lines: list[dict],
    current_time: float,
):
    """Render karaoke subtitles on a single frame."""
    # Find the active line
    active_line = None
    for line in lines:
        if line["start"] - 0.1 <= current_time <= line["end"] + 0.3:
            active_line = line
            break

    if active_line is None:
        return

    # Calculate text layout
    words = active_line["words"]
    word_widths = []
    total_width = 0
    for w in words:
        bbox = draw.textbbox((0, 0), w["word"], font=font)
        ww = bbox[2] - bbox[0]
        word_widths.append(ww)
        total_width += ww
    total_width += 8 * (len(words) - 1)  # spacing between words

    # Center the line
    x = (WIDTH - total_width) // 2
    y = HEIGHT - MARGIN_BOTTOM - FONT_SIZE

    # Draw each word
    for idx, (w, ww) in enumerate(zip(words, word_widths)):
        is_current = w["start"] <= current_time <= w["end"]
        is_past = current_time > w["end"]

        if is_current:
            color = HIGHLIGHT_COLOR
        else:
            color = TEXT_COLOR

        # Draw word with outline for readability
        for dx in (-2, -1, 0, 1, 2):
            for dy in (-2, -1, 0, 1, 2):
                if dx != 0 or dy != 0:
                    draw.text((x + dx, y + dy), w["word"], font=font, fill=OUTLINE_COLOR)
        draw.text((x, y), w["word"], font=font, fill=color)

        x += ww + 8


def create_background() -> Image.Image:
    """Create a dark gradient background."""
    img = Image.new("RGB", (WIDTH, HEIGHT))
    draw = ImageDraw.Draw(img)
    for y in range(HEIGHT):
        ratio = y / HEIGHT
        r = int(BG_TOP[0] + (BG_BOTTOM[0] - BG_TOP[0]) * ratio)
        g = int(BG_TOP[1] + (BG_BOTTOM[1] - BG_TOP[1]) * ratio)
        b = int(BG_TOP[2] + (BG_BOTTOM[2] - BG_TOP[2]) * ratio)
        draw.line([(0, y), (WIDTH, y)], fill=(r, g, b))
    return img


def render_video(wav_path: str, output_path: str):
    """Render the full karaoke video."""
    # Step 1: Transcribe
    words = transcribe_with_timestamps(wav_path)
    lines = group_words_into_lines(words)
    print(f"  → {len(lines)} subtitle lines")

    # Step 2: Get audio duration
    result = subprocess.run(
        ["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
         "-of", "csv=p=0", wav_path],
        capture_output=True, text=True, check=True
    )
    duration = float(result.stdout.strip())
    total_frames = int(duration * FPS)
    print(f"  → Duration: {duration:.1f}s, {total_frames} frames")

    # Step 3: Setup
    font = get_font(FONT_SIZE)
    bg = create_background()

    # Step 4: Render frames and pipe to FFmpeg
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{WIDTH}x{HEIGHT}",
        "-r", str(FPS),
        "-i", "-",
        "-i", wav_path,
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "23",
        "-c:a", "aac",
        "-b:a", "128k",
        "-shortest",
        "-pix_fmt", "yuv420p",
        output_path,
    ]

    print("Rendering frames...")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    for frame_idx in range(total_frames):
        current_time = frame_idx / FPS

        # Copy background and draw subtitles
        frame = bg.copy()
        draw = ImageDraw.Draw(frame)
        render_karaoke_frame(draw, font, lines, current_time)

        # Write frame to FFmpeg
        proc.stdin.write(frame.tobytes())

        if frame_idx % 100 == 0:
            progress = frame_idx / total_frames * 100
            print(f"  → {progress:.1f}% ({frame_idx}/{total_frames})", end="\r")

    proc.stdin.close()
    stderr = proc.stderr.read().decode()
    proc.wait()

    if proc.returncode != 0:
        print("\nFFmpeg stderr:", stderr[-2000:])
        raise RuntimeError("FFmpeg failed")

    print(f"\n  → Video saved: {output_path}")


def main():
    if len(sys.argv) < 2:
        print("Usage: python make_karaoke_video.py <chapter_wav> [output_mp4]")
        sys.exit(1)

    wav_path = sys.argv[1]
    output_mp4 = sys.argv[2] if len(sys.argv) > 2 else wav_path.replace(".wav", "_karaoke.mp4")

    if not os.path.exists(wav_path):
        print(f"Error: {wav_path} not found")
        sys.exit(1)

    render_video(wav_path, output_mp4)
    print(f"\n✅ Done! Output: {output_mp4}")


if __name__ == "__main__":
    main()
