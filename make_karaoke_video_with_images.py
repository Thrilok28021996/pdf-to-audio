#!/usr/bin/env python3
"""
Karaoke-style audiobook video generator with subtitle-driven scene images.
Usage: python make_karaoke_video_with_images.py <chapter_wav> <chapter_txt> [output_mp4]

Scene timing is driven by word-level timestamps from faster-whisper.
Image prompts are generated from the actual text content of each scene,
extracting descriptive sentences, characters, locations, and mood directly.
"""

import sys
import os
import json
import time
import base64
import subprocess
import urllib.request
from PIL import Image, ImageDraw, ImageFont

# ── Configuration ──────────────────────────────────────────────
FPS = 15
WIDTH = 1920
HEIGHT = 1080
FONT_SIZE = 52
MARGIN_BOTTOM = 120
HIGHLIGHT_COLOR = (0, 255, 255)  # Cyan
TEXT_COLOR = (255, 255, 255)     # White
OUTLINE_COLOR = (0, 0, 0)
MAX_WORDS_PER_LINE = 8
MAX_LINE_DURATION = 4.0
CROSSFADE_FRAMES = int(1.5 * FPS)  # 1.5 second crossfade
DRAW_THINGS_URL = "http://127.0.0.1:7860"
FLUX_STEPS = 4
SCENE_IMAGE_WIDTH = 832
SCENE_IMAGE_HEIGHT = 448
TARGET_SCENES = 12


# ── Step 1: Transcription (done first for timing) ─────────────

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


# ── Step 2: Subtitle-Driven Scene Detection ───────────────────

def split_into_scenes(words: list[dict], text: str, target_scenes: int = TARGET_SCENES) -> list[dict]:
    """
    Split into scenes based on word timestamps.
    Each scene's time range comes from the actual audio, not fixed intervals.
    """
    paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
    total_words = len(words)

    # Build a map from word index to paragraph index
    # We'll match words to paragraphs by text similarity
    word_idx = 0
    para_ranges = []  # (start_word_idx, end_word_idx) for each paragraph

    for para in paragraphs:
        para_words = para.split()
        para_word_count = len(para_words)
        start_idx = word_idx
        end_idx = min(word_idx + para_word_count - 1, total_words - 1)
        para_ranges.append((start_idx, end_idx))
        word_idx = end_idx + 1

    # Now group paragraphs into target_scenes chunks
    total_paras = len(paragraphs)
    scenes = []

    if total_paras <= target_scenes:
        for i, (start_idx, end_idx) in enumerate(para_ranges):
            scene_words = words[start_idx:end_idx + 1]
            if scene_words:
                scenes.append({
                    "text": paragraphs[i],
                    "start_time": scene_words[0]["start"],
                    "end_time": scene_words[-1]["end"],
                    "start_word_idx": start_idx,
                    "end_word_idx": end_idx,
                })
    else:
        chunk_size = total_paras / target_scenes
        for i in range(target_scenes):
            para_start = int(i * chunk_size)
            para_end = int((i + 1) * chunk_size) if i < target_scenes - 1 else total_paras

            word_start = para_ranges[para_start][0]
            word_end = para_ranges[para_end - 1][1]

            scene_words = words[word_start:word_end + 1]
            scene_text = "\n\n".join(paragraphs[para_start:para_end])

            if scene_words:
                scenes.append({
                    "text": scene_text,
                    "start_time": scene_words[0]["start"],
                    "end_time": scene_words[-1]["end"],
                    "start_word_idx": word_start,
                    "end_word_idx": word_end,
                })

    print(f"  → {len(scenes)} scenes detected")
    for i, s in enumerate(scenes):
        duration = s["end_time"] - s["start_time"]
        print(f"    Scene {i+1}: {s['start_time']:.1f}s → {s['end_time']:.1f}s ({duration:.1f}s)")

    return scenes


def generate_image_prompt(scene: dict, scene_idx: int) -> str:
    """
    Build the image prompt directly from the scene's actual text content.
    The descriptive sentences from the text are used nearly verbatim so each
    image reflects what the narration actually says, not keyword templates.
    """
    import re

    text = scene["text"].replace("\n", " ").strip()
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if s.strip()]

    # Score sentences for how visual they are (concrete imagery, not dialogue)
    visual_cues = [
        'saw', 'light', 'dark', 'glow', 'shadow', 'stone', 'wall', 'door',
        'fire', 'alley', 'street', 'face', 'hand', 'eyes', 'hair', 'coat',
        'river', 'rain', 'fog', 'mist', 'iron', 'wood', 'brick', 'lamp',
        'window', 'room', 'figure', 'figures', 'shape', 'silhouette',
        'cold', 'warm', 'bright', 'dim', 'narrow', 'tall', 'old', 'ancient',
        'carved', 'worn', 'soot', 'cobble', 'lintel', 'timber', 'smoke',
    ]
    dialogue_markers = ['said', 'asked', 'replied', 'answered', 'spoke', '"']

    def score(s):
        sl = s.lower()
        sc = sum(1 for c in visual_cues if c in sl)
        sc -= sum(1 for d in dialogue_markers if d in sl) * 0.5
        wl = len(s.split())
        if 8 <= wl <= 30:
            sc += 2
        return sc

    ranked = sorted(sentences, key=score, reverse=True)

    # Take the top visual sentences up to ~350 chars (prompt budget)
    chosen = []
    total = 0
    for s in ranked:
        if score(s) <= 0:
            break
        if total + len(s) > 350:
            break
        chosen.append(s)
        total += len(s) + 1
        if len(chosen) >= 3:
            break

    if not chosen:
        chosen = sentences[:2]

    prompt_core = " ".join(chosen)
    style = "cinematic lighting, detailed book illustration, atmospheric, dark moody palette, 16:9 composition"

    return f"{prompt_core}, {style}"


# ── Step 3: Image Generation ───────────────────────────────────

def generate_image(prompt: str, output_path: str, seed: int = None) -> bool:
    """Generate an image using Draw Things API."""
    payload = {
        "prompt": prompt,
        "width": SCENE_IMAGE_WIDTH,
        "height": SCENE_IMAGE_HEIGHT,
        "steps": FLUX_STEPS,
        "batch_size": 1,
    }
    if seed is not None:
        payload["seed"] = seed

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{DRAW_THINGS_URL}/sdapi/v1/txt2img",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        resp = urllib.request.urlopen(req, timeout=300)
        result = json.loads(resp.read())
        images = result.get("images", [])
        if not images:
            print(f"    ⚠ No images returned")
            return False

        img_data = base64.b64decode(images[0])
        with open(output_path, "wb") as f:
            f.write(img_data)
        return True
    except Exception as e:
        print(f"    ⚠ Generation failed: {e}")
        return False


def generate_scene_images(scenes: list[dict], output_dir: str) -> list[str]:
    """Generate images for all scenes."""
    os.makedirs(output_dir, exist_ok=True)
    image_paths = []

    for i, scene in enumerate(scenes):
        output_path = os.path.join(output_dir, f"scene_{i:03d}.png")
        image_paths.append(output_path)

        if os.path.exists(output_path):
            print(f"  Scene {i+1}/{len(scenes)}: already exists, skipping")
            continue

        prompt = generate_image_prompt(scene, i)
        print(f"  Scene {i+1}/{len(scenes)}: generating...")
        print(f"    Time: {scene['start_time']:.1f}s → {scene['end_time']:.1f}s")
        print(f"    Prompt: {prompt[:100]}...")

        success = generate_image(prompt, output_path, seed=42 + i)
        if success:
            print(f"    ✓ Saved: {output_path}")
        else:
            print(f"    ✗ Failed, will use gradient background")

        time.sleep(1)

    return image_paths


# ── Step 4: Subtitle Line Grouping ────────────────────────────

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


# ── Step 5: Video Rendering ────────────────────────────────────

def get_font(size: int):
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


def create_gradient_background() -> Image.Image:
    """Create a dark gradient background."""
    img = Image.new("RGB", (WIDTH, HEIGHT))
    draw = ImageDraw.Draw(img)
    bg_top = (10, 10, 26)
    bg_bottom = (26, 26, 46)
    for y in range(HEIGHT):
        ratio = y / HEIGHT
        r = int(bg_top[0] + (bg_bottom[0] - bg_top[0]) * ratio)
        g = int(bg_top[1] + (bg_bottom[1] - bg_top[1]) * ratio)
        b = int(bg_top[2] + (bg_bottom[2] - bg_top[2]) * ratio)
        draw.line([(0, y), (WIDTH, y)], fill=(r, g, b))
    return img


def load_scene_image(path: str):
    """Load and resize a scene image to fill the video frame."""
    if not os.path.exists(path):
        return None
    try:
        img = Image.open(path).convert("RGB")
        img_ratio = img.width / img.height
        target_ratio = WIDTH / HEIGHT

        if img_ratio > target_ratio:
            new_height = HEIGHT
            new_width = int(HEIGHT * img_ratio)
        else:
            new_width = WIDTH
            new_height = int(WIDTH / img_ratio)

        img = img.resize((new_width, new_height), Image.LANCZOS)

        left = (new_width - WIDTH) // 2
        top = (new_height - HEIGHT) // 2
        img = img.crop((left, top, left + WIDTH, top + HEIGHT))

        # Slight darkening for subtitle readability
        overlay = Image.new("RGB", (WIDTH, HEIGHT), (0, 0, 0))
        img = Image.blend(img, overlay, 0.25)

        return img
    except Exception as e:
        print(f"    ⚠ Failed to load image {path}: {e}")
        return None


def crossfade_images(img1: Image.Image, img2: Image.Image, progress: float) -> Image.Image:
    """Crossfade between two images. progress 0→1."""
    return Image.blend(img1, img2, progress)


def render_karaoke_frame(draw, font, lines, current_time):
    """Render karaoke subtitles on a single frame."""
    active_line = None
    for line in lines:
        if line["start"] - 0.1 <= current_time <= line["end"] + 0.3:
            active_line = line
            break

    if active_line is None:
        return

    words = active_line["words"]
    word_widths = []
    total_width = 0
    for w in words:
        bbox = draw.textbbox((0, 0), w["word"], font=font)
        ww = bbox[2] - bbox[0]
        word_widths.append(ww)
        total_width += ww
    total_width += 8 * (len(words) - 1)

    x = (WIDTH - total_width) // 2
    y = HEIGHT - MARGIN_BOTTOM - FONT_SIZE

    for idx, (w, ww) in enumerate(zip(words, word_widths)):
        is_current = w["start"] <= current_time <= w["end"]

        if is_current:
            color = HIGHLIGHT_COLOR
        else:
            color = TEXT_COLOR

        # Draw outline
        for dx in (-2, -1, 0, 1, 2):
            for dy in (-2, -1, 0, 1, 2):
                if dx != 0 or dy != 0:
                    draw.text((x + dx, y + dy), w["word"], font=font, fill=OUTLINE_COLOR)
        draw.text((x, y), w["word"], font=font, fill=color)

        x += ww + 8


def render_video(wav_path: str, output_path: str, scenes: list[dict], image_paths: list[str], words: list[dict]):
    """Render the full karaoke video with subtitle-driven scene timing."""
    # Step 1: Group words into subtitle lines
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

    # Step 3: Load scene images
    print("Loading scene images...")
    scene_images = []
    gradient_bg = create_gradient_background()

    for i, path in enumerate(image_paths):
        img = load_scene_image(path)
        if img is not None:
            scene_images.append(img)
            print(f"  Scene {i+1}: loaded {os.path.basename(path)}")
        else:
            scene_images.append(gradient_bg.copy())
            print(f"  Scene {i+1}: using gradient (no image)")

    # Step 4: Calculate scene boundaries in frames (subtitle-driven)
    scene_boundaries = []
    for scene in scenes:
        start_frame = int(scene["start_time"] * FPS)
        scene_boundaries.append(start_frame)
    scene_boundaries.append(total_frames)

    print("Scene boundaries (subtitle-driven):")
    for i, scene in enumerate(scenes):
        start_f = scene_boundaries[i]
        end_f = scene_boundaries[i + 1] if i + 1 < len(scene_boundaries) else total_frames
        duration_s = (end_f - start_f) / FPS
        print(f"  Scene {i+1}: frame {start_f} → {end_f} ({duration_s:.1f}s)")

    # Step 5: Setup rendering
    font = get_font(FONT_SIZE)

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

        # Determine which scene(s) we're in based on subtitle-driven boundaries
        current_scene = 0
        for i in range(len(scenes)):
            if frame_idx >= scene_boundaries[i]:
                current_scene = i

        # Check if we're in a crossfade zone
        next_scene_start = scene_boundaries[current_scene + 1] if current_scene + 1 < len(scene_boundaries) else total_frames
        frames_until_next = next_scene_start - frame_idx

        if frames_until_next <= CROSSFADE_FRAMES and current_scene + 1 < len(scenes):
            # In crossfade zone
            fade_progress = 1.0 - (frames_until_next / CROSSFADE_FRAMES)
            frame = crossfade_images(scene_images[current_scene], scene_images[current_scene + 1], fade_progress)
        else:
            frame = scene_images[current_scene].copy()

        # Draw karaoke subtitles
        draw = ImageDraw.Draw(frame)
        render_karaoke_frame(draw, font, lines, current_time)

        # Write frame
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


# ── Main ───────────────────────────────────────────────────────

def main():
    if len(sys.argv) < 3:
        print("Usage: python make_karaoke_video_with_images.py <chapter_wav> <chapter_txt> [output_mp4]")
        sys.exit(1)

    wav_path = sys.argv[1]
    txt_path = sys.argv[2]
    output_mp4 = sys.argv[3] if len(sys.argv) > 3 else wav_path.replace(".wav", "_karaoke.mp4")

    if not os.path.exists(wav_path):
        print(f"Error: {wav_path} not found")
        sys.exit(1)
    if not os.path.exists(txt_path):
        print(f"Error: {txt_path} not found")
        sys.exit(1)

    # Read text
    with open(txt_path, "r", encoding="utf-8") as f:
        text = f.read()

    # Step 1: Transcribe FIRST (needed for subtitle-driven timing)
    print("Step 1: Transcribing audio...")
    words = transcribe_with_timestamps(wav_path)

    # Step 2: Split into scenes based on actual timestamps
    print("\nStep 2: Detecting scenes from subtitles...")
    scenes = split_into_scenes(words, text, target_scenes=TARGET_SCENES)

    # Step 3: Generate images based on scene content
    print("\nStep 3: Generating scene images...")
    image_dir = os.path.join(os.path.dirname(output_mp4), "scene_images_v2")
    image_paths = generate_scene_images(scenes, image_dir)

    # Step 4: Render video with subtitle-driven timing
    print("\nStep 4: Rendering video...")
    render_video(wav_path, output_mp4, scenes, image_paths, words)

    print(f"\n✅ Done! Output: {output_mp4}")


if __name__ == "__main__":
    main()
