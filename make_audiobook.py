#!/usr/bin/env python3
"""
One command for a whole book: extract -> render every chapter -> join -> MP3.

    python make_audiobook.py extracted_pdf/MyBook
    python make_audiobook.py MyBook.epub --voice-profile thrilok --mp3

Every stage is resumable: chapters already rendered are skipped, and an
interrupted chapter resumes from its own chunk cache. Safe to re-run.
"""
import argparse
import subprocess
import sys
from pathlib import Path

from logger_config import setup_logging, get_logger

SUPPORTED_EXTS = {".pdf", ".epub"}
# Files that sit beside chapters in extracted dirs but are not narration.
DEFAULT_SKIP = ("characters.txt", "plot_outline.txt", "generation_log.txt")


def run(cmd: list, logger, dry_run: bool = False) -> int:
    logger.info("$ " + " ".join(str(c) for c in cmd))
    if dry_run:
        return 0
    return subprocess.call([str(c) for c in cmd])


def resolve_book(path: Path, logger, output_dir: str) -> Path:
    """Return the directory holding chapter .txt files, extracting if needed."""
    if path.is_file() and path.suffix.lower() in SUPPORTED_EXTS:
        logger.info(f"Extracting {path.name}...")
        if path.suffix.lower() == ".pdf":
            from extract import extract_book
        else:
            from extract_epub import extract_book
        out = extract_book(str(path), use_toc=True, extract_mode="chapters",
                           output_base_dir=output_dir)
        logger.info(f"Extracted to {out}")
        return Path(out)
    if path.is_dir():
        return path
    raise SystemExit(f"Not a book file or directory: {path}")


def main() -> int:
    setup_logging()
    logger = get_logger("make_audiobook")

    p = argparse.ArgumentParser(description="Render a whole book to one audiobook")
    p.add_argument("book", help="Book .pdf/.epub, or a directory of chapter .txt files")
    p.add_argument("--voice-profile", default="thrilok",
                   help="Profile from voices.json (default: thrilok)")
    p.add_argument("--model", default=None,
                   help="Override the profile's backend (qwen3/zonos/f5/kokoro/voxtral)")
    p.add_argument("--speed", type=float, default=None, help="Override playback speed")
    p.add_argument("--max-words", type=int, default=None, help="Words per chunk")
    p.add_argument("--audio-dir", default="audio", help="Output subdir (default: audio)")
    p.add_argument("--output-dir", default="extracted_pdf", help="Extraction target")
    p.add_argument("--skip", action="append", default=None,
                   help=f"Extra filename to skip (default: {', '.join(DEFAULT_SKIP)})")
    p.add_argument("--mp3", action="store_true", help="Also encode a 192 kbps MP3")
    p.add_argument("--mp3-name", default=None, help="MP3 path (default: <book>/<book>.mp3)")
    p.add_argument("--force", action="store_true", help="Re-render chapters that exist")
    p.add_argument("--dry-run", action="store_true", help="Print commands, change nothing")
    args = p.parse_args()

    book_arg = Path(args.book).expanduser()
    book_dir = resolve_book(book_arg, logger, args.output_dir)

    skip = list(DEFAULT_SKIP) + list(args.skip or [])
    chapters = sorted(f for f in book_dir.glob("*.txt") if f.name not in set(skip))
    if not chapters:
        logger.error(f"No chapter .txt files in {book_dir}")
        return 1

    total_words = sum(len(f.read_text(errors="ignore").split()) for f in chapters)
    logger.info(f"Book: {book_dir.name}")
    logger.info(f"Chapters: {len(chapters)} | words: {total_words:,} | "
                f"est. audio: {total_words / 155:.0f} min at 155 WPM")
    for f in chapters:
        logger.info(f"  - {f.name} ({len(f.read_text(errors='ignore').split()):,} words)")
    if skip:
        logger.info(f"Skipping: {', '.join(skip)}")

    gen = [sys.executable, "generate_audio.py", str(book_dir),
           "--voice-profile", args.voice_profile,
           "--audio-dir", args.audio_dir]
    for flag, value in (("--model", args.model), ("--speed", args.speed),
                        ("--max-words", args.max_words)):
        if value is not None:
            gen += [flag, str(value)]
    for name in skip:
        gen += ["--skip", name]
    if args.force:
        gen.append("--force")

    rc = run(gen, logger, args.dry_run)
    if rc != 0:
        logger.error(f"generate_audio.py exited {rc} — stopping before combine")
        return rc

    audio_dir = book_dir / args.audio_dir
    rc = run([sys.executable, "combine_audio.py", str(audio_dir)], logger, args.dry_run)
    if rc != 0:
        logger.error(f"combine_audio.py exited {rc}")
        return rc

    wav = audio_dir / "combined_audio.wav"
    if args.mp3:
        mp3 = Path(args.mp3_name) if args.mp3_name else book_dir / f"{book_dir.name}.mp3"
        rc = run(["ffmpeg", "-y", "-v", "error", "-i", str(wav),
                  "-codec:a", "libmp3lame", "-b:a", "192k",
                  "-metadata", f"title={book_dir.name}", str(mp3)], logger, args.dry_run)
        if rc != 0:
            logger.error(f"ffmpeg exited {rc}")
            return rc
        if not args.dry_run:
            logger.info(f"MP3: {mp3} ({mp3.stat().st_size / 2**20:.1f} MB)")

    logger.info("Done.")
    logger.info(f"  WAV: {wav}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
