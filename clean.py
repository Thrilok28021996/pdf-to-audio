"""
PDF / EPUB extraction CLI.

Dispatches based on file extension:
  .pdf  → extract.extract_book
  .epub → extract_epub.extract_book
"""
import argparse
import sys
from pathlib import Path
from typing import Optional

from logger_config import setup_logging, get_logger


SUPPORTED_EXTS = {".pdf", ".epub"}


def main(book_path: Optional[str] = None) -> int:
    """Extract and clean text from a PDF or EPUB file."""
    setup_logging()
    logger = get_logger(__name__)

    if book_path is None:
        parser = argparse.ArgumentParser(
            description="Extract and clean text from PDF or EPUB files"
        )
        parser.add_argument("book_path", type=str,
                            help="Path to .pdf or .epub file")
        parser.add_argument("--no-toc", action="store_false", dest="use_toc",
                            help="Disable table of contents extraction")
        parser.add_argument("--extract-mode", type=str, default="chapters",
                            choices=["chapters", "whole"],
                            help="Extraction mode (default: chapters)")
        parser.add_argument("--output-dir", type=str, default="extracted_pdf",
                            help="Output directory (default: extracted_pdf)")

        args = parser.parse_args()
        book_path = args.book_path
        use_toc = args.use_toc
        extract_mode = args.extract_mode
        output_dir = args.output_dir
    else:
        use_toc = True
        extract_mode = "chapters"
        output_dir = "extracted_pdf"

    book_file = Path(book_path)
    if not book_file.is_file():
        logger.error(f"File not found: {book_path}")
        return 1

    ext = book_file.suffix.lower()
    if ext not in SUPPORTED_EXTS:
        logger.error(f"Unsupported format: {ext} (expected .pdf or .epub)")
        return 1

    # Dispatch
    if ext == ".pdf":
        from extract import extract_book
    else:
        from extract_epub import extract_book

    try:
        logger.info(f"Extracting: {book_path}")
        output_path = extract_book(
            str(book_file),
            use_toc=use_toc,
            extract_mode=extract_mode,
            output_base_dir=output_dir,
        )
        logger.info(f"Done. Output: {output_path}")
        return 0
    except Exception as e:
        logger.error(f"Extraction failed: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
