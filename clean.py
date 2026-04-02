"""
PDF extraction script with CLI support.
"""
import argparse
import sys
from pathlib import Path
from typing import Optional

from extract import extract_book
from logger_config import setup_logging, get_logger


def main(pdf_path: Optional[str] = None) -> int:
    """
    Extract and clean text from a PDF file.

    Args:
        pdf_path: Path to the PDF file to process

    Returns:
        Exit code (0 for success, 1 for failure)
    """
    # Set up logging
    setup_logging()
    logger = get_logger(__name__)

    # Parse command line arguments if pdf_path not provided
    if pdf_path is None:
        parser = argparse.ArgumentParser(
            description='Extract and clean text from PDF files'
        )
        parser.add_argument(
            'pdf_path',
            type=str,
            help='Path to the PDF file to process'
        )
        parser.add_argument(
            '--no-toc',
            action='store_false',
            dest='use_toc',
            help='Disable table of contents extraction'
        )
        parser.add_argument(
            '--extract-mode',
            type=str,
            default='chapters',
            choices=['chapters', 'pages', 'full'],
            help='Extraction mode (default: chapters)'
        )
        parser.add_argument(
            '--output-dir',
            type=str,
            default='extracted_pdf',
            help='Output directory for extracted text (default: extracted_pdf)'
        )

        args = parser.parse_args()
        pdf_path = args.pdf_path
        use_toc = args.use_toc
        extract_mode = args.extract_mode
        output_dir = args.output_dir
    else:
        use_toc = True
        extract_mode = 'chapters'
        output_dir = 'extracted_pdf'

    # Validate PDF path
    pdf_file = Path(pdf_path)
    if not pdf_file.exists():
        logger.error(f"PDF file not found: {pdf_path}")
        return 1

    if not pdf_file.is_file():
        logger.error(f"Path is not a file: {pdf_path}")
        return 1

    if pdf_file.suffix.lower() != '.pdf':
        logger.error(f"File is not a PDF: {pdf_path}")
        return 1

    try:
        logger.info(f"Extracting text from: {pdf_path}")

        # Extract and clean the text
        output_path = extract_book(
            pdf_path=str(pdf_path),
            use_toc=use_toc,
            extract_mode=extract_mode,
            output_base_dir=output_dir
        )

        logger.info(f"Extraction completed successfully!")
        logger.info(f"Output saved to: {output_path}")
        return 0

    except Exception as e:
        logger.error(f"Failed to extract PDF: {e}", exc_info=True)
        return 1


if __name__ == '__main__':
    sys.exit(main())
