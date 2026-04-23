"""
PDF text extraction module with TOC support.
"""
import os
from typing import Callable, List, Optional, Tuple

import re

import fitz

from config import PDFConfig
from logger_config import get_logger

logger = get_logger(__name__)


# Pre-compile regex patterns for better performance
HYPHEN_PATTERN = re.compile(r"-\n\s*")
CURLY_DOUBLE_QUOTE_PATTERN = re.compile(r'["\u201c\u201d]')
CURLY_SINGLE_QUOTE_PATTERN = re.compile(r"['\u2018\u2019]")
SPACE_PUNCTUATION_PATTERN = re.compile(r"\s*([.,;!?])\s*")
STRAIGHT_QUOTES_PATTERN = re.compile(r'"([^"]*)"')
PUNCTUATION_END_PATTERN = re.compile(r"[.!?]$")
QUOTE_END_PATTERN = re.compile(r'"$')
SPLIT_PUNCTUATION_PATTERN = re.compile(r'(?<=[.!?])\s+(?![""])')
EXCESSIVE_SPACES_PATTERN = re.compile(r"[ \t]{2,}")
PUNCTUATION_NEWLINE_PATTERN = re.compile(r"(?<=[.!?])\s*(?!\n)")
EXCESSIVE_NEWLINES_PATTERN = re.compile(r"\n{3,}")
PAGE_NUMBER_PATTERN = re.compile(r"^\d+$")
UNSAFE_FILENAME_PATTERN = re.compile(r"[^a-zA-Z0-9_\- ]")


def clean_text(text: str) -> str:
    """
    Clean and normalize text for TTS processing.

    Args:
        text: Raw text extracted from PDF

    Returns:
        Cleaned and normalized text ready for audio generation
    """
    if not text:
        return ""

    # Merge hyphenated line breaks using pre-compiled pattern
    text = HYPHEN_PATTERN.sub("", text)
    # Convert curly quotes to straight quotes (preserve dialogue structure for TTS)
    text = CURLY_DOUBLE_QUOTE_PATTERN.sub('"', text)
    text = CURLY_SINGLE_QUOTE_PATTERN.sub("'", text)

    # Normalize spaces around punctuation
    text = SPACE_PUNCTUATION_PATTERN.sub(r"\1 ", text)

    # Place quoted dialogue on its own line for cleaner chunking
    text = STRAIGHT_QUOTES_PATTERN.sub(r'\n"\1"\n', text)

    # Split text into lines for processing
    lines = text.splitlines()
    processed_lines = []
    buffer = ""

    for line in lines:
        line = line.strip()
        if not line:
            continue  # Skip empty lines

        if buffer:
            buffer += " " + line
        else:
            buffer = line

        # Check if the buffer ends with punctuation and is not part of a quote
        if PUNCTUATION_END_PATTERN.search(buffer) and not QUOTE_END_PATTERN.search(buffer):
            # If there is punctuation within the buffer, split it
            split_buffer = SPLIT_PUNCTUATION_PATTERN.split(buffer)
            processed_lines.extend(split_buffer)
            buffer = ""

    # Add any remaining text in the buffer
    if buffer:
        processed_lines.append(buffer)

    # Collapse excessive blank lines
    processed_lines = [line for line in processed_lines if line.strip()]

    # Collapse excessive spaces
    processed_text = "\n".join(processed_lines)
    processed_text = EXCESSIVE_SPACES_PATTERN.sub(" ", processed_text)

    # Add final newlines after punctuation for TTS readability
    processed_text = PUNCTUATION_NEWLINE_PATTERN.sub("\n", processed_text)

    # Remove excessive blank lines
    processed_text = EXCESSIVE_NEWLINES_PATTERN.sub("\n\n", processed_text)

    return processed_text.strip()


def extract_cleaned_text(
    doc: fitz.Document,
    header_threshold: int = None,
    footer_threshold: int = None
) -> List[str]:
    """
    Extract and clean text from all pages of a PDF document.

    Args:
        doc: PyMuPDF document object
        header_threshold: Y-coordinate threshold for excluding headers (default: from config)
        footer_threshold: Y-coordinate threshold for excluding footers (default: from config)

    Returns:
        List of cleaned text strings, one per page
    """
    if header_threshold is None:
        header_threshold = PDFConfig.HEADER_THRESHOLD
    if footer_threshold is None:
        footer_threshold = PDFConfig.FOOTER_THRESHOLD

    all_pages = []
    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        blocks = page.get_text("blocks")
        page_height = page.rect.height
        page_width = page.rect.width

        filtered_lines = []
        for block in blocks:
            x0, y0, x1, y1, text, btype = block[:6]

            # Exclude headers/footers
            if y1 < header_threshold:
                continue
            elif y0 > page_height - footer_threshold:
                continue

            # Exclude page numbers using pre-compiled pattern
            if PAGE_NUMBER_PATTERN.match(text.strip()):
                continue

            # Exclude very small blocks
            block_width = x1 - x0
            block_height = y1 - y0
            if block_width < 0.1 * page_width and block_height < 0.1 * page_height:
                continue

            filtered_lines.append(text)

        page_text = "\n".join(filtered_lines)
        page_text = clean_text(page_text)
        all_pages.append(page_text)
    return all_pages


def get_table_of_contents(doc: fitz.Document) -> List[Tuple[int, str, int]]:
    """
    Extract table of contents from PDF document.

    Args:
        doc: PyMuPDF document object

    Returns:
        List of tuples (level, title, page_number)
    """
    toc = doc.get_toc()
    if not toc:
        logger.info("No TOC found in the document.")
        return []
    else:
        logger.info(f"Table of Contents extracted with {len(toc)} entries.")
    return toc


def deduplicate_toc(toc: List[Tuple[int, str, int]]) -> List[Tuple[int, str, int]]:
    """
    Remove duplicate TOC entries pointing to the same page.

    Args:
        toc: List of TOC entries (level, title, page_number)

    Returns:
        Deduplicated list of TOC entries
    """
    seen_pages = set()
    deduplicated_toc = []
    for entry in toc:
        level, title, page_number = entry
        if page_number not in seen_pages:
            deduplicated_toc.append(entry)
            seen_pages.add(page_number)
        else:
            logger.debug(f"Duplicate TOC entry removed: {entry}")
    return deduplicated_toc


def remove_overlap(prev_text: str, curr_text: str) -> str:
    """
    Remove overlapping content between consecutive text sections.

    Args:
        prev_text: Previous text section
        curr_text: Current text section

    Returns:
        Previous text with overlapping content removed
    """
    prev_lines = prev_text.splitlines()
    curr_lines = curr_text.splitlines()
    for overlap_size in range(min(len(prev_lines), len(curr_lines)), 0, -1):
        if prev_lines[-overlap_size:] == curr_lines[:overlap_size]:
            return "\n".join(prev_lines[:-overlap_size])
    return prev_text


def structure_text_by_toc(
    toc: List[Tuple[int, str, int]],
    all_pages_text: List[str]
) -> List[Tuple[int, str, str]]:
    """
    Structure extracted text into chapters based on TOC.

    Args:
        toc: Table of contents entries
        all_pages_text: List of text from all pages

    Returns:
        List of tuples (level, title, chapter_text)
    """
    chapters = []
    last_chapter_text = None
    last_title = None
    last_level = None

    for i, entry in enumerate(toc):
        level, title, start_page = entry
        start_page_idx = start_page - 1

        if i < len(toc) - 1:
            _, _, next_page = toc[i + 1]
            end_page_idx = max(start_page_idx, next_page - 1)
        else:
            end_page_idx = len(all_pages_text) - 1

        chapter_pages = all_pages_text[start_page_idx:end_page_idx]
        chapter_text = clean_text("\n".join(chapter_pages))
        clean_title = title.strip("\r\n")

        if last_chapter_text is not None:
            last_chapter_text = remove_overlap(last_chapter_text, chapter_text)
            chapters.append((last_level, last_title, last_chapter_text))

        last_chapter_text = chapter_text
        last_title = clean_title
        last_level = level

    if last_chapter_text is not None:
        chapters.append((last_level, last_title, last_chapter_text))

    return chapters


def save_chapters(
    chapters: List[Tuple[int, str, str]],
    book_name: str,
    output_dir: str
) -> None:
    """
    Save extracted chapters to individual text files.

    Args:
        chapters: List of (level, title, text) tuples
        book_name: Name of the book (currently unused)
        output_dir: Directory to save chapter files

    Raises:
        ValueError: If path traversal is detected
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Get absolute path of output directory for security check
    output_dir_abs = os.path.abspath(output_dir)

    padding = len(str(len(chapters)))

    for idx, (level, title, text) in enumerate(chapters, 1):
        # Sanitize title to remove potentially dangerous characters
        safe_title = UNSAFE_FILENAME_PATTERN.sub("", title)
        safe_title = safe_title.strip().replace(" ", "_")
        if not safe_title:
            safe_title = f"chapter_{idx}"

        filename = f"{str(idx).zfill(padding)}_{safe_title}.txt"
        filepath = os.path.join(output_dir, filename)

        # SECURITY: Validate path is within output_dir (prevent path traversal)
        filepath_abs = os.path.abspath(filepath)
        if not filepath_abs.startswith(output_dir_abs + os.sep):
            raise ValueError(
                f"Security error: Path traversal detected. "
                f"Attempted to write to: {filepath_abs}"
            )

        with open(filepath, "w", encoding="utf-8") as f:
            f.write(text)


def save_whole_book(
    book_name: str,
    all_pages_text: List[str],
    output_dir: str
) -> None:
    """
    Save entire book text to a single file.

    Args:
        book_name: Name of the book (used for filename)
        all_pages_text: List of text from all pages
        output_dir: Directory to save the file

    Raises:
        ValueError: If path traversal is detected
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Sanitize book name to prevent path traversal
    safe_book_name = UNSAFE_FILENAME_PATTERN.sub("", book_name)
    safe_book_name = safe_book_name.strip().replace(" ", "_")
    if not safe_book_name:
        safe_book_name = "book"

    output_file = os.path.join(output_dir, f"{safe_book_name}_full_text.txt")

    # SECURITY: Validate path is within output_dir
    output_dir_abs = os.path.abspath(output_dir)
    output_file_abs = os.path.abspath(output_file)
    if not output_file_abs.startswith(output_dir_abs + os.sep):
        raise ValueError(
            f"Security error: Path traversal detected. "
            f"Attempted to write to: {output_file_abs}"
        )

    full_text = "\n".join(all_pages_text)
    full_text = clean_text(full_text)

    with open(output_file, "w", encoding="utf-8") as f:
        f.write(full_text)
    logger.info(f"All content saved to: {output_file}")


def extract_book(
    pdf_path: str,
    use_toc: bool = True,
    extract_mode: str = "chapters",
    output_base_dir: str = "extracted_pdf",
    progress_callback: Optional[Callable[[int], None]] = None,
) -> str:
    """
    Extract book text from a PDF file.

    Args:
        pdf_path: Path to the input PDF file
        use_toc: Whether to use table of contents if available
        extract_mode: Extraction mode - "chapters" or "whole"
        output_base_dir: Base directory for extraction results
        progress_callback: Optional callback function for progress updates

    Returns:
        Path to the output directory containing extracted text files

    Raises:
        FileNotFoundError: If PDF file doesn't exist
        ValueError: If file size exceeds maximum or file is not a PDF
    """
    if progress_callback:
        progress_callback(10)

    # Validate PDF file exists
    if not os.path.isfile(pdf_path):
        raise FileNotFoundError(f"File '{pdf_path}' does not exist.")

    # Check file size
    file_size = os.path.getsize(pdf_path)
    if file_size > PDFConfig.MAX_FILE_SIZE:
        raise ValueError(
            f"PDF file too large: {file_size} bytes "
            f"(max: {PDFConfig.MAX_FILE_SIZE} bytes)"
        )

    # Validate it's a PDF file
    if not pdf_path.lower().endswith('.pdf'):
        raise ValueError(f"File is not a PDF: {pdf_path}")

    try:
        doc = fitz.open(pdf_path)
    except Exception as e:
        raise ValueError(f"Failed to open PDF file: {e}")

    try:
        all_pages_text = extract_cleaned_text(doc)
        toc = get_table_of_contents(doc)
        deduplicated_toc = deduplicate_toc(toc)
        book_name = os.path.splitext(os.path.basename(pdf_path))[0]

        # Always output into extracted_pdf/<book_name>/ so the path
        # returned is consistent regardless of whether chapters or a
        # single file is produced.
        output_dir = os.path.join(output_base_dir, book_name)
        os.makedirs(output_dir, exist_ok=True)

        if use_toc and deduplicated_toc and extract_mode == "chapters":
            chapters = structure_text_by_toc(deduplicated_toc, all_pages_text)
            save_chapters(chapters, book_name, output_dir)
            logger.info(f"Saved {len(chapters)} chapters to: {output_dir}")
        else:
            save_whole_book(book_name, all_pages_text, output_dir)
            logger.info(f"Saved full text to: {output_dir}")

        logger.info("Extraction complete.")
        if progress_callback:
            progress_callback(100)

        return output_dir

    finally:
        # Ensure document is always closed
        doc.close()
