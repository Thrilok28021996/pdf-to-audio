"""
EPUB text extraction with TOC support.

Install:
    pip install ebooklib beautifulsoup4
"""
import os
from typing import Callable, List, Optional, Tuple

try:
    from ebooklib import epub, ITEM_DOCUMENT
    from bs4 import BeautifulSoup
    EPUB_AVAILABLE = True
except ImportError:
    EPUB_AVAILABLE = False

from config import PDFConfig
from extract import clean_text, save_chapters, save_whole_book
from logger_config import get_logger

logger = get_logger(__name__)


def _html_to_text(html: str) -> str:
    """Strip HTML tags, preserve paragraph breaks."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    for br in soup.find_all("br"):
        br.replace_with("\n")
    for p in soup.find_all(["p", "div", "h1", "h2", "h3", "h4", "h5", "h6", "li"]):
        p.append("\n")
    return soup.get_text(separator="", strip=False)


def _extract_toc_titles(book) -> List[str]:
    """
    Flatten EPUB TOC to a list of chapter titles in reading order.
    Returns empty list if no TOC.
    """
    titles: List[str] = []

    def walk(items):
        for item in items:
            if isinstance(item, tuple):
                section, children = item
                titles.append(section.title)
                walk(children)
            elif hasattr(item, "title"):
                titles.append(item.title)

    walk(book.toc)
    return titles


def _extract_spine_chapters(book) -> List[Tuple[str, str]]:
    """
    Walk the spine in reading order, return [(title, cleaned_text), ...].

    Title resolved from doc title tag or falls back to filename.
    """
    chapters: List[Tuple[str, str]] = []

    for spine_id, _ in book.spine:
        item = book.get_item_with_id(spine_id)
        if item is None or item.get_type() != ITEM_DOCUMENT:
            continue

        html = item.get_content().decode("utf-8", errors="replace")
        soup = BeautifulSoup(html, "html.parser")

        title_tag = soup.find(["h1", "h2", "h3", "title"])
        title = title_tag.get_text(strip=True) if title_tag else item.get_name()

        text = clean_text(_html_to_text(html))
        if not text.strip():
            continue

        chapters.append((title, text))

    return chapters


def extract_book(
    epub_path: str,
    use_toc: bool = True,
    extract_mode: str = "chapters",
    output_base_dir: str = "extracted_pdf",
    progress_callback: Optional[Callable] = None,
) -> str:
    """
    Extract book text from an EPUB file.

    Args:
        epub_path: Path to .epub file
        use_toc: Split by spine/TOC into chapter files
        extract_mode: "chapters" or "whole"
        output_base_dir: Base output directory
        progress_callback: Optional progress callback(percent)

    Returns:
        Output directory path.
    """
    if not EPUB_AVAILABLE:
        raise ImportError(
            "ebooklib + beautifulsoup4 not installed. "
            "Install with: pip install ebooklib beautifulsoup4"
        )

    if not os.path.isfile(epub_path):
        raise FileNotFoundError(f"File '{epub_path}' does not exist.")

    file_size = os.path.getsize(epub_path)
    if file_size > PDFConfig.MAX_FILE_SIZE:
        raise ValueError(
            f"EPUB too large: {file_size} bytes (max: {PDFConfig.MAX_FILE_SIZE})"
        )

    if not epub_path.lower().endswith(".epub"):
        raise ValueError(f"File is not an EPUB: {epub_path}")

    if progress_callback:
        progress_callback(10)

    try:
        book = epub.read_epub(epub_path)
    except Exception as e:
        raise ValueError(f"Failed to open EPUB: {e}")

    book_name = os.path.splitext(os.path.basename(epub_path))[0]
    output_dir = os.path.join(output_base_dir, book_name)
    os.makedirs(output_dir, exist_ok=True)

    chapters = _extract_spine_chapters(book)
    logger.info(f"Found {len(chapters)} documents in spine")

    if progress_callback:
        progress_callback(60)

    if use_toc and chapters and extract_mode == "chapters":
        # Re-title via TOC if available (spine titles often match)
        toc_titles = _extract_toc_titles(book)
        if toc_titles and len(toc_titles) == len(chapters):
            chapters = [(toc_titles[i], text) for i, (_, text) in enumerate(chapters)]

        # save_chapters expects (level, title, text) tuples
        tagged = [(1, title, text) for title, text in chapters]
        save_chapters(tagged, book_name, output_dir)
        logger.info(f"Saved {len(chapters)} chapters to: {output_dir}")
    else:
        all_text = [text for _, text in chapters]
        save_whole_book(book_name, all_text, output_dir)
        logger.info(f"Saved full text to: {output_dir}")

    if progress_callback:
        progress_callback(100)

    logger.info("Extraction complete.")
    return output_dir
