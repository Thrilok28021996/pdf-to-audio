"""
Logging configuration module for the PDF to Audio project.
"""
import logging
import sys
from pathlib import Path
from config import LoggingConfig, PathConfig


def setup_logging(log_level: str = None) -> logging.Logger:
    """
    Set up logging configuration for the application.

    Args:
        log_level: Optional log level override (DEBUG, INFO, WARNING, ERROR, CRITICAL)

    Returns:
        Configured logger instance
    """
    log_level = log_level or LoggingConfig.LOG_LEVEL
    log_dir = PathConfig.get_log_dir()
    log_file = log_dir / LoggingConfig.LOG_FILE

    # Create formatter
    formatter = logging.Formatter(LoggingConfig.LOG_FORMAT)

    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, log_level.upper()))

    # Remove existing handlers
    root_logger.handlers = []

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(getattr(logging, log_level.upper()))
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    # File handler
    file_handler = logging.FileHandler(log_file, mode='a', encoding='utf-8')
    file_handler.setLevel(getattr(logging, log_level.upper()))
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)

    # Third-party libs log every HTTP request and model shard at INFO —
    # that buries the per-chunk progress lines in ~100 lines of noise.
    for noisy in ("httpx", "httpx2", "httpcore", "httpcore2", "huggingface_hub",
                  "urllib3", "filelock", "phonemizer", "transformers", "numba",
                  "matplotlib", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    return root_logger


def get_logger(name: str) -> logging.Logger:
    """
    Get a logger instance with the given name.

    Args:
        name: Name for the logger (typically __name__)

    Returns:
        Logger instance
    """
    return logging.getLogger(name)
