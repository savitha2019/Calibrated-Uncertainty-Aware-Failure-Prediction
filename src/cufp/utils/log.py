"""Logging setup using loguru."""

import sys
from pathlib import Path
from loguru import logger

def setup_logger(log_file: str | Path = "results/run.log") -> None:
    """Configure loguru to write to stderr and a log file."""
    logger.remove()  # Remove default handler
    
    # Add stderr handler
    logger.add(sys.stderr, level="INFO")
    
    # Add file handler
    log_path = Path(log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger.add(log_path, level="DEBUG", rotation="10 MB")
    
    logger.info("Logger initialized.")
