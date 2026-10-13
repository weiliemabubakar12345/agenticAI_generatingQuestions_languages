import logging
from pathlib import Path, PurePosixPath
from typing import Optional, Union

logger = logging.getLogger(__name__)

def ensure_mp3_extension(file_path: Union[str, Path]) -> Path:
    """Ensures the file path has a .mp3 extension."""
    # to ensure the file format always use forward slash
    path = PurePosixPath(str(file_path).replace("\\", "/"))
    if path.suffix.lower() != ".mp3":
        logger.debug(f"⚠️ File '{path}' does not have .mp3 extension. Appending .mp3.")
        path = path.with_suffix(".mp3")
    # to ensure the path is in string, i get error because this function return object
    return str(path)

def sanitize_filename(name: str) -> str:
    """Sanitizes strings to create safe filenames across Windows, macOS, and Linux."""
    safe_name = "".join(c for c in name if c.isalnum() or c in ("-", "_", "."))
    return safe_name.strip() or "item"


def sanitize_filename(
    name: str,
    max_length: int = 100
) -> str:
    """
    Sanitizes strings to create safe filenames across Windows, macOS, and Linux.
    
    Args:
        name: The original filename string.
        max_length: Maximum length of the sanitized filename (default 100).
    """
    safe_name = "".join(c for c in name if c.isalnum() or c in ("-", "_", "."))
    return safe_name.strip() or "item"

def verify_audio_file(
    file_path: Union[str, Path],
    min_bytes: int = 512
) -> bool:
    """
    Verifies that an audio file exists and is not corrupt/0-bytes.
    
    Args:
        file_path: Path to the .mp3 file.
        min_bytes: Minimum expected file size (default 1KB).
        
    Returns:
        bool: True if valid, False otherwise.
    """
    path = Path(file_path)

    if not path.exists():
        logger.error(f"❌ Audio verification failed: File does not exist at '{path}'")
        return False

    if not path.is_file():
        logger.error(f"❌ Audio verification failed: Path '{path}' is not a file")
        return False

    file_size = path.stat().st_size
    if file_size < min_bytes:
        logger.warning(f"⚠️ Audio verification warning: File '{path}' is suspiciously small ({file_size} bytes)")
        return False

    logger.debug(f"✅ Audio verified: '{path.name}' ({file_size} bytes)")
    return True


def build_audio_output_path(
    base_dir: Union[str, Path],
    lang: str,
    item_id: Union[int, str],
    prefix: str = ""
) -> Path:
    """
    Constructs a standardized, safe output path for item audio artifacts.
    Example: output/audio/ja/item_1.mp3
    """
    audio_dir = Path(base_dir) / "audio" / lang.lower()
    audio_dir.mkdir(parents=True, exist_ok=True)

    filename = f"{prefix}item_{sanitize_filename(str(item_id))}.mp3"
    return audio_dir / filename