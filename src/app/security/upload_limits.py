"""Checks applied to every uploaded file before it is parsed."""
import os

ALLOWED_EXTENSIONS = ("csv", "xlsx", "xls", "json", "txt", "db", "sqlite", "sqlite3")
DEFAULT_MAX_MB = 200


class UploadError(ValueError):
    """The upload was rejected (type, size or empty). The message is safe to show to the user."""


def extension_of(filename: str) -> str:
    return os.path.splitext(os.path.basename(filename or ""))[1].lstrip(".").lower()


def check_upload(filename: str, size_bytes: int, max_mb: float = DEFAULT_MAX_MB,
                 allowed=ALLOWED_EXTENSIONS) -> str:
    """Validate name/size and return the normalised extension."""
    ext = extension_of(filename)
    if ext not in allowed:
        raise UploadError(f"Unsupported file type '.{ext}'. Supported: {', '.join(allowed)}.")
    if size_bytes <= 0:
        raise UploadError("The file is empty.")
    if size_bytes > max_mb * 1024 * 1024:
        raise UploadError(f"The file is too large ({size_bytes / 1024 / 1024:.1f} MB). Limit: {max_mb:g} MB.")
    return ext
