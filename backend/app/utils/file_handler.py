"""Safe file storage for uploads. A client-supplied filename is never used on disk."""

import logging
import os
import uuid
from pathlib import Path

from fastapi import UploadFile

from backend.app.config import settings
from backend.app.core.exceptions import BadRequestError, PayloadTooLargeError

logger = logging.getLogger(__name__)

CHUNK_SIZE = 1024 * 1024  # read uploads 1 MB at a time


def upload_root() -> Path:
    root = settings.upload_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def save_upload_to_temp(upload: UploadFile) -> Path:
    """Stream an upload to a temp file, enforcing the size limit WHILE reading.
    The temp file lives inside the upload root, so the final move is an atomic rename."""
    max_bytes = settings.max_upload_mb * 1024 * 1024
    temp_dir = upload_root() / ".tmp"
    temp_dir.mkdir(exist_ok=True)
    temp_path = temp_dir / f"{uuid.uuid4().hex}.part"

    total = 0
    try:
        with open(temp_path, "wb") as out:
            while chunk := upload.file.read(CHUNK_SIZE):
                if b"\x00" in chunk:  # NUL bytes never appear in plain-text CSVs
                    raise BadRequestError("This does not look like a text CSV file.")
                total += len(chunk)
                if total > max_bytes:
                    raise PayloadTooLargeError(
                        f"File is larger than the {settings.max_upload_mb} MB limit."
                    )
                out.write(chunk)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise

    if total == 0:
        temp_path.unlink(missing_ok=True)
        raise BadRequestError("The uploaded file is empty.")
    return temp_path


def store_file(temp_path: Path, user_id: int) -> str:
    """Move a validated temp file to its permanent place.
    Returns the path RELATIVE to the upload root (this is what the database stores)."""
    relative = Path(str(user_id)) / f"{uuid.uuid4().hex}.csv"
    destination = upload_root() / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    os.replace(temp_path, destination)
    return relative.as_posix()


def resolve_stored_path(relative_path: str) -> Path:
    """Absolute path for a stored file, refusing anything outside the upload root."""
    root = upload_root()
    candidate = (root / relative_path).resolve()
    if root not in candidate.parents:
        raise ValueError("Stored file path escapes the upload directory.")
    return candidate

def delete_stored_file(relative_path: str) -> None:
    """Delete the stored CSV and every file derived from it (cleaned copy, report)."""
    try:
        path = resolve_stored_path(relative_path)
        for sibling in path.parent.glob(f"{path.stem}.*"):
            sibling.unlink(missing_ok=True)
    except (OSError, ValueError):
        logger.exception("Could not delete stored files for %s", relative_path)

def derived_path(relative_path: str, suffix: str) -> Path:
    """Path of a file derived from an upload, e.g. '<uuid>.cleaned.csv' next to '<uuid>.csv'."""
    original = resolve_stored_path(relative_path)
    return original.with_name(f"{original.stem}{suffix}")


def write_atomic(path: Path, write) -> None:
    """Write via a temp file, then rename, so readers never see a half-written file.
    'write' is a function that receives the temp path and writes to it."""
    temp = path.with_name(path.name + ".part")
    try:
        write(temp)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)