"""Uploaded file format, size, and integrity validation helpers."""

import uuid
from pathlib import Path
from typing import Set, Tuple

from fastapi import HTTPException, UploadFile, status
from PIL import Image


ALLOWED_IMAGE_EXTENSIONS: Set[str] = {".jpg", ".jpeg", ".png"}
ALLOWED_VIDEO_EXTENSIONS: Set[str] = {".mp4", ".avi", ".mov"}


def sanitize_extension(filename: str, allowed: Set[str], kind_label: str) -> str:
    """Validate filename extension and return lowercase extension."""
    ext = Path(filename or "").suffix.lower()
    if ext not in allowed:
        allowed_str = ", ".join(sorted(allowed))
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported {kind_label} format '{ext or 'unknown'}'. Allowed: {allowed_str}.",
        )
    return ext


async def save_validated_upload(
    upload: UploadFile,
    dest_dir: Path,
    allowed_extensions: Set[str],
    max_size_mb: int,
    kind_label: str,
) -> Tuple[Path, str, int]:
    """Stream upload to disk enforcing extension and maximum file size limits."""
    ext = sanitize_extension(upload.filename or "", allowed_extensions, kind_label)
    max_bytes = max_size_mb * 1024 * 1024
    unique_stem = uuid.uuid4().hex[:12]
    safe_name = f"{unique_stem}{ext}"
    dest_path = dest_dir / safe_name

    total_bytes = 0
    chunk_size = 1024 * 1024  # 1 MB
    try:
        with dest_path.open("wb") as out_file:
            while True:
                chunk = await upload.read(chunk_size)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    out_file.close()
                    dest_path.unlink(missing_ok=True)
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=f"Uploaded {kind_label} exceeds the {max_size_mb} MB size limit.",
                    )
                out_file.write(chunk)
    except HTTPException:
        raise
    except Exception as exc:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to store uploaded {kind_label}: {exc}",
        )

    if total_bytes == 0:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Uploaded {kind_label} file is empty.",
        )

    if kind_label == "image":
        try:
            with Image.open(dest_path) as im:
                im.verify()
        except Exception:
            dest_path.unlink(missing_ok=True)
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded file is not a valid or readable JPG/PNG image.",
            )

    return dest_path, (upload.filename or safe_name), total_bytes
