from asyncio import to_thread
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from struct import error as StructError

from fastapi import HTTPException, UploadFile, status
from PIL import Image, ImageOps

from app.utils.image_formats import RASTER_FORMATS, open_scan_image
from app.utils.image_frames import primary_frame_policy

MIME_ALIASES = {
    "image/apng": "image/png",
    "image/heif": "image/heic",
    "image/jpg": "image/jpeg",
    "image/jpx": "image/jp2",
    "image/pjpeg": "image/jpeg",
    "image/tif": "image/tiff",
    "image/vnd.microsoft.icon": "image/x-icon",
    "image/x-bmp": "image/bmp",
    "image/x-ms-bmp": "image/bmp",
    "image/x-photoshop": "image/vnd.adobe.photoshop",
    "image/x-png": "image/png",
    "image/x-portable-bitmap": "image/x-portable-anymap",
    "image/x-portable-graymap": "image/x-portable-anymap",
    "image/x-portable-pixmap": "image/x-portable-anymap",
}


@dataclass(frozen=True)
class ValidatedUpload:
    original_filename: str
    content: bytes
    mime_type: str
    extension: str
    decode_metadata: dict


def inspect_image_content(content: bytes, *, max_image_pixels: int, max_image_frames: int, extension: str = "") -> dict:
    """Decode-verify an upload before persisting it.

    A JPEG with an auxiliary gain map or declared camera thumbnail counts as one page.
    """
    try:
        with open_scan_image(BytesIO(content), extension=extension, max_pixels=max_image_pixels) as probe:
            image_format = probe.format
            width, height = probe.size
            if width < 1 or height < 1 or width * height > max_image_pixels:
                raise ValueError("image dimensions exceed the configured pixel limit")
            frame_policy = primary_frame_policy(probe)
            frames = int(getattr(probe, "n_frames", 1))
            if max_image_frames < 1:
                raise ValueError("multi-frame images are not supported")
            orientation = int(probe.getexif().get(274, 1))
            # Force a real decode, rather than only checking container headers.
            with ImageOps.exif_transpose(probe) as decoded:
                decoded.load()
                icc_profile_present = bool(decoded.info.get("icc_profile"))
    except (Image.DecompressionBombError, OSError, ValueError, SyntaxError, TypeError,
            OverflowError, RuntimeError, EOFError, IndexError, StructError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Invalid image upload: {exc}") from exc
    return {
        "format": image_format,
        "width": width,
        "height": height,
        "pixel_count": width * height,
        "frames": frames,
        "frame_policy": frame_policy,
        "exif_orientation": orientation,
        "icc_profile_present": icc_profile_present,
    }


def validate_original_filename(filename: str | None) -> str:
    if not filename:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Filename is required.")
    stripped = filename.strip()
    if not stripped:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Filename is required.")
    if any(marker in stripped for marker in ("..", "/", "\\", "\x00")):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid filename.")
    return stripped[:255]


def validate_image_upload(
    content: bytes,
    original_filename: str,
    *,
    max_image_pixels: int,
    max_image_frames: int,
    claimed_mime_type: str | None = None,
) -> ValidatedUpload:
    if not content:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty.")
    suffix = Path(original_filename).suffix.lower()
    metadata = inspect_image_content(
        content, max_image_pixels=max_image_pixels, max_image_frames=max_image_frames, extension=suffix,
    )
    image_format = metadata["format"]
    if image_format == "RAW":
        mime_type, extension = "application/octet-stream", suffix
    else:
        mime_type, extensions = RASTER_FORMATS[image_format]
        extension = extensions[0]
    claimed = (claimed_mime_type or "").partition(";")[0].strip().lower()
    matching_raw_mime = image_format == "RAW" and (
        claimed in {"image/tiff", "image/x-raw", "image/x-dcraw"}
        or (claimed.startswith("image/x-") and claimed.split("-")[-1] == suffix[1:])
    )
    if claimed not in {"", "application/octet-stream"} and MIME_ALIASES.get(claimed, claimed) != mime_type and not matching_raw_mime:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="File MIME type does not match its content."
        )
    return ValidatedUpload(original_filename, content, mime_type, extension, metadata)


async def read_and_validate_upload(
    upload: UploadFile,
    *,
    max_file_size: int,
    max_request_size: int,
    current_request_size: int,
    max_image_pixels: int = 40_000_000,
    max_image_frames: int = 1,
) -> tuple[ValidatedUpload, int]:
    original_filename = validate_original_filename(upload.filename)
    chunks: list[bytes] = []
    file_size = 0

    while True:
        chunk = await upload.read(1024 * 1024)
        if not chunk:
            break
        file_size += len(chunk)
        current_request_size += len(chunk)
        if file_size > max_file_size:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, detail="File exceeds upload limit."
            )
        if current_request_size > max_request_size:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, detail="Request exceeds upload limit."
            )
        chunks.append(chunk)

    validated = await to_thread(
        validate_image_upload,
        b"".join(chunks), original_filename,
        max_image_pixels=max_image_pixels,
        max_image_frames=max_image_frames,
        claimed_mime_type=upload.content_type,
    )
    return validated, current_request_size
