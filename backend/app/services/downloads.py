"""Write an uncompressed ZIP incrementally, including for albums larger than /tmp."""
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryFile
from typing import BinaryIO, Literal
from zipfile import ZipFile

from PIL import Image, ImageOps

from app.utils.image_formats import RASTER_FORMATS


ExportFormat = Literal["jpg", "png", "webp", "tiff", "original"]
EXPORT_IMAGE_FORMATS = {
    extension: encoder for encoder, (_, extensions) in RASTER_FORMATS.items()
    if encoder in {"JPEG", "PNG", "WEBP", "TIFF", "BMP", "GIF", "AVIF", "HEIF"}
    for extension in extensions if extension != ".mpo"
}


def export_encoder(name: str, source: Path) -> str | None:
    encoder = EXPORT_IMAGE_FORMATS.get(Path(name).suffix.lower())
    return None if encoder == EXPORT_IMAGE_FORMATS.get(source.suffix.lower()) else encoder


def encode_export_image(source: Path, output: BinaryIO, encoder: str) -> None:
    with Image.open(source) as image:
        frame = ImageOps.exif_transpose(image)
        options = {}
        if encoder in {"JPEG", "PNG", "WEBP", "TIFF", "AVIF", "HEIF"}:
            options = {key: frame.info[key] for key in ("icc_profile", "exif") if frame.info.get(key)}
        if encoder == "JPEG":
            frame = frame.convert("RGB")
            options.update(quality=95, subsampling=0)
        elif encoder == "WEBP":
            options["lossless"] = True
        elif encoder == "TIFF":
            options["compression"] = "tiff_lzw"
        frame.save(output, format=encoder, **options)


class ZipOutput:
    def __init__(self):
        self.buffer = bytearray()

    def write(self, data: bytes) -> int:
        self.buffer.extend(data)
        return len(data)

    def flush(self):
        pass

    def drain(self) -> bytes:
        chunk = bytes(self.buffer)
        self.buffer.clear()
        return chunk


def stream_zip(files: list[tuple[str, Path]], *, convert_images: bool = False) -> Iterator[bytes]:
    output = ZipOutput()
    with ZipFile(output, "w", allowZip64=True) as archive:
        for name, source in files:
            encoder = export_encoder(name, source) if convert_images else None
            with (TemporaryFile() if encoder else source.open("rb")) as original, archive.open(name, "w", force_zip64=True) as entry:
                if encoder:
                    encode_export_image(source, original, encoder)
                    original.seek(0)
                while chunk := original.read(128 * 1024):
                    entry.write(chunk)
                    yield output.drain()
    yield output.drain()
