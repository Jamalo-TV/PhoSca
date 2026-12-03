from pathlib import Path
from typing import BinaryIO

import rawpy
from PIL import Image
from pillow_heif import register_heif_opener


register_heif_opener(depth_images=False, thumbnails=False, decode_threads=2)

# Canonical storage suffix first, followed by the other suffixes used in scan folders.
RASTER_FORMATS = {
    "JPEG": ("image/jpeg", (".jpg", ".jpeg", ".jpe", ".jfif", ".mpo")),
    "MPO": ("image/jpeg", (".jpg",)),
    "PNG": ("image/png", (".png", ".apng")),
    "TIFF": ("image/tiff", (".tiff", ".tif")),
    "WEBP": ("image/webp", (".webp",)),
    "HEIF": ("image/heic", (".heic", ".heif", ".hif")),
    "AVIF": ("image/avif", (".avif",)),
    "GIF": ("image/gif", (".gif",)),
    "BMP": ("image/bmp", (".bmp",)),
    "DIB": ("image/bmp", (".dib",)),
    "JPEG2000": ("image/jp2", (".jp2", ".j2k", ".j2c", ".jpc", ".jpf", ".jpx")),
    "PSD": ("image/vnd.adobe.photoshop", (".psd",)),
    "ICO": ("image/x-icon", (".ico",)),
    "ICNS": ("image/icns", (".icns",)),
    "PPM": ("image/x-portable-anymap", (".ppm", ".pgm", ".pbm", ".pnm")),
    "PCX": ("image/x-pcx", (".pcx",)),
    "SGI": ("image/sgi", (".sgi", ".rgb", ".rgba", ".bw")),
    "DDS": ("image/vnd-ms.dds", (".dds",)),
    "QOI": ("image/qoi", (".qoi",)),
    "SUN": ("image/x-sun-raster", (".ras",)),
    "TGA": ("image/x-tga", (".tga", ".icb", ".vda", ".vst")),
}
RAW_EXTENSIONS = frozenset({
    ".3fr", ".arw", ".cr2", ".cr3", ".crw", ".dcr", ".dng", ".erf", ".iiq", ".kdc",
    ".mrw", ".nef", ".nrw", ".orf", ".pef", ".raf", ".raw", ".rw2", ".rwl", ".sr2", ".srw", ".x3f",
})
SCAN_EXTENSIONS = RAW_EXTENSIONS.union(
    extension for _, extensions in RASTER_FORMATS.values() for extension in extensions
)
# Pillow's JPEG opener identifies MPO containers itself.
RASTER_OPENERS = tuple(name for name in RASTER_FORMATS if name != "MPO")


def open_scan_image(
    source: Path | BinaryIO,
    *,
    extension: str = "",
    max_pixels: int | None = None,
) -> Image.Image:
    suffix = (source.suffix if isinstance(source, Path) else extension).lower()
    if suffix not in RAW_EXTENSIONS:
        return Image.open(source, formats=RASTER_OPENERS)

    try:
        with rawpy.imread(str(source) if isinstance(source, Path) else source) as raw:
            sizes = raw.sizes
            if max_pixels is not None and max(sizes.raw_width * sizes.raw_height, sizes.width * sizes.height) > max_pixels:
                raise ValueError("image dimensions exceed the configured pixel limit")
            image = Image.fromarray(raw.postprocess(use_camera_wb=True, no_auto_bright=True))
    except rawpy.LibRawError as exc:
        raise ValueError("Camera RAW image could not be decoded.") from exc
    image.format = "RAW"
    return image
