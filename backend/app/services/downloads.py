"""Write an uncompressed ZIP incrementally, including for albums larger than /tmp."""
from collections.abc import Iterator
from pathlib import Path
from zipfile import ZipFile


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


def stream_zip(files: list[tuple[str, Path]]) -> Iterator[bytes]:
    output = ZipOutput()
    with ZipFile(output, "w", allowZip64=True) as archive:
        for name, source in files:
            with source.open("rb") as original, archive.open(name, "w", force_zip64=True) as entry:
                while chunk := original.read(128 * 1024):
                    entry.write(chunk)
                    yield output.drain()
    yield output.drain()
