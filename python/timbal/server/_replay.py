"""Lossless, independently readable blocks for completed HTTP replay logs."""

from bisect import bisect_right
from collections.abc import Callable

# Keep random reads bounded even for a long log. Large events get their own block.
BLOCK_BYTES = 1024 * 1024
BLOCK_EVENTS = 2000
MIN_BYTES = 32 * 1024

_Codec = Callable[[bytes], bytes]


class PackedReplay:
    __slots__ = ("blocks", "ends", "decode")

    def __init__(self, blocks: list[bytes], ends: list[int], decode: _Codec):
        self.blocks = blocks
        self.ends = ends
        self.decode = decode

    def read(self, start: int, limit: int) -> list[str]:
        stop = start + limit
        result = []
        for i in range(bisect_right(self.ends, start), len(self.ends)):
            base = self.ends[i - 1] if i else 0
            raw = self.decode(self.blocks[i])
            entries = raw.decode("ascii").split("\n")
            result.extend(entries[start - base : stop - base])
            start = self.ends[i]
            if start >= stop:
                break
        return result


def _codec() -> tuple[_Codec, _Codec, int]:
    try:
        from zstandard import ZstdCompressor
    except ImportError:
        import zlib

        # DEFLATE can only refer back 32 KiB. Smaller blocks cut the cost
        # of paging through a long history without losing distant matches.
        return lambda raw: zlib.compress(raw, 1), zlib.decompress, min(BLOCK_BYTES, 64 * 1024)
    compress = ZstdCompressor(level=1).compress
    # The native encoder may shrink a worst-case allocation in place. Copy
    # the result so that the retained buffer scales with the compressed size.
    return lambda raw: memoryview(compress(raw)).tobytes(), _unzstd, BLOCK_BYTES


def pack(entries: list[str]) -> PackedReplay | None:
    """Pack stored strings, including suffixes, without interpreting the JSON."""
    if not entries:
        return None
    compress, decompress, block_size = _codec()
    ends = []
    blocks = []
    size = begin = total = 0
    for i, entry in enumerate(entries):
        # The HTTP encoder uses ASCII escapes, so LF never occurs, even in a suffix.
        if type(entry) is not str or not entry.isascii() or "\n" in entry:
            return None
        if i > begin and (i - begin == BLOCK_EVENTS or size + len(entry) > block_size):
            blocks.append(compress("\n".join(entries[begin:i]).encode("ascii")))
            ends.append(i)
            size = 0
            begin = i
        size += len(entry) + 1
        total += len(entry)
    blocks.append(compress("\n".join(entries[begin:]).encode("ascii")))
    ends.append(len(entries))
    if sum(map(len, blocks)) > total * 0.9:
        return None
    return PackedReplay(blocks, ends, decompress)


def _unzstd(frame: bytes) -> bytes:
    from zstandard import ZstdDecompressor

    return ZstdDecompressor().decompress(frame)
