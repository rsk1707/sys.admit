"""Streaming decoder for libCacheSim's oracleGeneral binary trace format.

Each record is a fixed 24-byte struct (confirmed against the cacheMon/
cache_dataset README):
    uint32_t timestamp
    uint64_t obj_id
    uint32_t obj_size
    int64_t  next_access_vtime   (-1 if no next access)

Byte order is ASSUMED little-endian (standard for x86_64 Linux, which is
almost certainly what produced these files) but has not been independently
verified. Sanity-check the first few decoded records before trusting this:
timestamps should be non-decreasing, and obj_size values should look like
plausible object sizes, not garbage.
"""
from __future__ import annotations

import struct
from collections import namedtuple
from pathlib import Path
from typing import Iterator

import zstandard as zstd

RECORD_FORMAT = "<IQIq"
RECORD_SIZE = struct.calcsize(RECORD_FORMAT)  # 24 bytes
assert RECORD_SIZE == 24

OracleRecord = namedtuple(
    "OracleRecord", ["timestamp", "obj_id", "obj_size", "next_access_vtime"]
)


def iter_oracle_records(
    path: str | Path, max_records: int | None = None
) -> Iterator[OracleRecord]:
    """Stream-decode an oracleGeneral.zst file into OracleRecord tuples.

    Decompresses and unpacks lazily; never holds the full decompressed
    stream in memory. Stops after max_records if given.
    """
    if max_records is not None and max_records <= 0:
        raise ValueError("max_records must be positive")

    dctx = zstd.ZstdDecompressor()
    count = 0
    read_chunk = RECORD_SIZE * 65536  # ~1.5MB per read

    with open(path, "rb") as fh, dctx.stream_reader(fh) as reader:
        buffer = b""
        while True:
            if max_records is not None and count >= max_records:
                return
            chunk = reader.read(read_chunk)
            if not chunk:
                break
            buffer += chunk
            offset = 0
            while offset + RECORD_SIZE <= len(buffer):
                if max_records is not None and count >= max_records:
                    return
                yield OracleRecord._make(
                    struct.unpack_from(RECORD_FORMAT, buffer, offset)
                )
                offset += RECORD_SIZE
                count += 1
            buffer = buffer[offset:]

        if len(buffer) % RECORD_SIZE != 0:
            raise ValueError(
                f"{path}: trailing {len(buffer)} bytes do not form a "
                f"complete {RECORD_SIZE}-byte record; file may be corrupt "
                f"or RECORD_FORMAT may be wrong"
            )


def iter_requests(
    path: str | Path, max_records: int | None = None
) -> Iterator[tuple[int, int]]:
    """Yield (obj_id, obj_size) pairs, ready to build core.Request objects."""
    for rec in iter_oracle_records(path, max_records=max_records):
        yield rec.obj_id, rec.obj_size


if __name__ == "__main__":
    import sys

    path = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    for i, rec in enumerate(iter_oracle_records(path, max_records=n)):
        print(rec)
