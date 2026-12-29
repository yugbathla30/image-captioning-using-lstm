"""Reads the image TFRecords without TensorFlow."""
from __future__ import annotations

import struct
from pathlib import Path
from typing import Iterator


def read_records(path: Path) -> Iterator[bytes]:
    """The raw records of a TFRecord file. A file that was cut off raises an error."""
    with open(path, "rb") as f:
        while header := f.read(12):  # 8 bytes length, 4 bytes checksum of the length
            if len(header) < 12:
                raise ValueError(f"{path} is incomplete")
            size = struct.unpack("<Q", header[:8])[0]
            body = f.read(size + 4)
            if len(body) < size + 4:
                raise ValueError(f"{path} is incomplete")
            yield body[:size]


def _varint(data: bytes, at: int) -> tuple[int, int]:
    value, shift = 0, 0
    while True:
        byte = data[at]
        value |= (byte & 0x7F) << shift
        at, shift = at + 1, shift + 7
        if byte < 0x80:
            return value, at


def _fields(data: bytes) -> Iterator[tuple[int, int | bytes]]:
    """(field number, value) pairs of one protocol buffer message."""
    at = 0
    while at < len(data):
        key, at = _varint(data, at)
        if key & 7 == 0:
            value, at = _varint(data, at)
        elif key & 7 == 2:
            size, at = _varint(data, at)
            value, at = data[at:at + size], at + size
        else:
            raise ValueError(f"Unexpected wire type {key & 7}")
        yield key >> 3, value


def parse_example(record: bytes) -> dict[str, int | bytes]:
    """A tf.train.Example whose features each hold one integer or one byte string."""
    result = {}
    for _, features in _fields(record):
        for _, entry in _fields(features):
            pair = dict(_fields(entry))
            kind, values = next(_fields(pair[2]))
            number, value = next(_fields(values))
            # Integers are usually packed into a byte string of varints.
            if kind == 3 and isinstance(value, bytes):
                value = _varint(value, 0)[0]
            result[pair[1].decode()] = value
    return result
