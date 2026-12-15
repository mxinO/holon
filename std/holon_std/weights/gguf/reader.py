"""A minimal GGUF (v2/v3) reader: the metadata and tensor table read once, and tensor views over a copy-on-write
memory map opened only while weights load, nothing copied.

gguf-py's `GGUFReader` builds Python objects for every element of every array (≈ 5 s for a 152K-token vocabulary);
this reads the header alone, in growing chunks, numeric arrays with numpy and strings with `struct` in one pass
(Qwen4's ≈ 497K token and merge strings in ≈ 0.2 s; through numpy slices of a memory map they took ≈ 2 s a read).
gguf-py still supplies the type tables, and stays the dequantization oracle.
"""
from __future__ import annotations

import dataclasses
import os
import pathlib
import struct
from collections.abc import Iterator
from typing import Any, BinaryIO

import numpy as np

from holon_std.vendor.gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType

_SCALARS = {0: np.uint8, 1: np.int8, 2: np.uint16, 3: np.int16, 4: np.uint32, 5: np.int32, 6: np.float32,
            7: np.bool_, 10: np.uint64, 11: np.int64, 12: np.float64}
_FORMATS = {k: struct.Struct("<" + c) for k, c in zip(_SCALARS, "BbHhIif?Qqd", strict=True)}
_STRING, _ARRAY = 8, 9
_U32, _U64 = _FORMATS[4], _FORMATS[10]
CHUNK = 1 << 22                        # the header's first read; each later one at least doubles what is held


@dataclasses.dataclass(frozen=True)
class TensorInfo:
    name: str
    type: GGMLQuantizationType
    shape: tuple[int, ...]           # torch order (slowest dimension first)
    offset: int                      # from the file's start
    rows: int
    row_bytes: int                   # a row is whole blocks (or elements, for dense types)


class _Cursor:
    """The header's bytes as the parse reaches them: read from the file (`size` bytes) in chunks, little-endian."""

    def __init__(self, f: BinaryIO, path: pathlib.Path, size: int) -> None:
        self.f, self.path, self.size, self.buf, self.at = f, path, size, bytearray(), 0

    def need(self, n: int) -> None:
        if (short := self.at + n - len(self.buf)) > 0:
            if self.at + n > self.size:              # a corrupt length: refused before reading, not read into RAM
                raise ValueError(f"{self.path}: truncated GGUF header")
            more = self.f.read(max(short, len(self.buf), CHUNK))
            self.buf += more
            if len(more) < short:
                raise ValueError(f"{self.path}: truncated GGUF header")

    def take(self, n: int) -> bytes:
        self.need(n)
        self.at += n
        return bytes(self.buf[self.at - n:self.at])

    def scalar(self, fmt: struct.Struct) -> Any:
        self.need(fmt.size)
        self.at += fmt.size
        return fmt.unpack_from(self.buf, self.at - fmt.size)[0]

    def strings(self, n: int) -> list[str]:
        out, buf, at, unpack = [], self.buf, self.at, _U64.unpack_from
        for _ in range(n):
            if at + 8 > len(buf):
                self.at = at
                self.need(8)
            k = unpack(buf, at)[0]
            at += 8
            if at + k > len(buf):
                self.at = at
                self.need(k)
            out.append(buf[at:at + k].decode("utf-8", errors="replace"))
            at += k
        self.at = at
        return out

    def value(self, kind: int) -> Any:
        if kind == _STRING:
            return self.strings(1)[0]
        if kind == _ARRAY:
            elem, n = self.scalar(_U32), self.scalar(_U64)
            if elem == _STRING:
                return self.strings(n)
            if elem not in _SCALARS:
                raise ValueError(f"{self.path}: unsupported GGUF array of type {elem}")
            dtype = np.dtype(_SCALARS[elem]).newbyteorder("<")
            return np.frombuffer(self.take(n * dtype.itemsize), dtype).tolist()
        if kind not in _SCALARS:
            raise ValueError(f"{self.path}: unsupported GGUF value type {kind}")
        return self.scalar(_FORMATS[kind])


def read(path: str | pathlib.Path) -> tuple[dict[str, Any], list[TensorInfo]]:
    """The file's metadata (key -> value) and its tensor table, checked against the file's size."""
    path = pathlib.Path(path)
    with open(path, "rb") as f:
        size = os.fstat(f.fileno()).st_size
        cur = _Cursor(f, path, size)
        if cur.take(4) != b"GGUF" or cur.scalar(_U32) not in (2, 3):
            raise ValueError(f"{path}: not a GGUF v2 or v3 file")
        n_tensors, n_fields = cur.scalar(_U64), cur.scalar(_U64)
        fields = {}
        for _ in range(n_fields):
            key = cur.strings(1)[0]
            fields[key] = cur.value(cur.scalar(_U32))
        table = []
        for _ in range(n_tensors):
            name = cur.strings(1)[0]
            dims = [cur.scalar(_U64) for _ in range(cur.scalar(_U32))]
            table.append((name, GGMLQuantizationType(cur.scalar(_U32)), dims, cur.scalar(_U64)))
    align = fields.get("general.alignment", 32)
    start = -(-cur.at // align) * align
    infos = []
    for name, kind, dims, offset in table:
        block, nbytes = GGML_QUANT_SIZES[kind]
        if not dims or dims[0] % block or offset % align:
            raise ValueError(f"{path}: {name}: rows of {dims[:1]} not whole {kind.name} blocks of {block}, or offset "
                             f"{offset} not aligned to {align}")
        rows = 1
        for n in dims[1:]:
            rows *= n                                   # Python ints: corrupt sizes cannot wrap around
        info = TensorInfo(name, kind, tuple(reversed(dims)), start + offset, rows, dims[0] // block * nbytes)
        if info.offset + info.rows * info.row_bytes > size:
            raise ValueError(f"{path}: {name} runs past the end of the file")
        infos.append(info)
    return fields, infos


def views(path: str | pathlib.Path, infos: list[TensorInfo]) -> Iterator[tuple[TensorInfo, np.ndarray]]:
    """Each tensor's bytes, uint8 [rows, row_bytes], over one copy-on-write map (torch wraps them without a copy, and
    the file is never written); the map closes when the last view is dropped — after loading on a GPU, and with the
    engine on the CPU, whose parameters stay views into it."""
    buf = np.memmap(path, dtype=np.uint8, mode="c")
    for t in infos:
        yield t, buf[t.offset:t.offset + t.rows * t.row_bytes].reshape(t.rows, t.row_bytes)
