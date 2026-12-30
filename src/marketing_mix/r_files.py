"""Reads the tables of the household data from R's own file format (.rds and .rda).

The largest table has 21 million rows, and two of its columns are numbers written as text. The usual reader makes 42 million
small text objects out of them, which doesn't fit into the memory of a laptop. This one turns them into numbers on the way.
"""

from __future__ import annotations

import bz2
import gzip
import lzma
import struct
from pathlib import Path

import numba as nb
import numpy as np
import pandas as pd

MISSING = -1  # R's empty text, in a column of numbers


@nb.njit(cache=False)
def _numbers(b, p, n):
    """n texts that are whole numbers. Stops at the first one that isn't, and says so."""
    out = np.empty(n, np.int64)
    for i in range(n):
        size = (int(b[p + 4]) << 24) | (int(b[p + 5]) << 16) | (int(b[p + 6]) << 8) | int(b[p + 7])
        p += 8
        if size == 0xFFFFFFFF:
            out[i] = MISSING
            continue
        if size == 0 or size > 18 or (size > 1 and b[p] == 48):  # an empty text, a very long one, or a leading zero that would be lost
            return out, p, False
        value = 0
        for j in range(size):
            digit = int(b[p + j]) - 48
            if digit < 0 or digit > 9:
                return out, p, False
            value = value * 10 + digit
        out[i] = value
        p += size
    return out, p, True


class Reader:
    def __init__(self, path: Path):
        head = path.open("rb").read(6)
        way = gzip.open if head[:2] == b"\x1f\x8b" else bz2.open if head[:3] == b"BZh" else lzma.open if head[:5] == b"\xfd7zXZ" else open
        with way(path, "rb") as f:
            self.bytes = np.frombuffer(f.read(), np.uint8)
        self.at, self.names = 0, []
        if bytes(self.bytes[:3]) == b"RDX":
            self.at = 5
        if bytes(self.bytes[self.at : self.at + 2]) != b"X\n":
            raise ValueError(f"{path.name} isn't in R's binary format")
        self.at += 2
        version = self.whole()
        self.whole(), self.whole()
        if version == 3:  # the newer format names its encoding first
            size = self.whole()
            self.at += size

    def whole(self) -> int:
        value = struct.unpack(">i", bytes(self.bytes[self.at : self.at + 4]))[0]
        self.at += 4
        return value

    def many(self, kind: str, target) -> np.ndarray:
        n = self.whole()
        size = n * np.dtype(kind).itemsize
        out = np.frombuffer(self.bytes[self.at : self.at + size], kind).astype(target)
        self.at += size
        return out

    def texts(self):
        n = self.whole()
        if n > 1000:
            start = self.at
            values, self.at, fine = _numbers(self.bytes, self.at, n)
            if fine:
                return values
            self.at = start
        return [self.item() for _ in range(n)]

    def item(self):
        flags = self.whole()
        kind, has_attributes, has_tag = flags & 255, bool(flags & 512), bool(flags & 1024)
        if kind in (254, 242, 253, 251):  # nothing, and R's own surroundings
            return None
        if kind == 255:  # a name that was written before
            return self.names[((flags >> 8) or self.whole()) - 1]
        if kind == 1:
            self.names.append(self.item())
            return self.names[-1]
        if kind == 9:
            size = self.whole()
            if size == -1:
                return None
            text = bytes(self.bytes[self.at : self.at + size]).decode("utf-8", "replace")
            self.at += size
            return text
        if kind == 2:  # a chain of named things
            chain = {}
            while kind == 2:
                if has_attributes:
                    self.item()
                key = self.item() if has_tag else None
                chain[key] = self.item()
                flags = self.whole()
                kind, has_attributes, has_tag = flags & 255, bool(flags & 512), bool(flags & 1024)
            return chain
        if kind in (10, 13):
            value = self.many(">i4", np.int32)
        elif kind == 14:
            value = self.many(">f8", np.float64)
        elif kind == 16:
            value = self.texts()
        elif kind == 19:
            value = [self.item() for _ in range(self.whole())]
        elif kind == 238:  # R's short form, such as 1:n
            _, state, _ = self.item(), self.item(), self.item()
            state = state[0] if isinstance(state, tuple) else state
            return np.arange(int(state[0])) + int(state[1])
        else:
            raise ValueError(f"A kind of R object that this reader doesn't know: {kind}")
        return (value, self.item()) if has_attributes else value


def read_table(path: Path) -> pd.DataFrame:
    found = Reader(path).item()
    columns, about = next(iter(found.values())) if isinstance(found, dict) else found
    out = {}
    for name, column in zip(about["names"], columns):
        values, extra = column if isinstance(column, tuple) else (column, {})
        if "levels" in extra:  # R counts from 1, and marks what is missing with its smallest number
            values = pd.Categorical.from_codes(np.where(values > 0, values - 1, -1), [str(v) for v in extra["levels"]])
        elif isinstance(values, np.ndarray) and values.dtype == np.int64 and len(values) and 0 <= values.max() < 2**31:
            values = values.astype(np.int32)
        out[name] = values
    return pd.DataFrame(out, copy=False)
