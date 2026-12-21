"""StManArrayFile (``table.f<seqnr>i``): the indirect arrays of StandardStMan and IncrementalStMan.

Layout (casacore StManArrayFile), in the table's byte order: a 16-byte header ``[uint version][int64 length]
[int 0]``, then arrays at 8-byte aligned offsets, each ``[uint refcount (version 1)][uint ndim][int shape...]``
followed by the values (bools as bits; strings as uint offsets to ``[uint length][chars]`` records placed
further on). A row of an indirect column stores the offset of its array, 0 when the cell is undefined.
"""
from __future__ import annotations

import struct
from pathlib import Path
from typing import Optional

import numpy as np

from .aipsio import SCALAR_DTYPES, TP_BOOL, TP_STRING


class ArrayFile:
    """Reads and, opened ``writable``, changes the arrays of an indirect-array file (written by :meth:`flush`).

    Parameters
    ----------
    path : path
        The ``table.f<seqnr>i`` file.
    big_endian : bool
        The table's byte order.
    writable : bool
        Allow :meth:`write`.
    """

    def __init__(self, path, big_endian: bool, writable: bool = False) -> None:
        self.path = Path(path)
        self.big_endian = big_endian
        self.prefix = ">" if big_endian else "<"
        self.data = self.path.read_bytes() if self.path.is_file() else b""
        if writable:
            self.data = bytearray(self.data or ArrayFileWriter(big_endian).getvalue())
        self.version = struct.unpack_from(self.prefix + "I", self.data, 0)[0] if len(self.data) >= 4 else 1
        self._changed: Optional[tuple[int, int]] = None       # first and last + 1 byte to write to disk

    def shape(self, offset: int) -> tuple:
        """The shape of the array at ``offset`` in casacore (Fortran) axis order."""
        position = offset + (4 if self.version > 0 else 0)
        ndim = struct.unpack_from(self.prefix + "I", self.data, position)[0]
        return struct.unpack_from(self.prefix + "i" * ndim, self.data, position + 4)

    def read(self, offset: int, dtype_code: int):
        """The array at ``offset``, numpy in C order (shape reversed); list/object array for strings."""
        shape = self.shape(offset)
        position = offset + (4 if self.version > 0 else 0) + 4 + 4 * len(shape)
        count = int(np.prod(shape)) if shape else 1
        c_shape = tuple(shape[::-1])
        if dtype_code == TP_BOOL:
            bits = np.frombuffer(self.data, dtype=np.uint8, count=(count + 7) // 8, offset=position)
            return np.unpackbits(bits, bitorder="little")[:count].astype(bool).reshape(c_shape)
        if dtype_code == TP_STRING:
            pointers = struct.unpack_from(self.prefix + "I" * count, self.data, position)
            values = []
            for pointer in pointers:
                if pointer == 0:
                    values.append("")
                    continue
                n = struct.unpack_from(self.prefix + "I", self.data, pointer)[0]
                values.append(self.data[pointer + 4:pointer + 4 + n].decode("utf-8", errors="replace"))
            return np.array(values, dtype=object).reshape(c_shape)
        dtype = np.dtype(SCALAR_DTYPES[dtype_code]).newbyteorder(self.prefix)
        values = np.frombuffer(self.data, dtype=dtype, count=count, offset=position)
        return values.astype(dtype.newbyteorder("=")).reshape(c_shape)

    def _layout(self, offsets: np.ndarray) -> Optional[tuple[tuple, np.ndarray]]:
        """The common shape (casacore order) of the arrays at ``offsets`` and where their values start, or None
        when they differ in shape (or one is undefined, or the arrays are not on 4-byte boundaries)."""
        header = 4 if self.version > 0 else 0
        if not offsets.size or not offsets.all() or np.any((offsets + header) % 4):
            return None
        words = np.frombuffer(self.data, dtype=np.dtype(self.prefix + "u4"), count=len(self.data) // 4)
        at = (offsets + header) // 4
        ndim = words[at]
        if np.any(ndim != ndim[0]):
            return None
        ndim = int(ndim[0])
        shapes = words[at[:, None] + 1 + np.arange(ndim)].astype(np.int64)
        if ndim and np.any(shapes != shapes[0]):
            return None
        return tuple(int(n) for n in (shapes[0] if ndim else ())), offsets + header + 4 + 4 * ndim

    def read_many(self, offsets, dtype_code: int) -> Optional[np.ndarray]:
        """The arrays at ``offsets`` as one ``(n, *cell)`` array (C order), read at once: what :meth:`read` gives
        cell by cell, stacked. None when they cannot be (strings, undefined cells, cells of different shapes)."""
        offsets = np.asarray(offsets, dtype=np.int64)
        if dtype_code == TP_STRING:
            return None
        layout = self._layout(offsets)
        if layout is None:
            return None
        shape, positions = layout
        count = int(np.prod(shape)) if shape else 1
        c_shape = tuple(shape[::-1])
        if dtype_code == TP_BOOL:
            nbytes = (count + 7) // 8
            raw = _gather(self.data, positions, nbytes)
            bits = np.unpackbits(raw, axis=1, bitorder="little")[:, :count]
            return bits.astype(bool).reshape((offsets.size,) + c_shape)
        dtype = np.dtype(SCALAR_DTYPES[dtype_code]).newbyteorder(self.prefix)
        raw = _gather(self.data, positions, count * dtype.itemsize)
        values = raw.view(dtype).reshape((offsets.size,) + c_shape)
        return values.astype(dtype.newbyteorder("="))

    def write_many(self, offsets, dtype_code: int, values: np.ndarray) -> bool:
        """Overwrite the arrays at ``offsets`` with the cells of ``values`` (``(n, *cell)``, C order) at once, when
        :meth:`write` would overwrite each in place (same shape, no other cell sharing it); False, changing
        nothing, otherwise."""
        offsets = np.asarray(offsets, dtype=np.int64)
        values = np.asarray(values)
        if dtype_code == TP_STRING or values.dtype == object or len(values) != offsets.size:
            return False
        layout = self._layout(offsets)
        if layout is None or layout[0] != tuple(values.shape[1:][::-1]):
            return False
        if self.version > 0:
            words = np.frombuffer(self.data, dtype=np.dtype(self.prefix + "u4"), count=len(self.data) // 4)
            if np.any(words[offsets // 4] > 1):
                return False
        if np.unique(offsets).size != offsets.size:
            return False
        positions = layout[1]
        payload = _encode_cells(values, dtype_code, self.prefix)
        if payload.shape[1]:
            buffer = np.frombuffer(self.data, dtype=np.uint8)
            buffer[positions[:, None] + np.arange(payload.shape[1])] = payload
            self._mark(int(positions.min()), int(positions.max()) + payload.shape[1])
        return True

    def write(self, offset: int, dtype_code: int, values: np.ndarray) -> int:
        """Store the numeric or bool array ``values`` (C order) of the cell whose array is at ``offset`` (0: none
        yet); returns where it is now. An array of the same shape that no other cell shares is overwritten;
        otherwise the new one goes at the end of the file."""
        fortran = tuple(values.shape[::-1])
        if dtype_code == TP_BOOL:
            encoded = np.packbits(values.reshape(-1).astype(bool), bitorder="little").tobytes()
        else:
            encoded = values.astype(np.dtype(SCALAR_DTYPES[dtype_code]).newbyteorder(self.prefix)).tobytes()
        if offset:
            shared = struct.unpack_from(self.prefix + "I", self.data, offset)[0] if self.version > 0 else 1
            if shared <= 1 and tuple(self.shape(offset)) == fortran:
                start = offset + (4 if self.version > 0 else 0) + 4 + 4 * len(fortran)
                self.data[start:start + len(encoded)] = encoded
                self._mark(start, start + len(encoded))
                return offset
            if shared > 1:
                struct.pack_into(self.prefix + "I", self.data, offset, shared - 1)
                self._mark(offset, offset + 4)
        end = len(self.data)
        self.data += b"\0" * (-end % 8)
        offset = len(self.data)
        self.data += struct.pack(self.prefix + ("II" if self.version > 0 else "I"),
                                 *((1, len(fortran)) if self.version > 0 else (len(fortran),)))
        self.data += struct.pack(self.prefix + "i" * len(fortran), *fortran) + encoded
        struct.pack_into(self.prefix + "q", self.data, 4, len(self.data))
        self._mark(4, 12)
        self._mark(end, len(self.data))
        return offset

    def _mark(self, start: int, stop: int) -> None:
        low, high = self._changed or (start, stop)
        self._changed = (min(low, start), max(high, stop))

    def flush(self) -> None:
        """Write the changed part of the file."""
        if self._changed is None:
            return
        start, stop = self._changed
        with open(self.path, "r+b" if self.path.is_file() else "wb") as out:
            if not out.seek(0, 2):                                        # a new file: all of it
                start, stop = 0, len(self.data)
            out.seek(start)
            out.write(memoryview(self.data)[start:stop])
        self._changed = None


def _encode_cells(values: np.ndarray, dtype_code: int, prefix: str) -> np.ndarray:
    """``(n, nbytes)``: the bytes of each cell of ``values`` as an indirect array stores them (bools as bits)."""
    n = len(values)
    flat = values.reshape(n, -1) if n else values.reshape(0, int(np.prod(values.shape[1:])))
    if dtype_code == TP_BOOL:
        return np.packbits(flat.astype(bool), axis=1, bitorder="little")
    dtype = np.dtype(SCALAR_DTYPES[dtype_code]).newbyteorder(prefix)
    return np.ascontiguousarray(flat.astype(dtype)).view(np.uint8).reshape(n, -1)


def _gather(data, positions: np.ndarray, nbytes: int) -> np.ndarray:
    """``(len(positions), nbytes)`` bytes of ``data``, row ``i`` starting at ``positions[i]``: one strided view
    when the arrays follow each other at a constant step (as a new table writes them), else gathered."""
    buffer = np.frombuffer(data, dtype=np.uint8)
    n = positions.size
    if n == 0:
        return np.zeros((0, nbytes), dtype=np.uint8)
    step = int(positions[1] - positions[0]) if n > 1 else nbytes
    if step > 0 and np.all(np.diff(positions) == step) and int(positions[-1]) + nbytes <= buffer.size:
        view = np.lib.stride_tricks.as_strided(buffer[int(positions[0]):], shape=(n, nbytes),
                                               strides=(step, 1), writeable=False)
        return np.array(view)
    return buffer[positions[:, None] + np.arange(nbytes)]


class ArrayFileWriter:
    """Builds a new ``table.f<seqnr>i`` file in memory; :meth:`append` returns each array's offset."""

    def __init__(self, big_endian: bool) -> None:
        self.prefix = ">" if big_endian else "<"
        self.buffer = bytearray(struct.pack(self.prefix + "Iqi", 1, 16, 0))

    def append(self, values, dtype_code: int, shape: Optional[tuple] = None) -> int:
        """Store one array (``values`` in C order; ``shape`` in C order defaults to its own) and return its
        offset."""
        if dtype_code == TP_STRING:
            array = np.asarray(values, dtype=object)
        else:
            array = np.asarray(values)
        c_shape = tuple(shape) if shape is not None else array.shape
        fortran = tuple(c_shape[::-1])
        while len(self.buffer) % 8:
            self.buffer += b"\0"
        offset = len(self.buffer)
        self.buffer += struct.pack(self.prefix + "II", 1, len(fortran))
        self.buffer += struct.pack(self.prefix + "i" * len(fortran), *fortran)
        flat = array.reshape(-1)
        if dtype_code == TP_BOOL:
            self.buffer += np.packbits(flat.astype(bool), bitorder="little").tobytes()
        elif dtype_code == TP_STRING:
            table_at = len(self.buffer)
            self.buffer += b"\0" * (4 * flat.size)
            pointers = []
            for text in flat:
                data = str(text).encode("utf-8")
                pointers.append(len(self.buffer))
                self.buffer += struct.pack(self.prefix + "I", len(data)) + data
            struct.pack_into(self.prefix + "I" * flat.size, self.buffer, table_at, *pointers)
        else:
            dtype = np.dtype(SCALAR_DTYPES[dtype_code]).newbyteorder(self.prefix)
            self.buffer += flat.astype(dtype).tobytes()
        return offset

    def append_many(self, values: np.ndarray, dtype_code: int) -> np.ndarray:
        """Store every cell of ``values`` (``(n, *cell)``, numbers or bools, C order) as :meth:`append` would one
        by one, and return their offsets."""
        values = np.asarray(values)
        n = len(values)
        if n == 0:
            return np.zeros(0, dtype=np.int64)
        fortran = tuple(values.shape[1:][::-1])
        head = np.frombuffer(struct.pack(self.prefix + "II", 1, len(fortran))
                             + struct.pack(self.prefix + "i" * len(fortran), *fortran), dtype=np.uint8)
        payload = _encode_cells(values, dtype_code, self.prefix)
        record = head.size + payload.shape[1]
        step = -(-record // 8) * 8
        while len(self.buffer) % 8:
            self.buffer += b"\0"
        start = len(self.buffer)
        block = np.zeros((n, step), dtype=np.uint8)
        block[:, :head.size] = head
        block[:, head.size:record] = payload
        self.buffer += block.reshape(-1)[:(n - 1) * step + record].tobytes()
        return start + step * np.arange(n, dtype=np.int64)

    def getvalue(self) -> bytes:
        """The file contents (the header's length field is set to the current size)."""
        out = bytearray(self.buffer)
        struct.pack_into(self.prefix + "q", out, 4, len(out))
        return bytes(out)
