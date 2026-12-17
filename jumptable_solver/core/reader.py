"""Bounds-checked integer reads from a buffer that is mapped at a base address."""

from __future__ import annotations

from typing import Union

from .errors import ParseError

__all__ = ["READ_SIZES", "ByteReader"]

#: The only integer widths a read may have.
READ_SIZES = (1, 2, 4, 8)


class ByteReader:
    """Reads unsigned and signed integers from ``data`` as if it started at address ``base``.

    Every read is checked against the buffer: an address below ``base``, a
    read that runs past the end, a negative address or a width other than
    1, 2, 4 or 8 raises :class:`~.errors.ParseError`.  Nothing is copied:
    the reader keeps a ``memoryview`` of ``data``.
    """

    __slots__ = ("_view", "_base", "_big")

    def __init__(self, data: Union[bytes, bytearray, memoryview], base: int = 0, big_endian: bool = False) -> None:
        if isinstance(data, memoryview):
            view = data
        elif isinstance(data, (bytes, bytearray)):
            view = memoryview(data)
        else:
            raise TypeError("ByteReader needs bytes, bytearray or memoryview data")
        if view.ndim != 1 or view.itemsize != 1 or not view.c_contiguous:
            view = memoryview(view.tobytes())
        if not isinstance(base, int) or isinstance(base, bool) or base < 0:
            raise ValueError("the base address must be a non-negative integer")
        self._view = view
        self._base = base
        self._big = bool(big_endian)

    @property
    def base(self) -> int:
        return self._base

    @property
    def end(self) -> int:
        """One past the last readable address."""
        return self._base + len(self._view)

    @property
    def size(self) -> int:
        return len(self._view)

    @property
    def big_endian(self) -> bool:
        return self._big

    def has(self, address: int, size: int) -> bool:
        """Whether ``size`` bytes at ``address`` lie inside the buffer."""
        if not isinstance(address, int) or not isinstance(size, int) or size <= 0:
            return False
        return self._base <= address and address + size <= self._base + len(self._view)

    def _slice(self, address: int, size: int) -> memoryview:
        if not isinstance(address, int) or isinstance(address, bool):
            raise TypeError("addresses are integers")
        if size not in READ_SIZES:
            raise ParseError(f"cannot read {size!r} bytes as an integer (1, 2, 4 or 8)", address if address >= 0 else None)
        if address < 0:
            raise ParseError("negative address")
        offset = address - self._base
        if offset < 0 or offset + size > len(self._view):
            raise ParseError(f"{size} bytes are not readable", address)
        return self._view[offset:offset + size]

    def uint(self, address: int, size: int) -> int:
        """The unsigned ``size``-byte integer at ``address``."""
        return int.from_bytes(self._slice(address, size), "big" if self._big else "little", signed=False)

    def sint(self, address: int, size: int) -> int:
        """The two's complement ``size``-byte integer at ``address``."""
        return int.from_bytes(self._slice(address, size), "big" if self._big else "little", signed=True)

    def read(self, address: int, size: int, signed: bool = False) -> int:
        return self.sint(address, size) if signed else self.uint(address, size)
