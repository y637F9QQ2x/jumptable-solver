from __future__ import annotations

import pytest

from jumptable_solver.core.errors import ParseError
from jumptable_solver.core.reader import READ_SIZES, ByteReader


def test_reads_every_size_in_both_byte_orders():
    data = bytes(range(1, 17))
    little = ByteReader(data, 0x1000)
    big = ByteReader(bytearray(data), 0x1000, big_endian=True)
    for size in READ_SIZES:
        raw = data[2:2 + size]
        assert little.uint(0x1002, size) == int.from_bytes(raw, "little")
        assert big.uint(0x1002, size) == int.from_bytes(raw, "big")
    assert little.base == 0x1000 and little.end == 0x1010 and little.size == 16 and not little.big_endian
    assert big.big_endian


def test_signed_reads_and_the_read_helper():
    reader = ByteReader(b"\xff\xfe\x80\x00\x00\x00\x00\x80", 0)
    assert reader.sint(0, 1) == -1 and reader.uint(0, 1) == 0xFF
    assert reader.sint(0, 2) == -257 and reader.read(0, 2, True) == -257 and reader.read(0, 2) == 0xFEFF
    assert reader.sint(0, 8) < 0 and reader.uint(4, 4) == 0x80000000


def test_out_of_bounds_reads_raise_parse_errors():
    reader = ByteReader(b"\x00" * 8, 0x100)
    for address, size in ((0xFF, 1), (0x105, 4), (0x108, 1), (0x100, 3), (0x100, 0), (0x100, 16), (-1, 1)):
        with pytest.raises(ParseError):
            reader.uint(address, size)
    assert not reader.has(0xFF, 1) and not reader.has(0x105, 4) and not reader.has(0x100, 0)
    assert not reader.has("x", 1) and reader.has(0x104, 4)


def test_memoryviews_are_accepted_and_reshaped():
    reader = ByteReader(memoryview(b"\x01\x02\x03\x04"), 0)
    assert reader.uint(0, 4) == 0x04030201
    shaped = memoryview(bytearray(b"\x01\x00\x02\x00")).cast("H")
    assert ByteReader(shaped, 0).uint(0, 2) == 1
    sliced = memoryview(b"abcdefgh")[::2]
    assert ByteReader(sliced, 0).uint(0, 4) == int.from_bytes(b"aceg", "little")


def test_argument_errors():
    with pytest.raises(TypeError):
        ByteReader("text", 0)
    with pytest.raises(ValueError):
        ByteReader(b"", -1)
    with pytest.raises(ValueError):
        ByteReader(b"", True)
    with pytest.raises(TypeError):
        ByteReader(b"\x00", 0).uint(0.5, 1)
