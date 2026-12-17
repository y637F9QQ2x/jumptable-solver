"""In-memory fixtures: jump tables laid out the way compilers emit them, and fake views, functions and IL.

Nothing here is read from disk: every byte is built with ``int.to_bytes``.
Each :class:`TableFixture` holds an idiom, the bytes it reads and the exact
case-to-target list it must decode to.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import binaryninja as bn

from jumptable_solver.core.idiom import parse_idiom
from jumptable_solver.core.model import ArchInfo, Idiom, Segment, SegmentMap, arch_profile
from jumptable_solver.core.reader import ByteReader

X64 = arch_profile("x86_64", 8, False, 1)
X86 = arch_profile("x86", 4, False, 1)
AARCH64 = arch_profile("aarch64", 8, False, 4)
ARM = arch_profile("armv7", 4, False, 4)
THUMB = arch_profile("thumb2", 4, False, 2)
MIPS = arch_profile("mips32", 4, True, 4)

RX = bn.SegmentFlag.SegmentReadable | bn.SegmentFlag.SegmentExecutable
RO = bn.SegmentFlag.SegmentReadable
RW = bn.SegmentFlag.SegmentReadable | bn.SegmentFlag.SegmentWritable


def pack(value: int, size: int, *, big: bool = False, signed: bool = False) -> bytes:
    return value.to_bytes(size, "big" if big else "little", signed=signed)


@dataclass
class TableFixture:
    name: str
    arch: ArchInfo
    idiom_text: str
    source: int
    table_base: int
    table_bytes: bytes
    expected: Tuple[Tuple[Optional[int], int], ...]  # (case value or None for the default, raw target)
    segments: SegmentMap
    hull: Tuple[int, int]
    value_base: int = 0
    value_bytes: Optional[bytes] = None

    @property
    def idiom(self) -> Idiom:
        return parse_idiom(self.idiom_text, source=self.source, arch=self.arch)

    def reader(self) -> ByteReader:
        return ByteReader(self.table_bytes, self.table_base, self.arch.big_endian)

    def values(self) -> Optional[ByteReader]:
        if self.value_bytes is None:
            return None
        return ByteReader(self.value_bytes, self.value_base, self.arch.big_endian)


def _segments(*spans: Tuple[int, int, bool, bool]) -> SegmentMap:
    return SegmentMap.build(Segment(start, end, True, writable, executable)
                            for start, end, executable, writable in spans)


def x64_pic() -> TableFixture:
    """GCC/Clang x86-64 PIC: signed rel32 offsets from the table (``movsxd; add; jmp``); cases 3 and 5 share."""
    table = 0x402000
    targets = [0x401100, 0x401120, 0x401140, 0x401160, 0x401180, 0x401160, 0x4011A0, 0x4011C0]
    data = b"".join(pack(t - table, 4, signed=True) for t in targets)
    expected = tuple((i, t) for i, t in enumerate(targets)) + ((None, 0x401400),)
    return TableFixture("x64_pic", X64, f"table={table:#x} count=8 size=4 signed kind=relative base=table shift=0 "
                        "first=0 default=0x401400", 0x401050, table, data, expected,
                        _segments((0x401000, 0x402000, True, False), (0x402000, 0x403000, False, False)),
                        (0x401000, 0x4013FF))


def x64_absolute() -> TableFixture:
    """Non-PIC x86-64: 8-byte absolute pointers."""
    table = 0x402100
    targets = [0x401200 + 0x10 * i for i in range(5)]
    data = b"".join(pack(t, 8) for t in targets)
    return TableFixture("x64_absolute", X64, f"table={table:#x} count=5 size=8 kind=absolute", 0x401050, table, data,
                        tuple(enumerate(targets)),
                        _segments((0x401000, 0x402000, True, False), (0x402000, 0x403000, False, False)),
                        (0x401000, 0x4013FF))


def msvc_two_level() -> TableFixture:
    """MSVC x64: 4-byte RVAs (base = image base) and a byte index table mapping cases 1 to 10 to 4 entries."""
    image = 0x140000000
    table = 0x140002000
    values = 0x140002020
    targets = [0x140001100, 0x140001140, 0x140001180, 0x1400011C0]
    index = [0, 1, 1, 2, 3, 3, 3, 0, 2, 1]
    data = b"".join(pack(t - image, 4) for t in targets)
    expected = tuple((1 + j, targets[i]) for j, i in enumerate(index))
    return TableFixture("msvc_two_level", X64, f"table={table:#x} count=4 size=4 unsigned kind=relative "
                        f"base={image:#x} shift=0 first=1 values={values:#x} vsize=1 vcount=10", 0x140001050, table,
                        data, expected,
                        _segments((0x140001000, 0x140002000, True, False), (0x140002000, 0x140003000, False, False)),
                        (0x140001000, 0x1400013FF), values, bytes(index))


def aarch64_bytes() -> TableFixture:
    """AArch64 GCC: signed byte offsets from an ``adr`` label, shifted left by 2 (targets before and after)."""
    base = 0x10400
    table = 0x11000
    targets = [0x103C0, 0x10400, 0x10420, 0x10440, 0x103E0, 0x10500]
    data = b"".join(pack((t - base) >> 2, 1, signed=True) for t in targets)
    return TableFixture("aarch64_bytes", AARCH64, f"table={table:#x} count=6 size=1 signed kind=relative "
                        f"base={base:#x} shift=2", 0x10300, table, data, tuple(enumerate(targets)),
                        _segments((0x10000, 0x11000, True, False), (0x11000, 0x12000, False, False)),
                        (0x10000, 0x10FFF))


def aarch64_halves() -> TableFixture:
    """AArch64: unsigned 2-byte offsets from an ``adr`` label, shifted left by 2."""
    base = 0x10400
    table = 0x11010
    targets = [0x10404 + 0x400 * i for i in range(5)]
    data = b"".join(pack((t - base) >> 2, 2) for t in targets)
    return TableFixture("aarch64_halves", AARCH64, f"table={table:#x} count=5 size=2 unsigned kind=relative "
                        f"base={base:#x} shift=2", 0x10300, table, data, tuple(enumerate(targets)),
                        _segments((0x10000, 0x12000, True, False), (0x12000, 0x13000, False, False)),
                        (0x10000, 0x11FFF))


def thumb_tbb() -> TableFixture:
    """Thumb-2 ``tbb [pc, r0]``: the byte table follows the instruction; targets = pc + 2 * entry, pc = jump + 4."""
    source = 0x8100
    table = source + 4
    targets = [0x810A, 0x8110, 0x8120, 0x810A, 0x8130]
    data = b"".join(pack((t - table) >> 1, 1) for t in targets)
    return TableFixture("thumb_tbb", THUMB, "tbb count=5", source, table, data, tuple(enumerate(targets)),
                        _segments((0x8000, 0x9000, True, False)), (0x8000, 0x8FFF))


def thumb_tbh() -> TableFixture:
    """Thumb-2 ``tbh [pc, r0, lsl #1]``: 2-byte entries."""
    source = 0x8200
    table = source + 4
    targets = [0x820A, 0x8300, 0x8402]
    data = b"".join(pack((t - table) >> 1, 2) for t in targets)
    return TableFixture("thumb_tbh", THUMB, "tbh count=3", source, table, data, tuple(enumerate(targets)),
                        _segments((0x8000, 0x9000, True, False)), (0x8000, 0x8FFF))


def arm_thumb_pointers() -> TableFixture:
    """ARM: absolute 4-byte pointers, two with bit 0 set (Thumb code)."""
    table = 0x9000
    targets = [0x8301, 0x8340, 0x8381]
    data = b"".join(pack(t, 4) for t in targets)
    return TableFixture("arm_thumb_pointers", ARM, f"table={table:#x} count=3 size=4 kind=absolute", 0x8050, table,
                        data, tuple(enumerate(targets)),
                        _segments((0x8000, 0x9000, True, False), (0x9000, 0xA000, False, False)), (0x8000, 0x8FFF))


def mips_big_endian() -> TableFixture:
    """MIPS big endian: absolute 4-byte pointers."""
    table = 0x401000
    targets = [0x400100 + 0x10 * i for i in range(4)]
    data = b"".join(pack(t, 4, big=True) for t in targets)
    return TableFixture("mips_big_endian", MIPS, f"table={table:#x} count=4 size=4 kind=absolute", 0x400050, table,
                        data, tuple(enumerate(targets)),
                        _segments((0x400000, 0x401000, True, False), (0x401000, 0x402000, False, False)),
                        (0x400000, 0x400FFF))


def strided_handlers() -> TableFixture:
    """A VM handler table: 16-byte elements (opcode, handler pointer at +8)."""
    table = 0x402200
    handlers = [0x401800 + 0x40 * i for i in range(4)]
    data = b"".join(pack(i, 8) + pack(h, 8) for i, h in enumerate(handlers))
    return TableFixture("strided_handlers", X64, f"table={table:#x} count=4 size=8 kind=absolute stride=16 offset=8",
                        0x401050, table, data, tuple(enumerate(handlers)),
                        _segments((0x401000, 0x402000, True, False), (0x402000, 0x403000, False, False)),
                        (0x401000, 0x4013FF))


def arm_branch_slots() -> TableFixture:
    """ARM ``add pc, pc, r0, lsl #2`` into a run of ``b`` instructions: the slots are the targets."""
    table = 0x8400
    return TableFixture("arm_branch_slots", ARM, f"table={table:#x} count=4 kind=slot stride=4", 0x83F8, table, b"",
                        tuple((i, table + 4 * i) for i in range(4)), _segments((0x8000, 0x9000, True, False)),
                        (0x8000, 0x8FFF))


def subtract_form() -> TableFixture:
    """32-bit x86: entries are subtracted from an explicit base."""
    base = 0x8048800
    table = 0x8049000
    targets = [0x8048700, 0x8048600, 0x8048500]
    data = b"".join(pack(base - t, 4) for t in targets)
    return TableFixture("subtract_form", X86, f"table={table:#x} count=3 size=4 kind=relative base={base:#x} sub",
                        0x8048400, table, data, tuple(enumerate(targets)),
                        _segments((0x8048000, 0x8049000, True, False), (0x8049000, 0x804A000, False, False)),
                        (0x8048000, 0x8048FFF))


FIXTURES = (x64_pic, x64_absolute, msvc_two_level, aarch64_bytes, aarch64_halves, thumb_tbb, thumb_tbh,
            arm_thumb_pointers, mips_big_endian, strided_handlers, arm_branch_slots, subtract_form)


# --------------------------------------------------------------------------- fake views, functions and IL


class IL:
    """Builds SSA MLIL expressions of the fake API."""

    def __init__(self) -> None:
        self.function = bn.MediumLevelILFunction()

    def op(self, name: str, size: int = 8, values=None, **operands) -> bn.MediumLevelILInstruction:
        return bn.MediumLevelILInstruction(bn.MediumLevelILOperation[name], size, self.function, values, **operands)

    def const(self, value: int, size: int = 8, values=None) -> bn.MediumLevelILInstruction:
        return self.op("MLIL_CONST_PTR", size, values, constant=value)

    def var(self, name: str, version: int, size: int = 8, values=None) -> bn.MediumLevelILInstruction:
        return self.op("MLIL_VAR_SSA", size, values, src=bn.SSAVariable(name, version))

    def define(self, name: str, version: int, src) -> bn.SSAVariable:
        variable = bn.SSAVariable(name, version)
        self.function.define(variable, self.op("MLIL_SET_VAR_SSA", 8, dest=variable, src=src))
        return variable

    def phi(self, name: str, version: int, *sources: Tuple[str, int]) -> bn.SSAVariable:
        variable = bn.SSAVariable(name, version)
        self.function.define(variable, self.op("MLIL_VAR_PHI", 8, dest=variable,
                                               src=[bn.SSAVariable(n, v) for n, v in sources]))
        return variable


def unsigned(start: int, end: int, step: int = 1) -> bn.PossibleValueSet:
    return bn.PossibleValueSet.unsigned_range_value([bn.ValueRange(start, end, step)])


def rel32_jump(table: int, count: int, *, resolved: bool, index_values=None, address_values=None,
               size: int = 4) -> bn.MediumLevelILInstruction:
    """``rdx = &table; rax2 = sx([rdx + (rax1 << 2)]); jump(rax2 + rdx)`` with the guard's range on ``rax1``."""
    il = IL()
    il.define("rdx", 1, il.const(table))
    index = il.var("rax", 1, values=index_values if index_values is not None else unsigned(0, count - 1))
    shift = {1: 0, 2: 1, 4: 2, 8: 3}[size]
    address = il.op("MLIL_ADD", values=address_values, left=il.var("rdx", 1),
                    right=il.op("MLIL_LSL", left=index, right=il.op("MLIL_CONST", 1, constant=shift)))
    il.define("rax", 2, il.op("MLIL_SX", src=il.op("MLIL_LOAD_SSA", size, src=address)))
    dest = il.op("MLIL_ADD", left=il.var("rax", 2), right=il.var("rdx", 1))
    return il.op("MLIL_JUMP_TO" if resolved else "MLIL_JUMP", 0, dest=dest)


@dataclass
class ViewFixture:
    view: bn.BinaryView
    function: bn.Function
    source: int
    table: int
    targets: List[int]
    arch: bn.Architecture
    extra: Dict[str, object] = field(default_factory=dict)


def make_view(arch: bn.Architecture, start: int, size: int, segments: Sequence[Tuple[int, int, int]],
              writes: Sequence[Tuple[int, bytes]] = (), filename: str = "fixture.bin") -> bn.BinaryView:
    data = bytearray(size)
    for address, blob in writes:
        data[address - start:address - start + len(blob)] = blob
    return bn.BinaryView(bytes(data), start=start, arch=arch,
                         segments=[bn.Segment(s, length, flags) for s, length, flags in segments], filename=filename)


def x64_arch() -> bn.Architecture:
    return bn.Architecture("x86_64", 8, bn.Endianness.LittleEndian, 1)


def pic_view(*, count: int = 8, known: Optional[int] = None, resolved: bool = False, intruder: bool = False,
             user_intruder: bool = False, typed: bool = False, index_values=None, address_values=None,
             filename: str = "pic.bin") -> ViewFixture:
    """An x86-64 PIC switch: function 0x401000-0x401400, jump at 0x401050, rel32 table at 0x402000.

    ``resolved`` gives Binary Ninja's auto targets from the first ``known``
    entries (all by default); ``intruder`` puts an auto data variable at the
    first entry Binary Ninja does not use (#8672); ``typed`` types Binary
    Ninja's table as an int32 array of ``known`` entries.
    """
    arch = x64_arch()
    table = 0x402000
    targets = [0x401100 + 0x20 * i for i in range(count)]
    data = b"".join(pack(t - table, 4, signed=True) for t in targets)
    view = make_view(arch, 0x400000, 0x4000, [(0x400000, 0x1000, RO), (0x401000, 0x1000, RX),
                                              (0x402000, 0x1000, RO), (0x403000, 0x1000, RW)],
                     [(table, data)], filename)
    function = view.add_fake_function(0x401000, 0x401400)
    function.add_block(0x401000, 0x401040)
    function.add_block(0x401040, 0x401058)
    source = 0x401050
    jump = rel32_jump(table, count, resolved=resolved, index_values=index_values, address_values=address_values)
    function.llil[source] = bn.LowLevelILInstruction(bn.LowLevelILOperation.LLIL_JUMP_TO if resolved else
                                                     bn.LowLevelILOperation.LLIL_JUMP, source, jump)
    known = count if known is None else known
    if resolved:
        function.add_auto_branches(source, targets[:known])
    else:
        function.unresolved.append((arch, source))
    if intruder:
        view.define_auto_data_var(table + 4 * known, bn.Type.int(4, True))
    if user_intruder:
        view.define_user_data_var(table + 4 * known, bn.Type.int(4, True))
    if typed:
        view.define_auto_data_var(table, bn.Type.array(bn.Type.int(4, True), known))
    return ViewFixture(view, function, source, table, targets, arch)


def fixture_view(fixture: TableFixture) -> ViewFixture:
    """A fake view holding ``fixture``'s table (and value table) with an unresolved jump at its source.

    The jump's function covers the fixture's hull; Thumb-2 fixtures get a
    Thumb function inside an ARM view.  ``extra["expected"]`` is the set of
    ``(architecture name, address)`` branches the idiom must produce.
    """
    info = fixture.arch
    endianness = bn.Endianness.BigEndian if info.big_endian else bn.Endianness.LittleEndian
    thumb = info.name.startswith("thumb")
    view_arch = bn.Architecture("armv7" if thumb else info.name, info.address_size, endianness,
                                4 if thumb else info.alignment)
    source_arch = bn.Architecture(info.name, info.address_size, endianness, info.alignment) if thumb else view_arch
    if thumb:
        view_arch.thumb = source_arch
    spans = [(s.start, s.end, s.executable, s.writable) for s in fixture.segments.segments]
    start = min(s for s, _e, _x, _w in spans)
    end = max(e for _s, e, _x, _w in spans)
    writes = [(fixture.table_base, fixture.table_bytes)] if fixture.table_bytes else []
    if fixture.value_bytes is not None:
        writes.append((fixture.value_base, fixture.value_bytes))
    flags = [(s, e - s, (RX if x else RO) | (bn.SegmentFlag.SegmentWritable if w else 0)) for s, e, x, w in spans]
    view = make_view(view_arch, start, end - start, flags, writes, f"{fixture.name}.bin")
    function = view.add_fake_function(fixture.hull[0], fixture.hull[1] + 1, arch=source_arch)
    function.add_block(fixture.source - 8, fixture.source + 4, source_arch)
    function.llil[fixture.source] = bn.LowLevelILInstruction(bn.LowLevelILOperation.LLIL_JUMP, fixture.source, None)
    function.unresolved.append((source_arch, fixture.source))
    expected = set()
    for _case, target in fixture.expected:
        if info.interworking and target & 1 and not thumb:
            expected.add(("thumb2", target & ~1))
        else:
            expected.add((info.name, target & info.mask))
    return ViewFixture(view, function, fixture.source, fixture.table_base, [t for _c, t in fixture.expected],
                       source_arch, {"expected": expected})


def tbb_view(*, filename: str = "thumb.bin") -> ViewFixture:
    """A Thumb-2 ``tbb`` switch with an ARM architecture that interworks with it; unresolved, no IL bound."""
    arm = bn.Architecture("armv7", 4, bn.Endianness.LittleEndian, 4)
    thumb = bn.Architecture("thumb2", 4, bn.Endianness.LittleEndian, 2)
    arm.thumb = thumb
    source = 0x8100
    table = source + 4
    targets = [0x810A, 0x8110, 0x8120, 0x810A, 0x8130]
    data = b"".join(pack((t - table) >> 1, 1) for t in targets)
    view = make_view(arm, 0x8000, 0x2000, [(0x8000, 0x1000, RX), (0x9000, 0x1000, RO)], [(table, data)], filename)
    function = view.add_fake_function(0x8000, 0x8400, arch=thumb)
    function.add_block(0x80F0, 0x8104, thumb)
    function.llil[source] = bn.LowLevelILInstruction(bn.LowLevelILOperation.LLIL_JUMP, source, None)
    function.unresolved.append((thumb, source))
    return ViewFixture(view, function, source, table, targets, thumb, {"arm": arm})
