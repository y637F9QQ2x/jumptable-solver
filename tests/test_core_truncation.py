from __future__ import annotations

import dataclasses

import pytest

from jumptable_solver.core import shapes
from jumptable_solver.core.errors import AnalysisCancelled
from jumptable_solver.core.idiom import format_idiom
from jumptable_solver.core.model import ExprNode, ResolvedSite, Segment, SegmentMap, Site, TableVar, VRange
from jumptable_solver.core.reader import ByteReader
from jumptable_solver.core.truncation import check_truncation, plan, value_table

from tables import AARCH64, X64, pack

TABLE = 0x402000
SEGMENTS = SegmentMap.build([Segment(0x401000, 0x402000, executable=True), Segment(0x402000, 0x403000)])
SITE = Site("x86_64", 0x401050, 0x401000)


def const(value: int) -> ExprNode:
    return ExprNode("const", 8, value)


def rel32_tree(count: int, table: int = TABLE, *, address_range: VRange = None) -> ExprNode:
    index = ExprNode("var", 8, None, (), VRange(0, count - 1))
    address = ExprNode("add", 8, None, (ExprNode("var", 8, None, (const(table),)),
                                        ExprNode("lsl", 8, None, (index, ExprNode("const", 1, 2)))), address_range)
    load = ExprNode("load", 4, None, (address,))
    return ExprNode("jump", 0, None, (ExprNode("add", 8, None, (ExprNode("sx", 8, None, (load,)), const(table))),))


def targets(count: int):
    return [0x401100 + 0x20 * i for i in range(count)]


def reader(values, table: int = TABLE) -> ByteReader:
    return ByteReader(b"".join(pack(t - table, 4, signed=True) for t in values), table)


def site(known: int, count: int = 12, **fields) -> ResolvedSite:
    base = dict(site=SITE, auto_targets=frozenset(targets(count)[:known]), tree=rel32_tree(count),
                hull=(0x401000, 0x4013FF), image_base=0x400000)
    base.update(fields)
    return ResolvedSite(**base)


def test_the_8672_reproduction_is_repairable():
    finding = check_truncation(site(5, next_data_var=TABLE + 20, data_var_starts=(TABLE + 20, TABLE + 36)),
                               reader(targets(12)), X64, SEGMENTS)
    assert finding.status == "repairable", finding.reason
    assert (finding.known_count, finding.extent_count) == (5, 12)
    assert finding.extra_targets == tuple(targets(12)[5:])
    assert finding.targets == tuple(targets(12))
    assert finding.intruders == (TABLE + 20, TABLE + 36)
    assert format_idiom(finding.idiom) == ("table=0x402000 count=12 size=4 signed kind=relative base=table shift=0 "
                                           "first=0")
    assert "5 of 12 entries" in finding.reason


def test_known_count_from_the_typed_table_and_the_prefix():
    typed = TableVar(TABLE, 4, True, 5, False)
    finding = check_truncation(site(5, table_var=typed), reader(targets(12)), X64, SEGMENTS)
    assert finding.status == "repairable" and finding.known_count == 5 and finding.intruders == ()
    prefix = check_truncation(site(5), reader(targets(12)), X64, SEGMENTS)
    assert prefix.status == "repairable" and prefix.known_count == 5
    other = TableVar(TABLE, 8, False, 2, True)  # another element size: not Binary Ninja's table
    assert check_truncation(site(5, table_var=other), reader(targets(12)), X64, SEGMENTS).known_count == 5


def test_the_intruder_is_reported_even_when_it_is_only_the_next_data_variable():
    finding = check_truncation(site(5, next_data_var=TABLE + 20), reader(targets(12)), X64, SEGMENTS)
    assert finding.intruders == (TABLE + 20,)


def test_complete_tables():
    full = TableVar(TABLE, 4, True, 12, False)
    finding = check_truncation(site(12, table_var=full), reader(targets(12)), X64, SEGMENTS)
    assert finding.status == "complete" and "already spans" in finding.reason
    padded = targets(5) + [targets(5)[0]] * 7  # default padding: the extra entries repeat known targets
    finding = check_truncation(site(5, auto_targets=frozenset(targets(5))), reader(padded), X64, SEGMENTS)
    assert finding.status == "complete" and "repeat" in finding.reason
    exact = check_truncation(site(12), reader(targets(12)), X64, SEGMENTS)
    assert exact.status == "complete"


def test_unchecked_sites():
    assert check_truncation(site(5, tree=None), reader(targets(12)), X64, SEGMENTS).status == "unchecked"
    broken = check_truncation(site(5, tree=ExprNode("mystery")), reader(targets(12)), X64, SEGMENTS)
    assert broken.status == "unchecked" and "could not be read" in broken.reason
    unbounded = ExprNode("jump", 0, None, (ExprNode("load", 4, None, (ExprNode("var"),)),))
    finding = check_truncation(site(5, tree=unbounded), reader(targets(12)), X64, SEGMENTS)
    assert finding.status == "unchecked" and "Specify Switch Idiom" in finding.reason
    one = check_truncation(site(1), reader(targets(12)), X64, SEGMENTS)
    assert one.status == "unchecked" and "fewer than two" in one.reason and one.extent_count == 12


def test_rejected_sites():
    over = check_truncation(site(5), reader(targets(12)), X64, SEGMENTS, max_entries=10)
    assert over.status == "rejected" and "maxEntries" in over.reason
    scrambled = check_truncation(site(5), reader(list(reversed(targets(12)))), X64, SEGMENTS)
    assert scrambled.status == "rejected" and "no table shape reproduces" in scrambled.reason
    bad_extra = targets(5) + [0x402100] + targets(12)[6:]  # a target inside the (non-executable) table section
    finding = check_truncation(site(5), reader(bad_extra), X64, SEGMENTS)
    assert finding.status == "rejected" and "fail validation" in finding.reason and "0x402100" in finding.reason
    assert finding.extra_targets and finding.idiom is not None
    data = b"".join(pack(t - TABLE, 4, signed=True) for t in targets(12))
    short = check_truncation(site(5), ByteReader(data[:30], TABLE), X64, SEGMENTS)
    assert short.status == "rejected" and "could not be read" in short.reason


def test_agreeing_fits_are_not_ambiguous():
    # Small positive offsets from the image base decode the same signed or unsigned: two shapes fit and agree.
    data = b"".join(pack(v, 4) for v in (0, 0x10, 0x20, 0x30))
    tree = ExprNode("jump", 0, None, (ExprNode("add", 8, None, (
        ExprNode("load", 4, None, (ExprNode("add", 8, None, (const(TABLE), ExprNode(
            "lsl", 8, None, (ExprNode("var", 8, None, (), VRange(0, 3)), ExprNode("const", 1, 2))))),)),
        const(0x401100))),))
    known = frozenset({0x401100, 0x401110})
    resolved = ResolvedSite(SITE, known, tree, next_data_var=TABLE + 8, image_base=0x401100)
    finding = check_truncation(resolved, ByteReader(data, TABLE), X64,
                               SegmentMap.build([Segment(0x401000, 0x402000, executable=True)]))
    assert finding.status == "repairable" and finding.extra_targets == (0x401120, 0x401130)


def test_disagreeing_fits_are_ambiguous():
    # Signed and unsigned single-byte offsets agree on the known prefix and disagree past it.
    tree = ExprNode("jump", 0, None, (ExprNode("add", 8, None, (
        ExprNode("load", 1, None, (ExprNode("add", 8, None, (const(TABLE), ExprNode(
            "var", 8, None, (), VRange(0, 3)))),)), const(0x401800))),))
    data = bytes([0x00, 0x10, 0xF0, 0x20])
    known = frozenset({0x401800, 0x401810})
    resolved = ResolvedSite(SITE, known, tree, next_data_var=TABLE + 2, image_base=0x401800)
    segments = SegmentMap.build([Segment(0x401000, 0x402000, executable=True)])
    finding = check_truncation(resolved, ByteReader(data, TABLE), X64, segments)
    assert finding.status == "rejected" and "ambiguous" in finding.reason


def test_huge_extents_are_rejected_without_reading():
    index = ExprNode("var", 8, None, (), VRange(0, 2000))
    tree = ExprNode("jump", 0, None, (ExprNode("load", 8, None, (ExprNode("add", 8, None, (
        const(TABLE), ExprNode("mul", 8, None, (index, const(4096))))),)),))
    finding = check_truncation(ResolvedSite(SITE, frozenset({0x401100, 0x401120}), tree), ByteReader(b"", 0), X64,
                               SEGMENTS)
    assert finding.status == "rejected" and "bytes" in finding.reason


def test_cancellation_reaches_the_fit():
    with pytest.raises(AnalysisCancelled):
        check_truncation(site(5), reader(targets(12)), X64, SEGMENTS, should_cancel=lambda: True)


def test_shapes_that_take_too_many_entry_reads_are_rejected(monkeypatch):
    # Seven shapes: absolute, then signed and unsigned offsets from the table, the image base and the scale
    # constant 2. The signed one from the table takes five reads to cover Binary Ninja's five targets; each other
    # shape fails at its first read: eleven reads in all.
    monkeypatch.setattr(shapes, "MAX_SHAPE_DECODES", 11)
    assert check_truncation(site(5), reader(targets(12)), X64, SEGMENTS).status == "repairable"
    monkeypatch.setattr(shapes, "MAX_SHAPE_DECODES", 10)
    assert check_truncation(site(5), reader(targets(12)), X64, SEGMENTS).status == "rejected"
    monkeypatch.setattr(shapes, "MAX_SHAPE_DECODES", 4)
    finding = check_truncation(site(5), reader(targets(12)), X64, SEGMENTS)
    assert finding.status == "rejected" and finding.extent_count == 12 and finding.idiom is None
    assert "too many table shapes decode to Binary Ninja's 5 targets" in finding.reason
    assert "more than 4 entry reads" in finding.reason


def test_plan_picks_the_outermost_bounded_load():
    assert plan(None, X64) is None
    assert plan(rel32_tree(7), X64).count == 7
    assert plan(ExprNode("jump", 0, None, (ExprNode("var"),)), X64) is None
    clamped = rel32_tree(12, address_range=VRange(TABLE, TABLE + 16, 4))
    assert plan(clamped, X64).count == 12
    assert dataclasses.replace(site(5), hull=(0, 1)).hull == (0, 1)


def _msvc_tree(index_range=None) -> ExprNode:
    """MSVC two-level: jump(image + zx(load4(table + zx(load1(values + index)) << 2)))."""
    index = ExprNode("var", 8, None, (), index_range)
    inner = ExprNode("load", 1, None, (ExprNode("add", 8, None, (const(0x140002020), index)),), None)
    scaled = ExprNode("lsl", 8, None, (ExprNode("zx", 8, None, (inner,)), ExprNode("const", 1, 2)))
    outer = ExprNode("load", 4, None, (ExprNode("add", 8, None, (const(0x140002000), scaled)),))
    return ExprNode("jump", 0, None, (ExprNode("add", 8, None, (ExprNode("zx", 8, None, (outer,)),
                                                                   const(0x140000000))),))


def test_a_value_table_is_never_taken_for_the_jump_table():
    tree = _msvc_tree(VRange(0, 9))  # only the value table load has a bound (no range on the loaded byte)
    assert plan(tree, X64) is None
    hint = value_table(tree, X64)
    assert (hint.table, hint.entry_size, hint.count) == (0x140002020, 1, 10)
    resolved = ResolvedSite(SITE, frozenset({0x140001100, 0x140001140}), tree)
    finding = check_truncation(resolved, ByteReader(b"", 0), X64, SEGMENTS)
    assert finding.status == "unchecked" and "no bound for the jump table" in finding.reason
    assert value_table(rel32_tree(8), X64) is None and value_table(None, X64) is None
    assert value_table(ExprNode("jump", 0, None, (ExprNode("var"),)), X64) is None
    assert value_table(_msvc_tree(), X64) is None


def _two_tables(guard: VRange, definition: VRange = None) -> ExprNode:
    """switch (x & 0xf): the index variable's definition carries ``definition``, its use ``guard``."""
    byte = ExprNode("var", 8, None, (), definition)
    index = ExprNode("var", 8, None, (byte,), guard)
    address = ExprNode("add", 8, None, (ExprNode("var", 8, None, (const(TABLE),)),
                                        ExprNode("lsl", 8, None, (index, ExprNode("const", 1, 2)))))
    load = ExprNode("load", 4, None, (address,))
    return ExprNode("jump", 0, None, (ExprNode("add", 8, None, (ExprNode("sx", 8, None, (load,)), const(TABLE))),))


def test_adjacent_tables_are_never_repaired_into_each_other():
    # Two GCC rel32 tables back to back: A (8 entries, typed by Binary Ninja) and B right after it.
    second = [0x401800 + 0x20 * i for i in range(8)]
    data = b"".join(pack(t - TABLE, 4, signed=True) for t in targets(8)) + \
        b"".join(pack(t - (TABLE + 0x20), 4, signed=True) for t in second)
    typed = TableVar(TABLE, 4, True, 8, False)
    narrow = _two_tables(VRange(0, 7), VRange(0, 15))  # the guard narrows the masked index: 8 entries
    finding = check_truncation(site(8, tree=narrow, table_var=typed, next_data_var=TABLE + 0x20,
                                    data_var_starts=(TABLE + 0x20,)), ByteReader(data, TABLE), X64, SEGMENTS)
    assert finding.status == "complete"
    wide = _two_tables(VRange(0, 15))  # a bound that is wrong: table B is an array of its own
    finding = check_truncation(site(8, tree=wide, table_var=typed, next_data_var=TABLE + 0x20,
                                    data_var_starts=(TABLE + 0x20,), foreign_vars=(TABLE + 0x20,)),
                               ByteReader(data, TABLE), X64, SEGMENTS)
    assert finding.status == "rejected" and "object of its own" in finding.reason and "0x402020" in finding.reason
    outside = check_truncation(site(5, next_data_var=TABLE + 20, foreign_vars=(TABLE + 0x1000,)),
                               reader(targets(12)), X64, SEGMENTS)
    assert outside.status == "repairable"  # an object outside the bound does not matter


def test_a_guarded_byte_table_followed_by_other_bytes_is_complete():
    # AArch64 ldrb [x9, x8] (the index added unscaled) with x8 guarded to 0..7 at the use and masked to 0..15 at
    # its definition: Binary Ninja's 8 targets are the whole table, and the 8 bytes after it (which would decode to
    # plausible code) are not entries.
    base, table = 0x10400, 0x11000
    index = ExprNode("var", 8, None, (ExprNode("other", 8, None, (), VRange(0, 15)),), VRange(0, 7))
    load = ExprNode("load", 1, None, (ExprNode("add", 8, None, (const(table), index)),))
    tree = ExprNode("jump", 0, None, (ExprNode("add", 8, None, (
        ExprNode("var", 8, None, (const(base),)),
        ExprNode("lsl", 8, None, (ExprNode("sx", 8, None, (load,)), ExprNode("const", 1, 2))))),))
    entries = bytes(range(1, 9)) + bytes(range(0x30, 0x38))
    known = frozenset(base + 4 * value for value in entries[:8])
    segments = SegmentMap.build([Segment(0x10000, 0x11000, executable=True), Segment(0x11000, 0x12000)])
    resolved = ResolvedSite(Site("aarch64", 0x10300, 0x10000), known, tree, hull=(0x10000, 0x10FFF),
                            image_base=0x10000)
    assert plan(tree, AARCH64).count == 8
    finding = check_truncation(resolved, ByteReader(entries, table), AARCH64, segments)
    assert finding.status == "complete" and finding.extra_targets == () and finding.extent_count == 8


def test_new_targets_must_be_code_for_a_repair():
    def not_code(address, thumb):
        return ("not in a code section", None) if address == targets(12)[7] else (None, None)

    finding = check_truncation(site(5, next_data_var=TABLE + 20), reader(targets(12)), X64, SEGMENTS,
                               code_check=not_code)
    assert finding.status == "rejected" and "not in a code section" in finding.reason
    assert finding.verdicts and not all(v.ok for v in finding.verdicts)

    def inside(address, thumb):
        return None, "inside the instruction at 0x401000"

    doubted = check_truncation(site(5, next_data_var=TABLE + 20), reader(targets(12)), X64, SEGMENTS,
                               code_check=inside)
    assert doubted.status == "rejected" and "inside the instruction" in doubted.reason
    fine = check_truncation(site(5, next_data_var=TABLE + 20), reader(targets(12)), X64, SEGMENTS,
                            code_check=lambda a, t: (None, None))
    assert fine.status == "repairable" and len(fine.verdicts) == 7 and all(v.ok for v in fine.verdicts)


def test_case_blocks_that_became_functions_only_warn():
    orphan = targets(12)[6]
    blocked = check_truncation(site(5, next_data_var=TABLE + 20, other_starts=frozenset({orphan})),
                               reader(targets(12)), X64, SEGMENTS)
    assert blocked.status == "rejected" and "start of another function" in blocked.reason
    finding = check_truncation(site(5, next_data_var=TABLE + 20, other_starts=frozenset({orphan}),
                                    soft_starts=frozenset({orphan})), reader(targets(12)), X64, SEGMENTS)
    assert finding.status == "repairable"
    (warned,) = [v for v in finding.verdicts if v.warnings]
    assert warned.target == orphan and "nothing else calls" in warned.warnings[0]


def test_too_many_data_variables_inside_the_bound_are_named_as_such():
    inside = tuple(TABLE + 0x20 + 4 * i for i in range(6))
    checked, unchecked = inside[:2], inside[2:]
    crowded = check_truncation(site(5, data_var_starts=inside, foreign_vars=unchecked, unchecked_vars=unchecked),
                               reader(targets(12)), X64, SEGMENTS)
    assert crowded.status == "rejected" and crowded.extent_count == 12
    assert crowded.reason == ("more than 2 data variables inside Binary Ninja's bound, too many to check whether "
                              "each is an object of its own; the bound may be wrong")
    assert "the data variable at" not in crowded.reason
    named = check_truncation(site(5, data_var_starts=inside, foreign_vars=(checked[1],) + unchecked,
                                  unchecked_vars=unchecked), reader(targets(12)), X64, SEGMENTS)
    assert named.status == "rejected" and f"the data variable at {checked[1]:#x}" in named.reason
    outside = check_truncation(site(5, foreign_vars=(TABLE + 0x1000,), unchecked_vars=(TABLE + 0x1000,)),
                               reader(targets(12)), X64, SEGMENTS)
    assert outside.status == "repairable"  # unchecked variables outside the bound do not matter either
