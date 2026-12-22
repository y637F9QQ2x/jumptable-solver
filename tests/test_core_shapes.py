from __future__ import annotations

import pytest

from jumptable_solver.core import shapes
from jumptable_solver.core.errors import AnalysisCancelled, LimitError
from jumptable_solver.core.expr import load_extents
from jumptable_solver.core.idiom import format_idiom
from jumptable_solver.core.model import (CANCEL_POLL, MAX_CANDIDATES, MAX_ENTRIES, MAX_SHAPE_DECODES, ExprNode,
                                         Idiom, LoadExtent, Segment, SegmentMap, VRange)
from jumptable_solver.core.reader import ByteReader
from jumptable_solver.core.shapes import candidates, fit, suggest, with_count

from tables import AARCH64, ARM, MIPS, THUMB, X64, X86, aarch64_bytes, mips_big_endian, pack, thumb_tbb, x64_pic


def test_candidates_on_x86_64_put_absolute_first_and_try_both_signs():
    found = candidates(LoadExtent(0x402000, 4, 8), X64)
    assert [format_idiom(c) for c in found] == [
        "table=0x402000 count=8 size=4 unsigned kind=absolute base=table shift=0 first=0",
        "table=0x402000 count=8 size=4 signed kind=relative base=table shift=0 first=0",
        "table=0x402000 count=8 size=4 unsigned kind=relative base=table shift=0 first=0",
    ]
    with_bases = candidates(LoadExtent(0x402000, 4, 8), X64, image_base=0x400000, constants=(0x402000, 0x401000,
                                                                                             0x401000, 0x400000))
    assert [(c.base_mode, c.base) for c in with_bases[1:]] == [("table", 0), ("table", 0), ("explicit", 0x400000),
                                                               ("explicit", 0x400000), ("explicit", 0x401000),
                                                               ("explicit", 0x401000)]


def test_candidates_follow_the_instruction_alignment():
    aarch = candidates(LoadExtent(0x11000, 1, 6), AARCH64, constants=(0x10400,))
    assert {c.shift for c in aarch} == {0, 1, 2} and all(c.kind == "relative" for c in aarch)
    assert len(aarch) == 2 * 2 * 3
    thumb = candidates(LoadExtent(0x8104, 1, 5), THUMB, source=0x8100)
    assert {c.shift for c in thumb} == {0, 1} and {c.base_mode for c in thumb} == {"table", "pc"}
    eight = candidates(LoadExtent(0x1000, 8, 4), AARCH64)
    assert eight[0].kind == "absolute" and {c.shift for c in eight} == {0}
    assert candidates(LoadExtent(0x1000, 4, 4), MIPS)[0].kind == "absolute"
    assert candidates(LoadExtent(0x1000, 2, 4), X86)[0].kind == "relative"


def test_candidates_are_capped_and_skip_invalid_shapes():
    many = candidates(LoadExtent(0x1000, 1, 4), AARCH64, constants=tuple(range(0x2000, 0x2000 + 64 * 4, 4)))
    assert len(many) == MAX_CANDIDATES
    assert candidates(LoadExtent(0xFFFFFFF0, 4, 100), X86) == ()  # runs past the address space
    strided = candidates(LoadExtent(0x402208, 8, 4, stride=16), X64)
    assert strided[0] == Idiom(0x402208, 4, 8, kind="absolute", stride=16)


def test_fit_reproduces_known_targets_from_a_prefix():
    fixture = x64_pic()
    found = candidates(LoadExtent(fixture.table_base, 4, 8), fixture.arch)
    known = [0x401100, 0x401120, 0x401140, 0x401160]
    matches = fit(found, fixture.reader(), fixture.arch, known, None)
    assert [(m.signed, m.kind, count) for m, count in matches] == [(True, "relative", 4)]
    assert fit(found, fixture.reader(), fixture.arch, known, 4) == matches
    assert fit(found, fixture.reader(), fixture.arch, known, 5) == ()  # the fifth entry is a new target
    assert fit(found, fixture.reader(), fixture.arch, known, 3) == ()  # three entries cannot cover four targets
    assert fit(found, fixture.reader(), fixture.arch, [], None) == ()
    assert fit(found, fixture.reader(), fixture.arch, [0x999999], None) == ()
    assert fit(found, ByteReader(b"", 0), fixture.arch, known, None) == ()


def test_fit_with_known_count_beyond_the_candidate():
    fixture = x64_pic()
    found = candidates(LoadExtent(fixture.table_base, 4, 2), fixture.arch)
    assert fit(found, fixture.reader(), fixture.arch, [0x401100, 0x401120], 3) == ()


def test_fit_can_be_ambiguous():
    data = pack(0x10, 4) * 4
    found = (Idiom(0x1000, 4, 4, kind="relative", base_mode="explicit", base=0x2000),
             Idiom(0x1000, 4, 4, kind="relative", base_mode="explicit", base=0x2000, signed=True))
    matches = fit(found, ByteReader(data, 0x1000), X64, [0x2010], None)
    assert len(matches) == 2 and {count for _m, count in matches} == {1}


def test_fit_handles_pc_bases_and_thumb_targets():
    fixture = thumb_tbb()
    found = candidates(LoadExtent(fixture.table_base, 1, 5), fixture.arch, source=fixture.source)
    matches = fit(found, fixture.reader(), fixture.arch, [0x810A, 0x8110], None, source=fixture.source)
    assert matches and all(m.shift == 1 for m, _c in matches)
    assert fit(found, fixture.reader(), fixture.arch, [0x810A], None, source=None)[0][0].base_mode == "table"
    arm_like = (Idiom(0x9000, 1, 4, kind="absolute"),)
    assert fit(arm_like, ByteReader(pack(0x8301, 4), 0x9000), ARM, [0x8300], None) == ((arm_like[0], 1),)


def test_fit_and_suggest_poll_for_cancellation():
    fixture = x64_pic()
    found = candidates(LoadExtent(fixture.table_base, 4, 8), fixture.arch)
    with pytest.raises(AnalysisCancelled):
        fit(found, fixture.reader(), fixture.arch, [0x401100], None, should_cancel=lambda: True)
    with pytest.raises(AnalysisCancelled):
        suggest(found, fixture.reader(), fixture.arch, fixture.segments, None, should_cancel=lambda: True)


def test_suggest_finds_the_shape_whose_entries_are_all_code():
    fixture = x64_pic()
    found = candidates(LoadExtent(fixture.table_base, 4, 8), fixture.arch)
    guess = suggest(found, fixture.reader(), fixture.arch, fixture.segments, fixture.hull)
    assert guess is not None and guess.signed and guess.kind == "relative" and guess.base_mode == "table"
    fixture = aarch64_bytes()
    found = candidates(LoadExtent(fixture.table_base, 1, 6), fixture.arch, constants=(0x10400,))
    guess = suggest(found, fixture.reader(), fixture.arch, fixture.segments, fixture.hull)
    assert guess is not None and (guess.base, guess.shift, guess.signed) == (0x10400, 2, True)
    fixture = mips_big_endian()
    guess = suggest(candidates(LoadExtent(fixture.table_base, 4, 4), fixture.arch), fixture.reader(), fixture.arch,
                    fixture.segments, None)
    assert guess is not None and guess.kind == "absolute"


def test_suggest_gives_up_when_nothing_decodes_to_code():
    fixture = x64_pic()
    found = candidates(LoadExtent(fixture.table_base, 4, 8), fixture.arch)
    assert suggest(found, ByteReader(bytes(32), fixture.table_base), fixture.arch, fixture.segments,
                   fixture.hull) is None
    assert suggest(found, ByteReader(b"", 0), fixture.arch, fixture.segments, fixture.hull) is None
    assert suggest(found, fixture.reader(), fixture.arch, fixture.segments, (0x500000, 0x500010), slack=0) is None
    assert suggest(found, fixture.reader(), fixture.arch, fixture.segments, None,
                   other_starts=frozenset({0x401100})) is None
    pc_only = (Idiom(0x8104, 5, 1, kind="relative", base_mode="pc", shift=1),)
    assert suggest(pc_only, fixture.reader(), THUMB, fixture.segments, None, source=None) is None
    assert with_count(pc_only[0], 9).count == 9


def test_candidates_start_at_the_first_index_of_the_bound():
    found = candidates(LoadExtent(0x40200C, 4, 7, first_index=3), X64)
    assert found and {c.first_case for c in found} == {3}
    negative = candidates(LoadExtent(0x402000, 4, 5, first_index=-2), X64)
    assert {c.first_case for c in negative} == {-2}
    huge = candidates(LoadExtent(0x402000, 4, 5, first_index=1 << 63), X64)  # not a case value: entry 0 is case 0
    assert {c.first_case for c in huge} == {0}


def test_candidates_from_a_scaled_bound_start_at_the_guarded_case():
    # The bound of [0x402000 + (zx(x) << 2)] with x guarded to 3..9 and the shift ranged 12..36 (bytes).
    scaled = ExprNode("lsl", 8, None, (ExprNode("zx", 8, None, (ExprNode("var", 8, None, (), VRange(3, 9)),)),
                                       ExprNode("const", 1, 2)), VRange(12, 36, 4))
    tree = ExprNode("jump", 0, None, (ExprNode("load", 4, None, (ExprNode("add", 8, None, (
        ExprNode("const", 8, 0x402000), scaled)),)),))
    (extent,) = load_extents(tree, X64)
    found = candidates(extent, X64)
    assert found and {c.first_case for c in found} == {3} and {c.table for c in found} == {0x40200C}


def test_word_offsets_are_also_tried_in_instruction_units():
    found = candidates(LoadExtent(0x11000, 4, 6), AARCH64, constants=(0x10400,))
    relative = [c for c in found if c.kind == "relative"]
    assert {c.shift for c in relative} == {0, 2}
    assert [c.shift for c in relative[:2]] == [0, 2]  # the unshifted form first
    assert {c.shift for c in candidates(LoadExtent(0x11000, 4, 6), X64)} == {0}
    assert {c.shift for c in candidates(LoadExtent(0x11000, 4, 6), THUMB)} == {0}
    base = 0x10400
    words = [0x10404, 0x10488, 0x1050C, 0x103C4]  # unshifted, the offsets would give misaligned targets
    data = b"".join(pack((t - base) >> 2, 4, signed=True) for t in words)
    reader = ByteReader(data, 0x11000)
    segments = SegmentMap.build([Segment(0x10000, 0x11000, executable=True), Segment(0x11000, 0x12000)])
    guess = suggest(candidates(LoadExtent(0x11000, 4, 4), AARCH64, constants=(base,)), reader, AARCH64, segments,
                    (0x10000, 0x10FFF))
    assert guess is not None and (guess.base, guess.shift, guess.signed) == (base, 2, True)


def test_suggest_asks_the_view_whether_the_targets_are_code():
    fixture = x64_pic()
    found = candidates(LoadExtent(fixture.table_base, 4, 8), fixture.arch)
    asked = []

    def not_code(address, thumb):
        asked.append(address)
        return ("not in a code section", None) if address == 0x401140 else (None, None)

    assert suggest(found, fixture.reader(), fixture.arch, fixture.segments, fixture.hull, code_check=not_code) is None
    assert len(asked) == len(set(asked))  # each distinct target of a passing candidate is asked once
    doubt = suggest(found, fixture.reader(), fixture.arch, fixture.segments, fixture.hull,
                    code_check=lambda a, t: (None, "inside the instruction at 0x401000"))
    assert doubt is None
    fine = suggest(found, fixture.reader(), fixture.arch, fixture.segments, fixture.hull,
                   code_check=lambda a, t: (None, None))
    assert fine is not None and fine.signed
    other = frozenset({0x401100})
    assert suggest(found, fixture.reader(), fixture.arch, fixture.segments, None, other_starts=other) is None
    assert suggest(found, fixture.reader(), fixture.arch, fixture.segments, None, other_starts=other,
                   soft_starts=other) is not None
    many = candidates(LoadExtent(0x402000, 2, 600), X64)
    halves = ByteReader(b"".join(pack(i, 2) for i in range(600)), 0x402000)
    code = SegmentMap.build([Segment(0x402000, 0x403000, executable=True)])
    with pytest.raises(AnalysisCancelled):  # the fourth poll is in the code check of 600 distinct targets
        suggest(many, halves, X64, code, None, code_check=lambda a, t: (None, None),
                should_cancel=iter([False, False, False, True]).__next__)


#: Three shapes over eight entries that each decode inside the known targets (or code) up to the last entry.
BASES = (0x2000, 0x3000, 0x4000)
SPREAD = tuple(Idiom(0x1000, 8, 4, kind="relative", base_mode="explicit", base=base) for base in BASES)


def test_the_shape_search_reads_a_bounded_number_of_entries():
    assert MAX_SHAPE_DECODES == 2 * MAX_ENTRIES + MAX_CANDIDATES * CANCEL_POLL


def test_fit_refuses_tables_that_need_too_many_entry_reads(monkeypatch):
    # Every shape decodes every entry to a known target and never covers all three: 8 reads per shape.
    table = ByteReader(pack(0x10, 4) * 8, 0x1000)
    known = [base + 0x10 for base in BASES]
    monkeypatch.setattr(shapes, "MAX_SHAPE_DECODES", 24)
    assert fit(SPREAD, table, X64, known, None) == () and fit(SPREAD, table, X64, known, 8) == ()
    monkeypatch.setattr(shapes, "MAX_SHAPE_DECODES", 23)
    with pytest.raises(LimitError, match="more than 23 entry reads"):
        fit(SPREAD, table, X64, known, None)
    with pytest.raises(LimitError):
        fit(SPREAD, table, X64, known, 8)
    assert fit(SPREAD[:1], table, X64, known[:1], None) == ((SPREAD[0], 1),)  # one read is within any budget


def test_suggest_gives_up_after_too_many_entry_reads(monkeypatch):
    # The last entry decodes to code only from the third base: the first two shapes fail at their eighth read.
    table = ByteReader(pack(0x10, 4) * 7 + pack(0xA00, 4), 0x1000)
    code = SegmentMap.build([Segment(base, base + 0x800, executable=True) for base in BASES[:2]] +
                            [Segment(0x4000, 0x5000, executable=True)])
    monkeypatch.setattr(shapes, "MAX_SHAPE_DECODES", 24)
    assert suggest(SPREAD, table, X64, code, None) == SPREAD[2]
    monkeypatch.setattr(shapes, "MAX_SHAPE_DECODES", 23)
    assert suggest(SPREAD, table, X64, code, None) is None
    assert suggest(SPREAD[2:], table, X64, code, None) == SPREAD[2]


def test_candidates_never_give_case_values_past_the_signed_64_bit_range():
    from jumptable_solver.core.model import MAX_CASE, MIN_CASE
    assert shapes.cases_fit(MAX_CASE - 4, 5) and not shapes.cases_fit(MAX_CASE - 3, 5)
    assert shapes.cases_fit(MIN_CASE, 5) and not shapes.cases_fit(MIN_CASE - 1, 1)
    edge = candidates(LoadExtent(0x402000, 4, 5, first_index=MAX_CASE - 4), X64)
    assert edge and {c.first_case for c in edge} == {MAX_CASE - 4}
    over = candidates(LoadExtent(0x402000, 4, 5, first_index=MAX_CASE - 1), X64)  # would end past MAX_CASE
    assert over and {c.first_case for c in over} == {0}
    assert all(c.first_case + c.count - 1 <= MAX_CASE for c in over + edge)
