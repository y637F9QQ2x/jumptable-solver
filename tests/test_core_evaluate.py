from __future__ import annotations

import dataclasses

import pytest

from jumptable_solver.core.errors import AnalysisCancelled, LimitError, ParseError
from jumptable_solver.core.evaluate import case_label, case_labels, entry_target, evaluate, offset_base
from jumptable_solver.core.idiom import parse_idiom
from jumptable_solver.core.model import Idiom
from jumptable_solver.core.reader import ByteReader

from tables import ARM, FIXTURES, X64, X86, msvc_two_level, pack, thumb_tbb, x64_pic


@pytest.mark.parametrize("make", FIXTURES, ids=lambda f: f.__name__)
def test_every_fixture_decodes_to_its_exact_cases(make):
    fixture = make()
    resolution = evaluate(fixture.idiom, fixture.reader(), fixture.values(), fixture.arch, fixture.source)
    assert [(c.value, c.target) for c in resolution.cases] == list(fixture.expected)
    assert resolution.problems == ()
    assert resolution.targets == tuple(dict.fromkeys(t for _v, t in fixture.expected))


def test_duplicates_are_merged_but_every_case_keeps_its_row():
    fixture = x64_pic()
    resolution = evaluate(fixture.idiom, fixture.reader(), None, fixture.arch, fixture.source)
    assert len(resolution.cases) == 9 and len(resolution.targets) == 8
    labels = dict(case_labels(resolution))
    assert labels[0x401160] == "case 3, 5" and labels[0x401400] == "default" and labels[0x401100] == "case 0"


def test_the_msvc_value_table_labels():
    fixture = msvc_two_level()
    resolution = evaluate(fixture.idiom, fixture.reader(), fixture.values(), fixture.arch, fixture.source)
    labels = dict(case_labels(resolution))
    assert labels[0x140001100] == "case 1, 8" and labels[0x1400011C0] == "case 5 to 7"
    assert labels[0x140001140] == "case 2, 3, 10"


def test_short_reads_become_problems_not_exceptions():
    fixture = x64_pic()
    short = ByteReader(fixture.table_bytes[:13], fixture.table_base)
    resolution = evaluate(fixture.idiom, short, None, fixture.arch, fixture.source)
    assert [p.entry for p in resolution.problems] == [3, 4, 5, 6, 7]
    assert resolution.problems[0].case == 3 and "could not be read" in resolution.problems[0].reason
    assert len(resolution.cases) == 4  # three entries and the default
    nothing = evaluate(fixture.idiom, None, None, fixture.arch, fixture.source)
    assert len(nothing.problems) == 8 and [c.value for c in nothing.cases] == [None]


def test_value_table_problems():
    fixture = msvc_two_level()
    bad = bytes([0, 9, 1, 2]) + b""
    idiom = dataclasses.replace(fixture.idiom, value_count=6)
    resolution = evaluate(idiom, ByteReader(fixture.table_bytes[:8], fixture.table_base),
                          ByteReader(bad, fixture.value_base), fixture.arch, fixture.source)
    reasons = [p.reason for p in resolution.problems]
    assert any("beyond the 4 entries" in r for r in reasons)
    assert any("selects jump entry 2, which could not be read" in r for r in reasons)
    assert sum("value table entry" in r and "could not be read" in r for r in reasons) == 2
    assert [c.value for c in resolution.cases] == [1, 3]
    assert {p.case for p in resolution.problems if p.case is not None} >= {2, 4, 5, 6}
    no_values = evaluate(fixture.idiom, fixture.reader(), None, fixture.arch, fixture.source)
    assert len(no_values.problems) == 10 and no_values.cases == ()


def test_targets_are_masked_to_the_address_width():
    idiom = parse_idiom("table=0x1000 count=2 size=4 signed kind=relative base=0x10")
    data = pack(-0x20, 4, signed=True) + pack(0x7FFFFFFF, 4)
    resolution = evaluate(idiom, ByteReader(data, 0x1000), None, X86, 0)
    assert resolution.targets == ((0x10 - 0x20) & 0xFFFFFFFF, (0x10 + 0x7FFFFFFF) & 0xFFFFFFFF)
    absolute = parse_idiom("table=0x1000 count=1 size=4 signed shift=8")
    assert evaluate(absolute, ByteReader(pack(-1, 4, signed=True), 0x1000), None, X86, 0).targets == (0xFFFFFF00,)


def test_bases():
    fixture = thumb_tbb()
    assert offset_base(fixture.idiom, fixture.arch, fixture.source) == 0x8104
    with pytest.raises(ParseError):
        offset_base(fixture.idiom, fixture.arch, None)
    with pytest.raises(ParseError):
        offset_base(fixture.idiom, X64, 0x8100)
    idiom = parse_idiom("table=0x10 count=1 kind=relative base=0x99")
    assert offset_base(idiom, X64, None) == 0x99 and offset_base(Idiom(0x10, 1), X64, None) == 0x10
    with pytest.raises(ParseError):
        evaluate(fixture.idiom, fixture.reader(), None, X64, fixture.source)  # base=pc on x86-64


def test_entry_target_slots_and_unreadable_entries():
    slots = parse_idiom("table=0x8400 count=3 kind=slot stride=8 offset=4", arch=ARM)
    assert entry_target(slots, None, ARM, 0, 2) == 0x8400 + 16 + 4
    assert entry_target(Idiom(0x10, 2), ByteReader(b"\x00" * 4, 0x10), X64, 0, 1) is None


def test_cancellation_is_polled():
    fixture = x64_pic()
    with pytest.raises(AnalysisCancelled):
        evaluate(fixture.idiom, fixture.reader(), None, fixture.arch, fixture.source, should_cancel=lambda: True)
    calls = []
    big = parse_idiom("table=0x1000 count=600 size=1 values=0x2000 vcount=300")
    evaluate(big, ByteReader(bytes(600), 0x1000), ByteReader(bytes(300), 0x2000), X64, 0,
             should_cancel=lambda: calls.append(1) or False)
    assert len(calls) == 3 + 2
    with pytest.raises(AnalysisCancelled):
        evaluate(big, ByteReader(bytes(600), 0x1000), ByteReader(bytes(300), 0x2000), X64, 0,
                 should_cancel=lambda: len(calls) > 7 or bool(calls.append(1)))


def test_evaluate_checks_its_arguments():
    with pytest.raises(TypeError):
        evaluate(Idiom(0x10, 1), None, None, "x86", 0)  # type: ignore[arg-type]
    with pytest.raises(LimitError):
        evaluate(Idiom(0x10, 70000), None, None, X64, 0)


def test_case_label_spelling():
    assert case_label([1, 2, 3, 5, None, 7, 8]) == "case 1 to 3, 5, 7, 8, default"
    assert case_label([None]) == "default" and case_label([]) == ""
    assert case_label([-3, -2, 0]) == "case -3, -2, 0"
    many = case_label(list(range(0, 100, 2)), max_groups=3)
    assert many == "case 0, 2, 4, and 47 more"
