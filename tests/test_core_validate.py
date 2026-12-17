from __future__ import annotations

import pytest

from jumptable_solver.core.evaluate import evaluate
from jumptable_solver.core.idiom import parse_idiom
from jumptable_solver.core.model import (EntryProblem, Idiom, Resolution, Segment, SegmentMap, TargetVerdict)
from jumptable_solver.core.validate import decide, validate

from tables import ARM, FIXTURES, THUMB, X64, arm_thumb_pointers, thumb_tbb, x64_pic

SEGMENTS = SegmentMap.build([Segment(0x1000, 0x2000, executable=True), Segment(0x2000, 0x3000),
                             Segment(0x3000, 0x4000, writable=True, executable=True)])


def _resolution(*targets: int, idiom: Idiom = Idiom(0x2000, 4)) -> Resolution:
    return Resolution(idiom, (), tuple(targets))


def _reasons(verdict: TargetVerdict) -> str:
    return "; ".join(verdict.reasons + verdict.warnings)


@pytest.mark.parametrize("make", FIXTURES, ids=lambda f: f.__name__)
def test_every_fixture_target_passes(make):
    fixture = make()
    resolution = evaluate(fixture.idiom, fixture.reader(), fixture.values(), fixture.arch, fixture.source)
    verdicts = validate(resolution, fixture.arch, fixture.segments, hull=fixture.hull)
    assert all(v.ok for v in verdicts), [(hex(v.target), v.reasons) for v in verdicts if not v.ok]
    assert decide(verdicts, False, resolution.problems) == (resolution.targets, None)


def test_rejection_reasons():
    verdicts = validate(_resolution(0x500, 0x2800, 0x2000, 0x1800), X64, SEGMENTS,
                        other_function_starts=frozenset({0x1800}))
    assert [v.ok for v in verdicts] == [False, False, False, False]
    assert verdicts[0].reasons == ("not in any segment",)
    assert verdicts[1].reasons == ("not in an executable segment",)
    assert verdicts[2].reasons == ("not in an executable segment", "inside the jump table")
    assert verdicts[3].reasons == ("the start of another function",)


def test_inside_the_value_table_and_alignment():
    idiom = parse_idiom("table=0x2000 count=1 values=0x1100 vcount=16")
    (verdict,) = validate(_resolution(0x1104, idiom=idiom), X64, SEGMENTS)
    assert verdict.reasons == ("inside the value table",)
    (arm,) = validate(_resolution(0x1002), ARM, SEGMENTS)
    assert arm.reasons == ("not aligned to 4 bytes",)
    (thumb,) = validate(_resolution(0x1003), ARM, SEGMENTS)
    assert thumb.ok  # odd: Thumb code at 0x1002, aligned to 2
    (thumb_misaligned,) = validate(_resolution(0x1001), THUMB, SEGMENTS)
    assert thumb_misaligned.ok
    (even,) = validate(_resolution(0x1006), THUMB, SEGMENTS)
    assert even.ok


def test_warnings_do_not_reject():
    verdicts = validate(_resolution(0x1100, 0x3100), X64, SEGMENTS, hull=(0x1000, 0x1010), slack=0x100)
    assert verdicts[0].ok and verdicts[0].warnings == ()
    assert verdicts[1].ok and "outside the function" in _reasons(verdicts[1]) and "writable" in _reasons(verdicts[1])


def test_slot_tables_may_target_their_own_bytes():
    idiom = parse_idiom("table=0x1100 count=4 kind=slot stride=4")
    verdicts = validate(Resolution(idiom, (), (0x1100, 0x1104)), X64, SEGMENTS)
    assert all(v.ok for v in verdicts)


def test_interworking_fixtures_keep_thumb_targets():
    fixture = arm_thumb_pointers()
    resolution = evaluate(fixture.idiom, fixture.reader(), None, fixture.arch, fixture.source)
    verdicts = validate(resolution, fixture.arch, fixture.segments)
    assert [v.target for v in verdicts] == [0x8301, 0x8340, 0x8381] and all(v.ok for v in verdicts)
    fixture = thumb_tbb()
    resolution = evaluate(fixture.idiom, fixture.reader(), None, fixture.arch, fixture.source)
    assert all(v.ok for v in validate(resolution, fixture.arch, fixture.segments))


def test_decide():
    good = TargetVerdict(0x10, True)
    bad = TargetVerdict(0x20, False, ("not in any segment",))
    odd = TargetVerdict(0x30, False)
    assert decide([good], False) == ((0x10,), None)
    targets, reason = decide([good, bad], False)
    assert targets == () and "1 of 2 targets failed" in reason and "0x20 is not in any segment" in reason
    assert decide([good, bad], True) == ((0x10,), None)
    targets, reason = decide([bad], True)
    assert targets == () and reason.startswith("no target passed validation")
    assert "is invalid" in decide([odd], True)[1] and "is invalid" in decide([good, odd], False)[1]
    assert decide([], False) == ((), "the idiom decodes to no target")
    problem = EntryProblem(3, "entry 3 at 0x40 could not be read")
    targets, reason = decide([good], False, [problem])
    assert targets == () and "1 entries could not be decoded" in reason
    assert decide([good], True, [problem]) == ((0x10,), None)


def test_a_wrong_shape_is_caught_by_validation():
    fixture = x64_pic()
    wrong = parse_idiom("table=0x402000 count=8 size=4 unsigned kind=relative base=table")
    resolution = evaluate(wrong, fixture.reader(), None, fixture.arch, fixture.source)
    verdicts = validate(resolution, fixture.arch, fixture.segments, hull=fixture.hull)
    assert not any(v.ok for v in verdicts)


def test_the_code_check_rejects_or_warns():
    def check(address, thumb):
        if address == 0x1100:
            return "not in a code section", None
        if address == 0x1200:
            return None, "inside the instruction at 0x11fe"
        return None, None

    resolution = _resolution(0x1100, 0x1200, 0x1300)
    loose = validate(resolution, X64, SEGMENTS, code_check=check)
    assert [v.ok for v in loose] == [False, True, True]
    assert loose[0].reasons == ("not in a code section",) and "inside the instruction" in loose[1].warnings[0]
    strict = validate(resolution, X64, SEGMENTS, code_check=check, strict_code=True)
    assert [v.ok for v in strict] == [False, False, True]
    asked = []
    validate(_resolution(0x500, 0x2800, 0x1300), X64, SEGMENTS, code_check=lambda a, t: asked.append(a) or (None, None))
    assert asked == [0x1300]  # only targets in executable segments are asked


def test_functions_that_only_warn():
    starts = frozenset({0x1100, 0x1200})
    verdicts = validate(_resolution(0x1100, 0x1200), X64, SEGMENTS, other_function_starts=starts,
                        soft_function_starts=frozenset({0x1200}))
    assert not verdicts[0].ok and verdicts[0].reasons == ("the start of another function",)
    assert verdicts[1].ok and "nothing else calls" in verdicts[1].warnings[0]


def test_validation_polls_for_cancellation_on_large_tables():
    from jumptable_solver.core.errors import AnalysisCancelled

    calls = []

    def cancelled():
        calls.append(1)
        return True

    validate(_resolution(*range(0x1000, 0x1000 + 256)), X64, SEGMENTS, should_cancel=cancelled)
    assert calls == []  # small tables are not polled
    with pytest.raises(AnalysisCancelled):
        validate(_resolution(*range(0x1000, 0x1000 + 300)), X64, SEGMENTS, should_cancel=cancelled)
