"""Check decoded targets before anything is applied: mapped, executable, code, aligned and plausible."""

from __future__ import annotations

from typing import Callable, Container, List, Optional, Sequence, Tuple

from .errors import poll
from .idiom import table_extent, value_extent
from .model import (CANCEL_POLL, DEFAULT_SLACK, ArchInfo, EntryProblem, Resolution, SegmentMap, TargetVerdict,
                    normalize_target, target_alignment)

__all__ = ["CodeCheck", "decide", "validate"]

#: ``check(code address, is a Thumb target)`` gives ``(reason the address is not code, reason it is doubtful)``,
#: each ``None`` when there is none: the view's own knowledge (section semantics, disassembly, known instructions).
CodeCheck = Callable[[int, bool], Tuple[Optional[str], Optional[str]]]


def _inside(span: Optional[Tuple[int, int]], address: int) -> bool:
    return span is not None and span[0] <= address < span[0] + span[1]


def validate(resolution: Resolution, arch: ArchInfo, segments: SegmentMap, *,
             hull: Optional[Tuple[int, int]] = None, other_function_starts: Container[int] = frozenset(),
             slack: int = DEFAULT_SLACK, soft_function_starts: Container[int] = frozenset(),
             code_check: Optional[CodeCheck] = None, strict_code: bool = False,
             should_cancel: Optional[Callable[[], bool]] = None) -> Tuple[TargetVerdict, ...]:
    """One verdict per distinct target of ``resolution``.

    A target is rejected when it is not mapped, not executable, not aligned
    for the architecture (Thumb targets, odd on an interworking
    architecture, to 2 bytes), inside the table or value table bytes (a
    sign of a wrong shape), the start of another function, or when
    ``code_check`` says it is not code.  It only gets a warning when it lies
    more than ``slack`` bytes outside ``hull`` (the lowest and highest
    address of the jump's functions; cold sections are legitimate), in
    writable memory, at the start of a function in ``soft_function_starts``
    (created automatically and called by nothing else), or when
    ``code_check`` only doubts it (inside a known instruction); with
    ``strict_code`` that doubt rejects it too.  ``should_cancel`` is asked
    every :data:`~.model.CANCEL_POLL` targets after the first batch.
    """
    table = table_extent(resolution.idiom)
    values = value_extent(resolution.idiom)
    verdicts: List[TargetVerdict] = []
    for index, target in enumerate(resolution.targets):
        if index and index % CANCEL_POLL == 0:
            poll(should_cancel, "cancelled while checking the targets")
        address, thumb = normalize_target(arch, target)
        reasons: List[str] = []
        warnings: List[str] = []
        segment = segments.segment_at(address)
        if segment is None:
            reasons.append("not in any segment")
        elif not segment.executable:
            reasons.append("not in an executable segment")
        alignment = target_alignment(arch, thumb)
        if alignment > 1 and address % alignment:
            reasons.append(f"not aligned to {alignment} bytes")
        if _inside(table, address):
            reasons.append("inside the jump table")
        if _inside(values, address):
            reasons.append("inside the value table")
        if address in other_function_starts:
            if address in soft_function_starts:
                warnings.append("the start of a function Binary Ninja created on its own that nothing else calls")
            else:
                reasons.append("the start of another function")
        if code_check is not None and segment is not None and segment.executable:
            hard, soft = code_check(address, thumb)
            if hard:
                reasons.append(hard)
            if soft:
                (reasons if strict_code else warnings).append(soft)
        if hull is not None and not hull[0] - slack <= address <= hull[1] + slack:
            warnings.append(f"outside the function (more than {slack:#x} bytes away)")
        if segment is not None and segment.writable:
            warnings.append("in writable memory")
        verdicts.append(TargetVerdict(target, not reasons, tuple(reasons), tuple(warnings)))
    return tuple(verdicts)


def _why(verdict: TargetVerdict) -> str:
    return verdict.reasons[0] if verdict.reasons else "invalid"


def decide(verdicts: Sequence[TargetVerdict], allow_partial: bool,
           problems: Sequence[EntryProblem] = ()) -> Tuple[Tuple[int, ...], Optional[str]]:
    """``(targets to apply, reason the apply is blocked or None)``.

    Without ``allow_partial`` any rejected target or unreadable entry blocks
    the whole apply; with it, only the valid targets are applied.  No valid
    target always blocks.
    """
    good = tuple(v.target for v in verdicts if v.ok)
    bad = [v for v in verdicts if not v.ok]
    if not good:
        if bad:
            return (), f"no target passed validation (first: {bad[0].target:#x} is {_why(bad[0])})"
        return (), "the idiom decodes to no target"
    if allow_partial:
        return good, None
    if bad:
        return (), (f"{len(bad)} of {len(verdicts)} targets failed validation (first: {bad[0].target:#x} is "
                    f"{_why(bad[0])}); turn on 'Apply valid targets only' to apply the others")
    if problems:
        return (), (f"{len(problems)} entries could not be decoded (first: {problems[0].reason}); turn on "
                    "'Apply valid targets only' to apply the others")
    return good, None
