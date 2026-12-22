"""Table shapes that could explain a load: candidate idioms, fitting them to known targets, suggestions."""

from __future__ import annotations

from dataclasses import replace
from typing import Callable, Container, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

from .errors import LimitError, ParseError, poll
from .evaluate import entry_target, offset_base
from .idiom import check_idiom
from .model import (CANCEL_POLL, DEFAULT_SLACK, MAX_CANDIDATES, MAX_CASE, MAX_ENTRIES, MAX_SHAPE_DECODES, MIN_CASE,
                    ArchInfo, Idiom, LoadExtent, SegmentMap, normalize_target, target_alignment)
from .reader import ByteReader
from .validate import CodeCheck

__all__ = ["candidates", "cases_fit", "fit", "suggest", "with_count"]


def _shifts(size: int, arch: ArchInfo) -> Tuple[int, ...]:
    """Shifts to try for ``size``-byte offsets: byte and halfword offsets in instruction units (AArch64
    ``lsl #2``, Thumb ``lsl #1``), largest first; word offsets unshifted, then in 4-byte units (``sxtw #2``)."""
    alignment = max(1, arch.alignment)
    if size <= 2:
        return tuple(s for s in (2, 1, 0) if (1 << s) <= alignment)
    if size == 4 and alignment >= 4:
        return (0, 2)
    return (0,)


def cases_fit(first: int, count: int) -> bool:
    """Whether ``count`` case values from ``first`` on all fit in a signed 64-bit integer."""
    return MIN_CASE <= first and first + max(count, 1) - 1 <= MAX_CASE


def candidates(extent: LoadExtent, arch: ArchInfo, *, source: Optional[int] = None, image_base: int = 0,
               constants: Iterable[int] = ()) -> Tuple[Idiom, ...]:
    """Idioms that read ``extent``'s entries, most likely first (at most :data:`~.model.MAX_CANDIDATES`).

    Absolute entries come first when the entry size is the address size (or
    4 bytes on a 64-bit architecture); then offsets from the table, the
    image base, the PC (ARM and Thumb) and each constant of the expression,
    signed before unsigned; 1- and 2-byte offsets are also tried shifted by
    2 and 1 bits (instruction units), as far as the instruction alignment
    allows, larger shifts first, and 4-byte offsets on architectures with
    4-byte instructions also shifted by 2 bits, after the unshifted form.
    The first case value is the start of Binary Ninja's index range, or 0
    when the case values of that range do not fit in a signed 64-bit
    integer (see :func:`cases_fit`; callers note that the numbering changed).
    """
    size = extent.entry_size
    stride = extent.stride
    first = extent.first_index if cases_fit(extent.first_index, extent.count) else 0
    found: List[Idiom] = []

    def add(**fields) -> bool:
        idiom = Idiom(table=extent.table, count=extent.count, entry_size=size, stride=stride, first_case=first,
                      **fields)
        try:
            check_idiom(idiom, arch, MAX_ENTRIES)
        except ParseError:
            return len(found) < MAX_CANDIDATES
        if idiom not in found:
            found.append(idiom)
        return len(found) < MAX_CANDIDATES

    if size == arch.address_size or (size == 4 and arch.address_size == 8):
        add(kind="absolute")
    shifts = _shifts(size, arch)
    bases: List[Tuple[str, int]] = [("table", 0)]
    if image_base and image_base != extent.table:
        bases.append(("explicit", image_base))
    if arch.pc_bias is not None and source is not None:
        bases.append(("pc", 0))
    for constant in constants:
        if constant not in (extent.table, image_base) and ("explicit", constant) not in bases:
            bases.append(("explicit", constant))
    for base_mode, base in bases:
        for signed in (True, False):
            for shift in shifts:
                if not add(kind="relative", signed=signed, base_mode=base_mode, base=base, shift=shift):
                    return tuple(found)
    return tuple(found)


def _match(candidate: Idiom, reader: ByteReader, arch: ArchInfo, known: FrozenSet[int], known_count: Optional[int],
           source: Optional[int], budget: int, should_cancel: Optional[Callable[[], bool]]) -> Tuple[int, int]:
    """``(entries, decoded)``: how many leading entries of ``candidate`` decode to exactly ``known`` (0: they do
    not), and how many entries were decoded to find out; LimitError when that takes more than ``budget``."""
    try:
        base = offset_base(candidate, arch, source) if candidate.kind == "relative" else 0
    except ParseError:
        return 0, 0
    limit = candidate.count if known_count is None else min(known_count, candidate.count)
    steps = min(limit, budget)
    decoded = set()
    for index in range(steps):
        if index % CANCEL_POLL == 0:
            poll(should_cancel, "cancelled while fitting table shapes")
        target = entry_target(candidate, reader, arch, base, index)
        if target is None:
            return 0, index + 1
        address = normalize_target(arch, target)[0]
        if address not in known:
            return 0, index + 1
        decoded.add(address)
        if known_count is None and len(decoded) == len(known):
            return index + 1, index + 1
    if steps < limit:
        raise LimitError(f"telling the table shapes apart takes more than {MAX_SHAPE_DECODES} entry reads")
    if known_count is not None and len(decoded) == len(known) and limit == known_count:
        return known_count, limit
    return 0, limit


def fit(found: Sequence[Idiom], reader: ByteReader, arch: ArchInfo, known_targets: Iterable[int],
        known_count: Optional[int], *, source: Optional[int] = None,
        should_cancel: Optional[Callable[[], bool]] = None) -> Tuple[Tuple[Idiom, int], ...]:
    """``(candidate, entries Binary Ninja knows)`` for every candidate that reproduces ``known_targets`` exactly.

    With ``known_count`` the first ``known_count`` entries must decode to
    exactly the known targets; without it, the smallest prefix that covers
    them (and nothing else) counts.  Targets compare as code addresses
    (Thumb bit cleared).  The candidates together decode at most
    :data:`~.model.MAX_SHAPE_DECODES` entries: a table that needs more
    (every shape decodes nearly all of it to known targets) raises
    :class:`~.errors.LimitError`.
    """
    known = frozenset(normalize_target(arch, t)[0] for t in known_targets)
    if not known:
        return ()
    budget = MAX_SHAPE_DECODES
    matches: List[Tuple[Idiom, int]] = []
    for candidate in found:
        count, spent = _match(candidate, reader, arch, known, known_count, source, budget, should_cancel)
        budget -= spent
        if count:
            matches.append((candidate, count))
    return tuple(matches)


def suggest(found: Sequence[Idiom], reader: ByteReader, arch: ArchInfo, segments: SegmentMap,
            hull: Optional[Tuple[int, int]], *, source: Optional[int] = None, slack: int = DEFAULT_SLACK,
            other_starts: Container[int] = frozenset(), soft_starts: Container[int] = frozenset(),
            code_check: Optional[CodeCheck] = None,
            should_cancel: Optional[Callable[[], bool]] = None) -> Optional[Idiom]:
    """The first candidate whose every entry decodes to mapped, executable, aligned code near the function.

    A target at the start of another function disqualifies a candidate
    unless that start is in ``soft_starts``.  ``code_check`` (asked once per
    distinct target of a candidate that passes the other checks) must find
    no reason at all, not even a doubt.  Only a suggestion for the dialog:
    it is never applied without the user.  The search gives up (``None``)
    rather than decode more than :data:`~.model.MAX_SHAPE_DECODES` entries
    over all candidates, which also bounds the code checks.
    """
    budget = MAX_SHAPE_DECODES
    for candidate in found:
        try:
            base = offset_base(candidate, arch, source) if candidate.kind == "relative" else 0
        except ParseError:
            continue
        good = True
        steps = spent = min(candidate.count, budget)
        decoded: Set[Tuple[int, bool]] = set()
        for index in range(steps):
            if index % CANCEL_POLL == 0:
                poll(should_cancel, "cancelled while suggesting a table shape")
            target = entry_target(candidate, reader, arch, base, index)
            if target is None:
                good, spent = False, index + 1
                break
            address, thumb = normalize_target(arch, target)
            alignment = target_alignment(arch, thumb)
            if not segments.executable(address) or (alignment > 1 and address % alignment) or                     (address in other_starts and address not in soft_starts) or                     (hull is not None and not hull[0] - slack <= address <= hull[1] + slack):
                good, spent = False, index + 1
                break
            decoded.add((address, thumb))
        if good and steps < candidate.count:
            return None  # out of entry reads before this candidate was decoded in full
        budget -= spent
        if good and code_check is not None:
            for index, (address, thumb) in enumerate(sorted(decoded)):
                if index and index % CANCEL_POLL == 0:
                    poll(should_cancel, "cancelled while suggesting a table shape")
                hard, soft = code_check(address, thumb)
                if hard or soft:
                    good = False
                    break
        if good:
            return candidate
    return None


def with_count(idiom: Idiom, count: int) -> Idiom:
    """``idiom`` with another entry count."""
    return replace(idiom, count=count)
