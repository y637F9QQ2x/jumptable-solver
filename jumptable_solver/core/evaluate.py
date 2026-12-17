"""Decode a table with an idiom: the case values, the table entries they use and the targets."""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .errors import ParseError, poll
from .idiom import check_idiom
from .model import CANCEL_POLL, MAX_ENTRIES, ArchInfo, Case, EntryProblem, Idiom, Resolution
from .reader import ByteReader

__all__ = ["case_label", "case_labels", "entry_target", "evaluate", "offset_base"]

#: Most case ranges spelled out in one label; the rest are counted.
MAX_LABEL_GROUPS = 12


def offset_base(idiom: Idiom, arch: ArchInfo, source: Optional[int]) -> int:
    """The address the entries of a relative idiom are added to (or subtracted from)."""
    if idiom.base_mode == "explicit":
        return idiom.base
    if idiom.base_mode == "pc":
        if arch.pc_bias is None or source is None:
            raise ParseError("base=pc needs the jump address and an architecture with a known PC offset", field="base")
        return (source + arch.pc_bias) & arch.mask
    return idiom.table


def entry_target(idiom: Idiom, table: Optional[ByteReader], arch: ArchInfo, base: int, index: int) -> Optional[int]:
    """The raw target of table entry ``index`` (``None`` when its bytes cannot be read)."""
    mask = arch.mask
    stride = idiom.element_stride
    if idiom.kind == "slot":
        return (idiom.table + index * stride + idiom.field_offset) & mask
    address = idiom.table + index * stride + idiom.field_offset
    if table is None or not table.has(address, idiom.entry_size):
        return None
    value = table.read(address, idiom.entry_size, idiom.signed) << idiom.shift
    if idiom.kind == "absolute":
        return value & mask
    if idiom.subtract:
        return (base - value) & mask
    return (base + value) & mask


def evaluate(idiom: Idiom, table: Optional[ByteReader], values: Optional[ByteReader], arch: ArchInfo,
             source: Optional[int], *, should_cancel: Optional[Callable[[], bool]] = None) -> Resolution:
    """Decode every entry of ``idiom``.

    ``table`` holds the table bytes and ``values`` the value table's (both
    may be shorter than the idiom asks for: unreadable entries become
    :class:`~.model.EntryProblem` rows, never exceptions).  Targets are
    masked to the address width; duplicates are merged in
    :attr:`~.model.Resolution.targets` (first appearance first) while every
    case keeps its own row.  ``should_cancel`` is asked every
    :data:`~.model.CANCEL_POLL` entries.
    """
    if not isinstance(arch, ArchInfo):
        raise TypeError("evaluate needs an ArchInfo")
    check_idiom(idiom, arch, MAX_ENTRIES)
    base = offset_base(idiom, arch, source) if idiom.kind == "relative" else 0
    jump: List[Optional[int]] = []
    problems: List[EntryProblem] = []
    for index in range(idiom.count):
        if index % CANCEL_POLL == 0:
            poll(should_cancel, "cancelled while decoding the table")
        target = entry_target(idiom, table, arch, base, index)
        if target is None:
            address = idiom.table + index * idiom.element_stride + idiom.field_offset
            problems.append(EntryProblem(index, f"entry {index} at {address:#x} could not be read",
                                         None if idiom.value_table is not None else idiom.first_case + index))
        jump.append(target)
    cases: List[Case] = []
    if idiom.value_table is not None:
        for position in range(idiom.value_count):
            if position % CANCEL_POLL == 0:
                poll(should_cancel, "cancelled while decoding the value table")
            case = idiom.first_case + position
            address = idiom.value_table + position * idiom.value_size
            if values is None or not values.has(address, idiom.value_size):
                problems.append(EntryProblem(position, f"value table entry {position} at {address:#x} could not be "
                                                       "read", case))
                continue
            index = values.uint(address, idiom.value_size)
            if index >= idiom.count:
                problems.append(EntryProblem(position, f"value table entry {position} (case {case}) selects jump "
                                                       f"entry {index}, beyond the {idiom.count} entries", case))
                continue
            target = jump[index]
            if target is None:
                problems.append(EntryProblem(position, f"case {case} selects jump entry {index}, which could not be "
                                                       "read", case))
                continue
            cases.append(Case(case, index, target))
    else:
        for index, target in enumerate(jump):
            if target is not None:
                cases.append(Case(idiom.first_case + index, index, target))
    if idiom.default is not None:
        cases.append(Case(None, -1, idiom.default & arch.mask))
    targets = tuple(dict.fromkeys(case.target for case in cases))
    return Resolution(idiom, tuple(cases), targets, tuple(problems))


def case_label(values: Sequence[Optional[int]], max_groups: int = MAX_LABEL_GROUPS) -> str:
    """``case 1, 5 to 7, default`` for the case values (``None``: the default) that share one target."""
    numbers = sorted({v for v in values if v is not None})
    groups: List[Tuple[int, int]] = []
    for number in numbers:
        if groups and groups[-1][1] + 1 == number:
            groups[-1] = (groups[-1][0], number)
        else:
            groups.append((number, number))
    parts = [str(low) if low == high else f"{low}, {high}" if high == low + 1 else f"{low} to {high}"
             for low, high in groups[:max_groups]]
    if len(groups) > max_groups:
        parts.append(f"and {len(groups) - max_groups} more")
    text = f"case {', '.join(parts)}" if parts else ""
    if any(v is None for v in values):
        text = f"{text}, default" if text else "default"
    return text


def case_labels(resolution: Resolution) -> Tuple[Tuple[int, str], ...]:
    """``(target, label)`` for every distinct target, in :attr:`~.model.Resolution.targets` order."""
    by_target: Dict[int, List[Optional[int]]] = {}
    for case in resolution.cases:
        by_target.setdefault(case.target, []).append(case.value)
    return tuple((target, case_label(by_target.get(target, ()))) for target in resolution.targets)
