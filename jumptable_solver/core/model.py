"""Immutable data types and hard limits shared by the core modules."""

from __future__ import annotations

import heapq
from bisect import bisect_right
from dataclasses import dataclass
from typing import Container, FrozenSet, Iterable, List, Optional, Tuple

__all__ = [
    "BASE_MODES", "CANCEL_POLL", "DEFAULT_SLACK", "ENTRY_SIZES", "KINDS", "MAX_CANDIDATES", "MAX_CASE",
    "MAX_CONSTANTS", "MAX_ENTRIES", "MAX_EXPR_DEPTH", "MAX_EXPR_NODES", "MAX_IDIOM_TEXT", "MAX_IDIOM_TOKENS",
    "MAX_REPORT_ROWS", "MAX_SHAPE_DECODES", "MAX_SHIFT", "MAX_SITES", "MAX_SSA_EXPANSIONS", "MAX_STATE_TEXT",
    "MAX_STRIDE", "MAX_TABLE_BYTES", "MIN_CASE", "ORIGINS", "PC_BIASES", "STATUSES", "U64", "VALUE_SIZES", "ArchInfo",
    "Case", "EntryProblem", "ExprNode", "Idiom",
    "LoadExtent", "RemainingRow", "ResolvedSite", "Resolution", "Segment", "SegmentMap", "Site", "Solution",
    "SolvedRow", "TableVar", "TargetVerdict", "Triage", "TruncationFinding", "VRange", "arch_profile",
    "normalize_target", "target_alignment",
]

#: Most entries one table may have (the ``maxEntries`` setting is capped here).
MAX_ENTRIES = 65536
#: Most bytes one table (or value table) may span.
MAX_TABLE_BYTES = 4 * 1024 * 1024
MAX_STRIDE = 4096
MAX_SHIFT = 8
MAX_EXPR_DEPTH = 64
MAX_EXPR_NODES = 512
MAX_SSA_EXPANSIONS = 16
MAX_CONSTANTS = 64
MAX_CANDIDATES = 96
#: Entries (or functions) processed between two cancellation polls.
CANCEL_POLL = 256
#: Most table entries one shape search (:func:`~.shapes.fit` or :func:`~.shapes.suggest`) decodes over all of its
#: candidates together: two full tables at :data:`MAX_ENTRIES` (the right shape and one that agrees with it, such
#: as its unsigned twin) plus :data:`CANCEL_POLL` entries for every other candidate (a wrong shape of a real table
#: fails within a few entries).  Without it, a table crafted so that every candidate decodes nearly all of it
#: before failing would cost :data:`MAX_CANDIDATES` times :data:`MAX_ENTRIES` entry reads.
MAX_SHAPE_DECODES = 2 * MAX_ENTRIES + MAX_CANDIDATES * CANCEL_POLL
MAX_SITES = 100000
MAX_STATE_TEXT = 8 * 1024 * 1024
MAX_IDIOM_TEXT = 1024
MAX_IDIOM_TOKENS = 32
MAX_REPORT_ROWS = 2000
#: How far (bytes) a target may lie outside its function before validation warns.
DEFAULT_SLACK = 0x10000
U64 = (1 << 64) - 1
#: Case values are signed 64-bit integers (the dialog's integer field holds exactly that range).
MIN_CASE = -(1 << 63)
MAX_CASE = (1 << 63) - 1

ENTRY_SIZES = (1, 2, 4, 8)
VALUE_SIZES = (1, 2, 4)
KINDS = ("absolute", "relative", "slot")
BASE_MODES = ("table", "explicit", "pc")
ORIGINS = ("manual", "repair")
STATUSES = ("repairable", "complete", "rejected", "unchecked")
#: Architectures whose PC reads ahead of the instruction (ARM +8, Thumb +4); they also interwork.
PC_BIASES = (("armv7", 8), ("armv7eb", 8), ("thumb2", 4), ("thumb2eb", 4))


@dataclass(frozen=True, slots=True)
class ArchInfo:
    """What the core needs to know about an architecture."""

    name: str
    address_size: int = 8
    big_endian: bool = False
    alignment: int = 1
    pc_bias: Optional[int] = None
    interworking: bool = False

    @property
    def mask(self) -> int:
        return (1 << (8 * self.address_size)) - 1

    @property
    def bits(self) -> int:
        return 8 * self.address_size


def arch_profile(name: str, address_size: int = 8, big_endian: bool = False, alignment: int = 1) -> ArchInfo:
    """An :class:`ArchInfo` for ``name``; the PC offset and interworking come from :data:`PC_BIASES`.

    Implausible sizes fall back to safe values (8-byte addresses, 1-byte alignment).
    """
    text = str(name)[:64]
    size = address_size if isinstance(address_size, int) and not isinstance(address_size, bool) and \
        1 <= address_size <= 8 else 8
    align = alignment if isinstance(alignment, int) and not isinstance(alignment, bool) and \
        1 <= alignment <= 16 else 1
    bias = next((value for arch, value in PC_BIASES if arch == text.lower()), None)
    return ArchInfo(text, size, bool(big_endian), align, bias, bias is not None)


def normalize_target(arch: ArchInfo, target: int) -> Tuple[int, bool]:
    """``(code address, is a Thumb target)``: an odd target on an interworking architecture is Thumb code."""
    if arch.interworking and target & 1:
        return (target & ~1) & arch.mask, True
    return target & arch.mask, False


def target_alignment(arch: ArchInfo, thumb: bool) -> int:
    return 2 if thumb else arch.alignment


@dataclass(frozen=True, slots=True)
class Segment:
    start: int
    end: int
    readable: bool = True
    writable: bool = False
    executable: bool = False


@dataclass(frozen=True, slots=True)
class SegmentMap:
    """Segments sorted by start, flattened into non-overlapping pieces for a bisect lookup.

    Where segments overlap, the one that sorts last (the largest start, then
    the largest end) answers for an address, however many segments overlap.
    """

    segments: Tuple[Segment, ...] = ()
    starts: Tuple[int, ...] = ()
    cuts: Tuple[int, ...] = ()
    owners: Tuple[Optional[Segment], ...] = ()

    @classmethod
    def build(cls, segments: Iterable[Segment]) -> "SegmentMap":
        ordered = tuple(sorted((s for s in segments if s.end > s.start), key=lambda s: (s.start, s.end)))
        points = sorted({s.start for s in ordered} | {s.end for s in ordered})
        active: List[Tuple[int, int]] = []  # (-index, index): the segment that sorts last is on top
        cuts: List[int] = []
        owners: List[Optional[Segment]] = []
        following = 0
        for point in points:
            while following < len(ordered) and ordered[following].start <= point:
                heapq.heappush(active, (-following, following))
                following += 1
            while active and ordered[active[0][1]].end <= point:
                heapq.heappop(active)  # ended: segments under the top are dropped when they surface
            owner = ordered[active[0][1]] if active else None
            if owners and owners[-1] is owner:
                continue
            cuts.append(point)
            owners.append(owner)
        return cls(ordered, tuple(s.start for s in ordered), tuple(cuts), tuple(owners))

    def segment_at(self, address: int) -> Optional[Segment]:
        index = bisect_right(self.cuts, address) - 1
        return self.owners[index] if index >= 0 else None

    def mapped(self, address: int) -> bool:
        return self.segment_at(address) is not None

    def executable(self, address: int) -> bool:
        segment = self.segment_at(address)
        return segment is not None and segment.executable

    def writable(self, address: int) -> bool:
        segment = self.segment_at(address)
        return segment is not None and segment.writable


@dataclass(frozen=True, slots=True)
class Idiom:
    """A switch idiom: how to turn the entries of a table into jump targets.

    ``kind`` ``absolute``: an entry is the target; ``relative``: the target
    is the base plus (or minus, ``subtract``) the entry; ``slot``: the entry
    is an instruction, the target is ``table + i * stride + field_offset``.
    Entries are sign-extended when ``signed`` and shifted left by ``shift``.
    ``stride`` 0 means the entry size.  A value table maps case
    ``first_case + j`` to jump entry ``values[j]`` (MSVC byte index tables).
    """

    table: int
    count: int
    entry_size: int = 4
    signed: bool = False
    kind: str = "absolute"
    base_mode: str = "table"
    base: int = 0
    shift: int = 0
    subtract: bool = False
    stride: int = 0
    field_offset: int = 0
    first_case: int = 0
    default: Optional[int] = None
    value_table: Optional[int] = None
    value_size: int = 1
    value_count: int = 0

    @property
    def element_stride(self) -> int:
        return self.stride or self.entry_size


@dataclass(frozen=True, slots=True)
class Case:
    """Case ``value`` (``None``: the default) jumps through table entry ``entry`` (-1: default) to ``target``."""

    value: Optional[int]
    entry: int
    target: int


@dataclass(frozen=True, slots=True)
class EntryProblem:
    entry: int
    reason: str
    case: Optional[int] = None


@dataclass(frozen=True, slots=True)
class Resolution:
    idiom: Idiom
    cases: Tuple[Case, ...]
    targets: Tuple[int, ...]
    problems: Tuple[EntryProblem, ...] = ()


@dataclass(frozen=True, slots=True)
class TargetVerdict:
    target: int
    ok: bool
    reasons: Tuple[str, ...] = ()
    warnings: Tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Site:
    """An indirect jump: the architecture name, the jump's address and the start of a function containing it."""

    arch_name: str
    source: int
    function_start: int


@dataclass(frozen=True, slots=True)
class VRange:
    """A value-set range from Binary Ninja's data flow: ``start`` to ``end`` (inclusive) in steps of ``step``."""

    start: int
    end: int
    step: int = 1
    signed: bool = False


@dataclass(frozen=True, slots=True, eq=False, repr=False)
class ExprNode:
    """One node of the jump's address expression, mirrored from Binary Ninja's SSA MLIL.

    ``op`` is one of ``jump load var phi add sub mul lsl zx sx const other``;
    ``vrange`` is the value set Binary Ninja reports for the node, if any.
    Nodes compare by identity, so a shared node is one node.
    """

    op: str
    size: int = 0
    value: Optional[int] = None
    children: Tuple["ExprNode", ...] = ()
    vrange: Optional[VRange] = None

    def __repr__(self) -> str:
        return f"<ExprNode {self.op!s:.16} size={self.size!r:.8} children={len(self.children) if isinstance(self.children, tuple) else '?'}>"


@dataclass(frozen=True, slots=True)
class LoadExtent:
    """The table a load reads from, as Binary Ninja's value-set bound gives it."""

    table: int
    entry_size: int
    count: int
    first_index: int = 0
    origin: str = "index"
    stride: int = 0

    @property
    def element_stride(self) -> int:
        return self.stride or self.entry_size

    @property
    def byte_length(self) -> int:
        return (self.count - 1) * self.element_stride + self.entry_size


@dataclass(frozen=True, slots=True)
class TableVar:
    """The data variable Binary Ninja (or the user) defined at a table."""

    address: int
    element_size: int
    signed: bool
    count: int
    user: bool


@dataclass(frozen=True, slots=True)
class ResolvedSite:
    """A jump Binary Ninja resolved, with what the truncation check needs to know about it.

    ``other_starts`` and ``soft_starts`` only need ``in``: the starts of
    functions other than the jump's own, and those of them that only earn a
    warning (automatically created near the jump, with no other callers).
    ``foreign_vars`` are data variables inside the bound that look like
    objects of their own (an array, or an address code refers to), which a
    repair must not run over.  ``unchecked_vars`` are those of them that were
    not looked at (too many data variables inside the bound to check each).
    """

    site: Site
    auto_targets: FrozenSet[int]
    tree: Optional[ExprNode]
    table_var: Optional[TableVar] = None
    next_data_var: Optional[int] = None
    hull: Tuple[int, int] = (0, U64)
    image_base: int = 0
    data_var_starts: Tuple[int, ...] = ()
    other_starts: Container[int] = frozenset()
    foreign_vars: Tuple[int, ...] = ()
    soft_starts: Container[int] = frozenset()
    unchecked_vars: Tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class TruncationFinding:
    """The truncation check of one resolved jump; ``verdicts`` are those of the new targets."""

    site: Site
    status: str
    reason: str
    idiom: Optional[Idiom] = None
    known_count: int = 0
    extent_count: int = 0
    extra_targets: Tuple[int, ...] = ()
    intruders: Tuple[int, ...] = ()
    targets: Tuple[int, ...] = ()
    verdicts: Tuple[TargetVerdict, ...] = ()


@dataclass(frozen=True, slots=True)
class Solution:
    """A decoded and validated idiom for one jump, ready to preview and apply."""

    site: Site
    resolution: Resolution
    verdicts: Tuple[TargetVerdict, ...]
    apply_targets: Tuple[int, ...]
    blocked: Optional[str] = None
    functions: Tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class SolvedRow:
    """A jump this plugin resolved earlier (from the view's stored state), checked again."""

    site: Site
    idiom_text: str
    origin: str
    targets: int
    verdict: str
    note: str = ""


@dataclass(frozen=True, slots=True)
class RemainingRow:
    """A jump Binary Ninja could not resolve, with hints for Specify Switch Idiom."""

    site: Site
    extent: Optional[LoadExtent] = None
    suggestion: Optional[str] = None
    writable: bool = False
    over_limit: bool = False
    note: str = ""


@dataclass(frozen=True, slots=True)
class Triage:
    solved: Tuple[SolvedRow, ...] = ()
    repairable: Tuple[TruncationFinding, ...] = ()
    rejected: Tuple[TruncationFinding, ...] = ()
    remaining: Tuple[RemainingRow, ...] = ()
    unchecked: Tuple[TruncationFinding, ...] = ()
    complete: int = 0
    lookup_limit: int = 4095
    #: Stored sites that could not be read (left out of the Solved section).
    ignored_state: int = 0
    #: The scan stopped at :data:`MAX_SITES` indirect jumps: the counts are lower bounds.
    sites_truncated: bool = False
