"""Binary Ninja glue: find jumps, mirror their IL, read tables, and write solved tables back to the view."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Set, Tuple

import binaryninja as bn

from .core.errors import AnalysisCancelled, ParseError
from .core.evaluate import case_labels, evaluate
from .core.expr import constants
from .core.idiom import check_idiom, format_idiom, table_extent, value_extent
from .core.model import (DEFAULT_SLACK, MAX_EXPR_DEPTH, MAX_EXPR_NODES, MAX_SITES,
                         MAX_SSA_EXPANSIONS, MAX_TABLE_BYTES, U64, VALUE_SIZES, ArchInfo, ExprNode, Idiom,
                         LoadExtent, RemainingRow, ResolvedSite, Segment, SegmentMap, Site, Solution, SolvedRow,
                         TableVar, TruncationFinding, VRange, arch_profile, normalize_target)
from .core.reader import ByteReader
from .core.report import comment_line, merge_comment, strip_comment, tag_text
from .core.shapes import candidates, cases_fit, suggest
from .core.state import STATE_KEY, StateEntry, StateRead, encode_state, read_state
from .core.truncation import check_truncation, plan, value_table
from .core.validate import CodeCheck, decide, validate

__all__ = [
    "LOGGER_NAME", "READ_CHUNK", "TAG_TYPE", "ApplyItem", "ApplyOptions", "ApplySummary", "Scan", "SiteContext",
    "SiteRef", "apply_items", "arch_info", "code_check", "desired_branches", "find_site", "form_defaults",
    "function_starts", "load_state", "log", "mirror", "prepare", "read_range", "reader_for", "scan", "segment_map",
    "show_message", "show_report", "solve", "ui_enabled",
]

LOGGER_NAME = "Jump Table Solver"
TAG_TYPE = "Jump Table Solver"
TAG_ICON = chr(0x21C4)  # a two-way arrow
#: Bytes read from the view per call (with a cancellation check between calls).
READ_CHUNK = 0x10000
#: Most data variables listed inside one table.
MAX_INTRUDERS = 4096
#: Data variables inside a bound checked for being objects of their own; any beyond count as such.
MAX_FOREIGN_CHECKS = 64
MAX_LOGGED_ERRORS = 20
#: Functions scanned between two progress updates and cancellation polls.
_SCAN_POLL = 16
#: Functions listed, and targets checked against the view, between two cancellation polls.
_STARTS_POLL = 4096
_CODE_POLL = 256
#: Most answers one code check or orphan check remembers.
_MEMO_LIMIT = 65536
#: Nodes the IL mirror builds before it only adds leaves; what the frames in progress add afterwards (at most
#: two nodes per level of nesting and a phi) still stays well under MAX_EXPR_NODES.
_MIRROR_BUDGET = MAX_EXPR_NODES // 2

Progress = Optional[Callable[[str], None]]
Cancelled = Optional[Callable[[], bool]]


# --------------------------------------------------------------------------- logging / UI


def log(level: str, message: str) -> None:
    writer = {"debug": bn.log_debug, "info": bn.log_info, "warn": bn.log_warn, "error": bn.log_error}[level]
    writer(message, LOGGER_NAME)


def ui_enabled() -> bool:
    check = getattr(bn, "core_ui_enabled", None)
    try:
        return bool(check()) if callable(check) else False
    except Exception:  # a UI probe must never break a command
        return False


def show_message(title: str, text: str, *, error: bool = False, warning: bool = False) -> None:
    if error:
        icon = bn.MessageBoxIcon.ErrorIcon
    elif warning:
        icon = bn.MessageBoxIcon.WarningIcon
    else:
        icon = bn.MessageBoxIcon.InformationIcon
    bn.show_message_box(title, text, bn.MessageBoxButtonSet.OKButtonSet, icon)


def show_report(bv, title: str, markdown: str, plaintext: str) -> None:
    shower = getattr(bv, "show_markdown_report", None) if bv is not None else None
    if callable(shower):
        shower(title, markdown, plaintext)
    else:
        bn.show_markdown_report(title, markdown, plaintext)


def _check(cancelled: Cancelled, message: str = "cancelled") -> None:
    if cancelled is not None and cancelled():
        raise AnalysisCancelled(message)


# --------------------------------------------------------------------------- view -> core inputs


def arch_info(arch) -> ArchInfo:
    """The core's view of a Binary Ninja architecture."""
    name = str(getattr(arch, "name", "") or "unknown")
    size = getattr(arch, "address_size", 8)
    big = getattr(arch, "endianness", None) == bn.Endianness.BigEndian
    alignment = getattr(arch, "instr_alignment", 1)
    return arch_profile(name, size if isinstance(size, int) else 8, big, alignment if isinstance(alignment, int) else 1)


def segment_map(bv) -> SegmentMap:
    """The view's segments (the whole view as one readable, executable segment when it has none)."""
    found = []
    for segment in getattr(bv, "segments", None) or []:
        try:
            found.append(Segment(int(segment.start), int(segment.end), bool(getattr(segment, "readable", True)),
                                 bool(getattr(segment, "writable", False)), bool(getattr(segment, "executable", False))))
        except Exception as exc:  # an odd segment object must not stop the command
            log("debug", f"skipped a segment: {exc}")
    if not found:
        found.append(Segment(int(bv.start), int(bv.end), True, False, True))
    return SegmentMap.build(found)


def read_range(bv, start: int, length: int, cancelled: Cancelled = None) -> bytes:
    """Up to ``length`` bytes at ``start`` (never more than :data:`~.core.model.MAX_TABLE_BYTES`), read in
    :data:`READ_CHUNK` pieces; stops at the first short read."""
    out = bytearray()
    position = start
    end = start + min(max(0, length), MAX_TABLE_BYTES)
    while position < end:
        _check(cancelled, "cancelled while reading the table")
        wanted = min(READ_CHUNK, end - position)
        try:
            data = bytes(bv.read(position, wanted) or b"")[:wanted]
        except Exception:  # unmapped memory or an API difference: what was read so far is all there is
            data = b""
        out += data
        if len(data) < wanted:
            break
        position += wanted
    return bytes(out)


def reader_for(bv, start: int, length: int, big_endian: bool, cancelled: Cancelled = None) -> ByteReader:
    return ByteReader(read_range(bv, start, length, cancelled), start, big_endian)


def _too_big(extent: LoadExtent) -> bool:
    """Whether Binary Ninja's bound spans more bytes than any table is read for (checked before reading)."""
    return extent.byte_length > MAX_TABLE_BYTES


@dataclass
class SiteRef:
    """An indirect jump in the view: a function containing it, the source architecture and address."""

    function: Any
    arch: Any
    source: int


def _is_jump(llil) -> bool:
    operation = getattr(llil, "operation", None)
    return operation in (bn.LowLevelILOperation.LLIL_JUMP, bn.LowLevelILOperation.LLIL_JUMP_TO)


def _llils_at(function, address: int, arch) -> List[Any]:
    """Every LLIL instruction of the native instruction at ``address`` (one native instruction may lift to several,
    and the jump need not be the first); the first one only where the API has no list."""
    getter = getattr(function, "get_low_level_ils_at", None)
    if callable(getter):
        try:
            return list(getter(address, arch) or [])
        except Exception:  # an API difference: fall back to the first instruction
            pass
    try:
        llil = function.get_llil_at(address, arch)
    except Exception:
        return []
    return [llil] if llil is not None else []


def _jump_llil(function, address: int, arch) -> Optional[Any]:
    """The LLIL jump at ``address``, else its first LLIL instruction (``None`` without IL)."""
    found = _llils_at(function, address, arch)
    return next((llil for llil in found if _is_jump(llil)), found[0] if found else None)


def _same_function(one, other) -> bool:
    try:
        return one is other or (one is not None and one == other)
    except Exception:
        return False


def _block_of(bv, function, address: int):
    """The basic block of ``function`` that contains ``address``, whatever its architecture (ARM or Thumb)."""
    getter = getattr(bv, "get_basic_blocks_at", None)
    if callable(getter):
        try:
            for block in list(getter(address) or []):
                if _same_function(getattr(block, "function", None), function):
                    return block
        except Exception:  # an API difference: ask the function (its own architecture only)
            pass
    try:
        return function.get_basic_block_at(address)
    except Exception:
        return None


def find_site(bv, address: int) -> Optional[SiteRef]:
    """The indirect jump of the block at ``address`` (unresolved ones first), else ``address`` if it is a jump."""
    try:
        functions = list(bv.get_functions_containing(address) or [])
    except Exception:
        functions = []
    for function in functions:
        block = _block_of(bv, function, address)
        low, high = (block.start, block.end) if block is not None else (address, address + 1)
        try:
            unresolved = list(function.unresolved_indirect_branches or [])
        except Exception:
            unresolved = []
        for arch, source in unresolved:
            if low <= source < high:
                return SiteRef(function, arch, int(source))
        try:
            branches = list(function.indirect_branches or [])
        except Exception:
            branches = []
        for branch in branches:
            if low <= branch.source_addr < high:
                return SiteRef(function, branch.source_arch, int(branch.source_addr))
        arch = getattr(block, "arch", None) or function.arch
        if any(_is_jump(llil) for llil in _llils_at(function, address, arch)):
            return SiteRef(function, arch, int(address))
    return None


# --------------------------------------------------------------------------- MLIL -> ExprNode


def _fits(*values: int) -> bool:
    return all(-(1 << 63) <= value <= U64 for value in values)


def _vrange(instruction) -> Optional[VRange]:
    """The value set Binary Ninja gives ``instruction`` as one range, or ``None`` (no single range of 64-bit
    values: undetermined, several ranges, an irregular set, a value of an unexpected type)."""
    try:
        values = instruction.possible_values
    except Exception:
        return None
    kind = getattr(values, "type", None)
    try:
        if kind in (bn.RegisterValueType.ConstantValue, bn.RegisterValueType.ConstantPointerValue):
            value = int(values.value)
            return VRange(value, value, 1, value < 0) if _fits(value) else None
        if kind in (bn.RegisterValueType.UnsignedRangeValue, bn.RegisterValueType.SignedRangeValue):
            ranges = list(values.ranges)
            if len(ranges) != 1:
                return None
            item = ranges[0]
            start, end, step = int(item.start), int(item.end), int(item.step)
            if not _fits(start, end, step):
                return None
            return VRange(start, end, step, kind == bn.RegisterValueType.SignedRangeValue)
        if kind == bn.RegisterValueType.InSetOfValues:
            numbers = sorted(int(v) for v in list(values.values)[:65537])
            if len(numbers) < 2 or len(numbers) > 65536 or not _fits(numbers[0], numbers[-1]):
                return None
            step = numbers[1] - numbers[0]
            if step < 1 or any(b - a != step for a, b in zip(numbers, numbers[1:])):
                return None
            return VRange(numbers[0], numbers[-1], step, numbers[0] < 0)
    except Exception:  # a value set of an unexpected shape
        return None
    return None


_BINARY = {"MLIL_ADD": "add", "MLIL_SUB": "sub", "MLIL_MUL": "mul", "MLIL_LSL": "lsl"}
_UNARY = {"MLIL_ZX": "zx", "MLIL_SX": "sx"}


def _ssa_key(ssa) -> Tuple[Any, ...]:
    """A stable key of an SSA variable: the variable's identifier (unique within its function) and version, the
    name only where there is no identifier (two variables may share a display name)."""
    variable = getattr(ssa, "var", ssa)
    try:
        identifier = getattr(variable, "identifier", None)
    except Exception:  # the identifier is computed by the core; any failure means "not available"
        identifier = None
    version = int(getattr(ssa, "version", 0) or 0)
    if isinstance(identifier, int) and not isinstance(identifier, bool):
        return ("id", identifier, version)
    return ("name", str(variable), version)


class _Mirror:
    """Builds an :class:`ExprNode` tree from SSA MLIL within the core's budgets.

    Every node made counts against :data:`_MIRROR_BUDGET` (phi nodes and
    leaves made past the budget included), and a shared SSA variable is
    reused only where its subtree fits under
    :data:`~.core.model.MAX_EXPR_DEPTH`: the result passes
    :func:`~.core.expr.check_tree`.
    """

    def __init__(self) -> None:
        self.nodes = 0
        self.expansions = 0
        self.expanded: Set[Tuple[Any, ...]] = set()
        self.built: Dict[Tuple[Any, ...], ExprNode] = {}
        self.heights: Dict[int, int] = {}

    def node(self, op: str, size: int, value: Optional[int] = None, children: Tuple[ExprNode, ...] = (),
             vrange: Optional[VRange] = None) -> ExprNode:
        self.nodes += 1
        made = ExprNode(op, size, value, children, vrange)
        self.heights[id(made)] = 1 + max((self.heights.get(id(child), 1) for child in children), default=0)
        return made

    def leaf(self, op: str, instruction, size: int = 0) -> ExprNode:
        return self.node(op, size, None, (), _vrange(instruction))

    def build(self, instruction, depth: int) -> ExprNode:
        size = getattr(instruction, "size", 0)
        size = size if isinstance(size, int) and not isinstance(size, bool) and 0 <= size <= 16 else 0
        if depth >= MAX_EXPR_DEPTH - 1 or self.nodes >= _MIRROR_BUDGET:
            return self.leaf("other", instruction, size)
        operation = getattr(getattr(instruction, "operation", None), "name", "")
        if operation in ("MLIL_JUMP", "MLIL_JUMP_TO"):
            return self.node("jump", size, None, (self.build(instruction.dest, depth + 1),))
        if operation in ("MLIL_LOAD_SSA", "MLIL_LOAD"):
            return self.node("load", size, None, (self.build(instruction.src, depth + 1),), _vrange(instruction))
        if operation in _BINARY:
            children = (self.build(instruction.left, depth + 1), self.build(instruction.right, depth + 1))
            return self.node(_BINARY[operation], size, None, children, _vrange(instruction))
        if operation in _UNARY:
            return self.node(_UNARY[operation], size, None, (self.build(instruction.src, depth + 1),),
                             _vrange(instruction))
        if operation in ("MLIL_CONST", "MLIL_CONST_PTR"):
            value = instruction.constant
            if isinstance(value, int) and not isinstance(value, bool) and -(1 << 63) <= value <= U64:
                return self.node("const", size, value)
            return self.leaf("other", instruction, size)
        if operation == "MLIL_VAR_SSA":
            return self.variable(instruction, size, depth)
        return self.leaf("other", instruction, size)

    def variable(self, instruction, size: int, depth: int) -> ExprNode:
        vrange = _vrange(instruction)
        ssa = instruction.src
        key = _ssa_key(ssa)
        shared = self.built.get(key)
        if shared is not None:
            if depth + self.heights.get(id(shared), MAX_EXPR_DEPTH) <= MAX_EXPR_DEPTH:
                return shared  # the same SSA variable is one shared node
            return self.node("var", size, None, (), vrange)  # too deep here to share the expansion
        if key in self.expanded or self.expansions >= MAX_SSA_EXPANSIONS:
            return self.node("var", size, None, (), vrange)  # a cycle through a phi, or out of budget
        self.expanded.add(key)
        self.expansions += 1
        try:
            il_function = instruction.function  # the SSA MLIL function the expression belongs to
            definition = il_function.get_ssa_var_definition(ssa)
        except Exception:
            definition = None
        name = getattr(getattr(definition, "operation", None), "name", "")
        if name == "MLIL_SET_VAR_SSA":
            node = self.node("var", size, None, (self.build(definition.src, depth + 1),), vrange)
        elif name == "MLIL_VAR_PHI":
            phi = self.node("phi", size, None, (), _vrange(definition))
            node = self.node("var", size, None, (phi,), vrange)
        else:
            node = self.node("var", size, None, (), vrange)
        self.built[key] = node
        return node


def mirror(instruction) -> Optional[ExprNode]:
    """The jump's SSA MLIL as an :class:`ExprNode` tree (``None`` when there is no jump IL)."""
    if instruction is None:
        return None
    try:
        ssa = instruction.ssa_form
    except Exception:
        ssa = instruction
    if ssa is None:
        return None
    name = getattr(getattr(ssa, "operation", None), "name", "")
    if name not in ("MLIL_JUMP", "MLIL_JUMP_TO"):
        return None
    try:
        return _Mirror().build(ssa, 0)
    except Exception as exc:  # an IL object of an unexpected shape
        log("debug", f"could not read the jump's IL: {exc}")
        return None


def jump_tree(function, arch, source: int) -> Optional[ExprNode]:
    try:
        llil = _jump_llil(function, source, arch)
        mlil = getattr(llil, "mlil", None) if llil is not None else None
    except Exception:
        return None
    return mirror(mlil)


# --------------------------------------------------------------------------- per-site context


class _OtherStarts:
    """``address in other_starts``: a function starts there that is not one of the jump's own (no set is copied)."""

    __slots__ = ("starts", "own")

    def __init__(self, starts: frozenset, own: frozenset) -> None:
        self.starts = starts
        self.own = own

    def __contains__(self, address: object) -> bool:
        return address in self.starts and address not in self.own


class _Orphans:
    """``address in orphans``: every function starting there was created by Binary Ninja on its own, lies within
    :data:`~.core.model.DEFAULT_SLACK` of the jump's functions, and no code outside them refers to it (a case
    block a linear sweep made a function before the switch was resolved: only a warning).  Answers are
    remembered (up to :data:`_MEMO_LIMIT`).
    """

    def __init__(self, bv, hull: Tuple[int, int], slack: int = DEFAULT_SLACK) -> None:
        self.bv = bv
        self.low, self.high = hull
        self.slack = slack
        self.known: Dict[int, bool] = {}

    def __contains__(self, address: object) -> bool:
        if not isinstance(address, int):
            return False
        answer = self.known.get(address)
        if answer is None:
            answer = self._orphan(address)
            if len(self.known) < _MEMO_LIMIT:
                self.known[address] = answer
        return answer

    def _orphan(self, address: int) -> bool:
        if not self.low - self.slack <= address <= self.high + self.slack:
            return False
        bv = self.bv
        try:
            getter = getattr(bv, "get_functions_at", None)
            functions = list(getter(address) or []) if callable(getter) else [bv.get_function_at(address)]
            functions = [f for f in functions if f is not None]
            if not functions or not all(bool(getattr(f, "auto", False)) for f in functions):
                return False
            for count, ref in enumerate(bv.get_code_refs(address)):
                if count >= 64 or not self.low <= int(ref.address) <= self.high:
                    return False  # called or referenced from elsewhere: a function of its own
        except Exception:  # an API difference: keep the strict rule
            return False
        return True


@dataclass
class SiteContext:
    """Everything the core needs about one jump, and the Binary Ninja objects to write back to.

    ``starts`` (every function start, shared by the jumps of a scan) and
    ``own`` (the jump's functions) are kept apart: :attr:`other_starts`
    tests both without copying the large set.  ``pairs`` maps the raw form
    of each current target to its ``(architecture, address)``, which
    re-applied targets keep.
    """

    ref: SiteRef
    info: ArchInfo
    site: Site
    functions: List[Any]
    segments: SegmentMap
    hull: Tuple[int, int]
    starts: frozenset
    own: frozenset
    image_base: int
    tree: Optional[ExprNode]
    current: List[Tuple[Any, int, bool]]
    entry: Optional[StateEntry] = None
    orphans: Any = frozenset()
    pairs: Dict[int, Tuple[Any, int]] = field(default_factory=dict)

    @property
    def key(self) -> Tuple[str, int]:
        return self.site.arch_name, self.site.source

    @property
    def other_starts(self) -> _OtherStarts:
        return _OtherStarts(self.starts, self.own)


def _arch_name(arch) -> str:
    return str(getattr(arch, "name", "") or "unknown")


def _functions_with_jump(bv, ref: SiteRef) -> List[Any]:
    try:
        found = list(bv.get_functions_containing(ref.source) or [])
    except Exception:
        found = []
    name = _arch_name(ref.arch)
    same = [f for f in found if _arch_name(getattr(f, "arch", None)) == name]
    if ref.function not in same:
        same.insert(0, ref.function)
    return same


def _current_branches(function, source: int, arch) -> List[Tuple[Any, int, bool]]:
    try:
        branches = list(function.get_indirect_branches_at(source, arch) or [])
    except Exception:
        return []
    return [(b.dest_arch, int(b.dest_addr), bool(b.auto_defined)) for b in branches]


def function_starts(bv, cancelled: Cancelled = None, functions=None) -> frozenset:
    """Every function start of the view (or of ``functions``, listed already); cancellable."""
    found: Set[int] = set()
    for index, function in enumerate(getattr(bv, "functions", None) or [] if functions is None else functions):
        if index % _STARTS_POLL == 0:
            _check(cancelled, "cancelled while listing the functions")
        try:
            found.add(int(function.start))
        except Exception:  # an odd function object is not a start
            continue
    return frozenset(found)


def prepare(bv, ref: SiteRef, *, state: Optional[Dict[Tuple[str, int], StateEntry]] = None,
            segments: Optional[SegmentMap] = None, starts: Optional[frozenset] = None,
            cancelled: Cancelled = None) -> SiteContext:
    """Collect the context of the jump ``ref`` (``segments`` and ``starts``, all function starts, may be shared)."""
    info = arch_info(ref.arch)
    functions = _functions_with_jump(bv, ref)
    lows = [int(getattr(f, "lowest_address", f.start)) for f in functions]
    highs = [int(getattr(f, "highest_address", f.start)) for f in functions]
    hull = (min(lows), max(highs))
    if starts is None:
        starts = function_starts(bv, cancelled)
    own = frozenset(int(f.start) for f in functions)
    site = Site(info.name, ref.source, int(ref.function.start))
    entry = (state or {}).get((info.name, ref.source))
    current = _current_branches(ref.function, ref.source, ref.arch)
    ctx = SiteContext(ref, info, site, functions, segments or segment_map(bv), hull, frozenset(starts), own,
                      int(getattr(bv, "start", 0)), jump_tree(ref.function, ref.arch, ref.source), current, entry,
                      _Orphans(bv, hull))
    ctx.pairs = {raw_target(ctx, arch, address): (arch, address) for arch, address, _auto in current}
    return ctx


# --------------------------------------------------------------------------- solving


def raw_target(ctx: SiteContext, arch, address: int) -> int:
    """A branch target as the core writes it: Thumb targets of an ARM jump keep bit 0 set."""
    if ctx.info.interworking and _arch_name(arch) != ctx.info.name and _arch_name(arch).lower().startswith("thumb"):
        return address | 1
    return address


def branch_target(ctx: SiteContext, raw: int) -> Tuple[Any, int]:
    """``(architecture, address)`` of a raw target: a current branch keeps its own architecture; other odd
    targets on ARM/Thumb are Thumb code (interworking)."""
    pair = ctx.pairs.get(raw)
    if pair is not None:
        return pair
    if ctx.info.interworking and raw & 1:
        try:
            arch, address = ctx.ref.arch.get_associated_arch_by_address(raw)
            return arch, int(address)
        except Exception:
            return ctx.ref.arch, raw & ~1
    return ctx.ref.arch, raw


def current_raw(ctx: SiteContext) -> List[int]:
    return [raw_target(ctx, arch, address) for arch, address, _auto in ctx.current]


Branch = Tuple[int, Any, int]  # (raw target, architecture, address)


def _distinct_branches(ctx: SiteContext, raws: Sequence[int]) -> List[Branch]:
    """The distinct branches ``raws`` name (by :func:`branch_target`: an even Thumb target and its odd raw form
    are one branch), each with the first raw form that names it."""
    seen_raw: Set[int] = set()
    seen: Set[Tuple[str, int]] = set()
    found: List[Branch] = []
    for raw in raws:
        if raw in seen_raw:
            continue
        seen_raw.add(raw)
        arch, address = branch_target(ctx, raw)
        key = (_arch_name(arch), address)
        if key not in seen:
            seen.add(key)
            found.append((raw, arch, address))
    return found


def _kept_sources(ctx: SiteContext) -> List[int]:
    kept = [raw_target(ctx, arch, address) for arch, address, auto in ctx.current if auto]
    if ctx.entry is not None:
        kept += list(ctx.entry.auto)
    return kept


def kept_raw(ctx: SiteContext) -> List[int]:
    """Binary Ninja's own targets, which every apply keeps: the current auto targets and those kept earlier."""
    return [raw for raw, _arch, _address in _distinct_branches(ctx, _kept_sources(ctx))]


def desired_branches(ctx: SiteContext, targets: Sequence[int]) -> List[Branch]:
    """The branches an apply of ``targets`` writes: :func:`kept_raw`'s first, then those of ``targets``."""
    return _distinct_branches(ctx, _kept_sources(ctx) + list(targets))


def desired_raw(ctx: SiteContext, targets: Sequence[int]) -> List[int]:
    return [raw for raw, _arch, _address in desired_branches(ctx, targets)]


def code_addresses(ctx: SiteContext, raws: Sequence[int]) -> List[int]:
    return [normalize_target(ctx.info, raw)[0] for raw in raws]


def _code_reasons(bv, ctx: SiteContext, address: int, thumb: bool) -> Tuple[Optional[str], Optional[str]]:
    """``(why address is not code, why it is doubtful)`` from the view's section semantics, its disassembler and
    the instructions of the basic blocks already there."""
    pair = ctx.pairs.get(address | 1 if thumb else address)
    if pair is not None:
        arch = pair[0]
    elif thumb and ctx.info.interworking:
        arch = None  # the Thumb architecture is only named when the branch is written
    else:
        arch = ctx.ref.arch
    hard: Optional[str] = None
    semantics = getattr(bv, "is_offset_code_semantics", None)
    if callable(semantics):
        try:
            if not semantics(address):
                hard = "not in a code section"
        except Exception:  # an API difference: the segment check stands alone
            pass
    if hard is None and arch is not None:
        length = getattr(bv, "get_instruction_length", None)
        if callable(length):
            try:
                if int(length(address, arch) or 0) <= 0:
                    hard = "not a valid instruction"
            except Exception:  # an API difference: no disassembly check
                pass
    soft: Optional[str] = None
    blocks_at = getattr(bv, "get_basic_blocks_at", None)
    if callable(blocks_at):
        try:
            for block in list(blocks_at(address) or [])[:16]:
                name = _arch_name(getattr(block, "arch", None))
                if (arch is not None and name != _arch_name(arch)) or \
                        (arch is None and not name.lower().startswith("thumb")):
                    continue
                found, start = block.get_instruction_containing_address(address)
                if found and int(start) != address:
                    soft = f"inside the instruction at {int(start):#x}"
                    break
        except Exception:  # an API difference: no overlap check
            pass
    return hard, soft


def code_check(bv, ctx: SiteContext, cancelled: Cancelled = None) -> CodeCheck:
    """The view's check that a target of ``ctx`` is code (see :func:`~.core.validate.validate`): it must lie in
    a code section and decode as an instruction; starting inside an instruction of a known basic block makes it
    doubtful.  Answers are remembered; ``cancelled`` is polled every 256 new targets."""
    memo: Dict[Tuple[int, bool], Tuple[Optional[str], Optional[str]]] = {}
    asked = [0]

    def check(address: int, thumb: bool) -> Tuple[Optional[str], Optional[str]]:
        key = (address, bool(thumb))
        known = memo.get(key)
        if known is not None:
            return known
        asked[0] += 1
        if asked[0] % _CODE_POLL == 0:
            _check(cancelled, "cancelled while checking the targets")
        answer = _code_reasons(bv, ctx, address, bool(thumb))
        if len(memo) < _MEMO_LIMIT:
            memo[key] = answer
        return answer

    return check


def _readers(bv, idiom: Idiom, info: ArchInfo, cancelled: Cancelled) -> List[Optional[ByteReader]]:
    """The bytes of ``idiom``'s table and value table (``None`` for instruction slots and without a value table)."""
    return [None if span is None else reader_for(bv, span[0], span[1], info.big_endian, cancelled)
            for span in (table_extent(idiom), value_extent(idiom))]


def solve(bv, ctx: SiteContext, idiom: Idiom, *, max_entries: int, allow_partial: bool,
          cancelled: Cancelled = None) -> Solution:
    """Decode and validate ``idiom`` at the jump of ``ctx`` (raises ParseError for an invalid idiom)."""
    check_idiom(idiom, ctx.info, max_entries)
    table, values = _readers(bv, idiom, ctx.info, cancelled)
    resolution = evaluate(idiom, table, values, ctx.info, ctx.site.source, should_cancel=cancelled)
    verdicts = validate(resolution, ctx.info, ctx.segments, hull=ctx.hull, other_function_starts=ctx.other_starts,
                        soft_function_starts=ctx.orphans, code_check=code_check(bv, ctx, cancelled),
                        should_cancel=cancelled)
    targets, blocked = decide(verdicts, allow_partial, resolution.problems)
    return Solution(ctx.site, resolution, verdicts, targets, blocked, tuple(int(f.start) for f in ctx.functions))


def _value_hint(ctx: SiteContext) -> Optional[LoadExtent]:
    try:
        return value_table(ctx.tree, ctx.info)
    except ParseError:
        return None


def form_defaults(bv, ctx: SiteContext, max_entries: int,
                  cancelled: Cancelled = None) -> Tuple[Optional[Idiom], Dict[str, Any], str]:
    """``(idiom, field defaults, note)`` that pre-fill the dialog: the stored idiom, else Binary Ninja's bound
    and an unconfirmed shape suggestion (a value table's bound when only that has one)."""
    if ctx.entry is not None:
        return ctx.entry.idiom, {}, "Pre-filled with the idiom applied to this jump earlier."
    extent: Optional[LoadExtent] = None
    try:
        extent = plan(ctx.tree, ctx.info)
    except ParseError as exc:
        log("debug", f"no bound for {ctx.site.source:#x}: {exc}")
    if extent is None:
        hint = _value_hint(ctx)
        if hint is not None:
            return None, {"table": 0, "count": 1, "values": hint.table, "vsize": VALUE_SIZES.index(hint.entry_size),
                          "vcount": hint.count}, (
                f"Binary Ninja gives no bound for the jump table, but one for a value table: {hint.count} entries "
                f"of {hint.entry_size} bytes at {hint.table:#x}. Fill in the jump table.")
        return None, {"table": 0, "count": 1}, "Binary Ninja gives no bound for this jump's table: fill in the idiom."
    fits = cases_fit(extent.first_index, extent.count)
    first = extent.first_index if fits else 0
    defaults = {"table": extent.table, "count": extent.count, "size": (1, 2, 4, 8).index(extent.entry_size),
                "stride": extent.stride, "first": first}
    if extent.count > max_entries:
        return None, defaults, (f"Binary Ninja's bound: {extent.count} entries at {extent.table:#x}, more than the "
                                f"maxEntries setting ({max_entries}).")
    if _too_big(extent):
        return None, defaults, (f"Binary Ninja's bound: {extent.count} entries at {extent.table:#x}, more than "
                                f"{MAX_TABLE_BYTES} bytes.")
    reader = reader_for(bv, extent.table, extent.byte_length, ctx.info.big_endian, cancelled)
    shapes = candidates(extent, ctx.info, source=ctx.site.source, image_base=ctx.image_base,
                        constants=constants(ctx.tree, ctx.info))
    guess = suggest(shapes, reader, ctx.info, ctx.segments, ctx.hull, source=ctx.site.source,
                    other_starts=ctx.other_starts, soft_starts=ctx.orphans, code_check=code_check(bv, ctx, cancelled),
                    should_cancel=cancelled)
    note = f"Binary Ninja's bound: {extent.count} entries of {extent.entry_size} bytes at {extent.table:#x}."
    if not fits:
        note += f" Its first index {extent.first_index} gives no 64-bit cases: first= is 0."
    if guess is not None:
        return guess, {}, note + " The shape below is a guess: check it in the preview."
    return None, defaults, note + " No table shape decoded to valid code: fill in the rest."


# --------------------------------------------------------------------------- stored state


def _read_stored(bv, cancelled: Cancelled = None) -> Tuple[Dict[Tuple[str, int], StateEntry], StateRead]:
    """:func:`load_state`'s entries and what was read."""
    try:
        text = bv.query_metadata(STATE_KEY)
    except Exception:  # no metadata API, or KeyError when nothing is stored
        return {}, StateRead()
    start = int(getattr(bv, "start", 0))
    size = getattr(getattr(bv, "arch", None), "address_size", 8)  # odd values count as 8
    try:
        read = read_state(text, start=start, address_size=size, should_cancel=cancelled)
    except ParseError as exc:
        log("warn", f"the stored {STATE_KEY} is ignored: {exc}")
        return {}, StateRead()
    for reason, count in read.reasons().items():
        log("warn", f"at least {count} stored sites were ignored ({reason}); they are kept in the stored state")
    return {(e.arch, (start + e.offset) & U64): e for e in read.entries}, read


def load_state(bv, cancelled: Cancelled = None) -> Dict[Tuple[str, int], StateEntry]:
    """The applied idioms stored in the view, keyed by ``(arch name, jump address)`` (empty when corrupt); sites
    that cannot be read (say, too wide for the view) are left out with a warning, and writing keeps them."""
    return _read_stored(bv, cancelled)[0]


# --------------------------------------------------------------------------- scanning


@dataclass
class Scan:
    findings: List[Tuple[TruncationFinding, SiteContext]] = field(default_factory=list)
    remaining: List[RemainingRow] = field(default_factory=list)
    solved: List[SolvedRow] = field(default_factory=list)
    sites: int = 0
    truncated: bool = False
    ignored: int = 0  # unreadable stored sites


def _table_var(bv, address: int) -> Optional[TableVar]:
    try:
        variable = bv.get_data_var_at(address)
    except Exception:
        return None
    if variable is None or int(getattr(variable, "address", address)) != address:
        return None
    var_type = getattr(variable, "type", None)
    count = getattr(var_type, "count", None)
    element = getattr(var_type, "element_type", None)
    if not isinstance(count, int) or element is None:
        return None
    width = getattr(element, "width", 0)
    return TableVar(address, int(width or 0), bool(getattr(element, "signed", False)), count,
                    not bool(getattr(variable, "auto_discovered", True)))


def _data_var_starts(bv, start: int, end: int) -> Tuple[int, ...]:
    found: List[int] = []
    position = start
    while len(found) < MAX_INTRUDERS:
        try:
            following = int(bv.get_next_data_var_start_after(position))
        except Exception:
            break
        if following <= position or following >= end:
            break
        found.append(following)
        position = following
    return tuple(found)


def _own_object(bv, address: int) -> bool:
    """Whether the data variable at ``address`` is an object of its own: an array (another table) or an address
    that code refers to."""
    try:
        variable = bv.get_data_var_at(address)
    except Exception:
        variable = None
    count = getattr(getattr(variable, "type", None), "count", None)
    if isinstance(count, int) and not isinstance(count, bool) and count >= 2:
        return True
    try:
        return next(iter(bv.get_code_refs(address)), None) is not None
    except Exception:  # an API difference: no reference check
        return False


def _foreign_vars(bv, starts: Sequence[int]) -> Tuple[int, ...]:
    """The data variables of ``starts`` that are objects of their own (those past the first
    :data:`MAX_FOREIGN_CHECKS` count as such: too many to tell)."""
    found: List[int] = []
    for index, address in enumerate(starts):
        if index >= MAX_FOREIGN_CHECKS:
            found.extend(starts[index:])
            break
        if _own_object(bv, address):
            found.append(address)
    return tuple(found)


def check_site(bv, ctx: SiteContext, *, max_entries: int, cancelled: Cancelled = None) -> TruncationFinding:
    """Whether Binary Ninja cut the resolved table of ``ctx`` short (see :func:`~.core.truncation.check_truncation`).

    The table is read only when its bound is within ``max_entries`` and
    :data:`~.core.model.MAX_TABLE_BYTES`.
    """
    extent = None
    try:
        extent = plan(ctx.tree, ctx.info)
    except ParseError:
        extent = None
    reader = ByteReader(b"", 0)
    table_var = None
    starts: Tuple[int, ...] = ()
    foreign: Tuple[int, ...] = ()
    if extent is not None and extent.count <= max_entries and not _too_big(extent):
        reader = reader_for(bv, extent.table, extent.byte_length, ctx.info.big_endian, cancelled)
        table_var = _table_var(bv, extent.table)
        starts = _data_var_starts(bv, extent.table, extent.table + extent.byte_length)
        foreign = _foreign_vars(bv, starts)
    autos = frozenset(raw_target(ctx, arch, address) for arch, address, auto in ctx.current if auto)
    resolved = ResolvedSite(ctx.site, autos, ctx.tree, table_var, starts[0] if starts else None, ctx.hull,
                            ctx.image_base, starts, ctx.other_starts, foreign, ctx.orphans,
                            starts[MAX_FOREIGN_CHECKS:])
    return check_truncation(resolved, reader, ctx.info, ctx.segments, max_entries=max_entries,
                            code_check=code_check(bv, ctx, cancelled), should_cancel=cancelled)


def _writable(bv, ctx: SiteContext, address: int) -> bool:
    """Whether ``address`` is writable as Binary Ninja's analysis sees it (section semantics, else the segment)."""
    check = getattr(bv, "is_offset_writable_semantics", None)
    if callable(check):
        try:
            return bool(check(address))
        except Exception:  # an API difference: fall back to the segment flags
            pass
    return ctx.segments.writable(address)


def remaining_row(bv, ctx: SiteContext, *, max_entries: int, lookup_limit: int,
                  cancelled: Cancelled = None) -> RemainingRow:
    """An unresolved jump with its hints: Binary Ninja's bound and an unconfirmed suggestion."""
    try:
        extent = plan(ctx.tree, ctx.info)
    except ParseError:
        extent = None
    if extent is None:
        hint = _value_hint(ctx)
        if hint is not None:
            return RemainingRow(ctx.site, note=(f"no bound for the jump table load; the value table at "
                                                f"{hint.table:#x} has one ({hint.count} entries of "
                                                f"{hint.entry_size} bytes)"))
        return RemainingRow(ctx.site, note="no bound for the table load")
    writable = _writable(bv, ctx, extent.table)
    over = extent.count > lookup_limit
    if extent.count > max_entries:
        return RemainingRow(ctx.site, extent, None, writable, over, f"more entries than maxEntries ({max_entries})")
    if _too_big(extent):
        return RemainingRow(ctx.site, extent, None, writable, over,
                            f"the bound spans {extent.byte_length} bytes, more than {MAX_TABLE_BYTES}")
    reader = reader_for(bv, extent.table, extent.byte_length, ctx.info.big_endian, cancelled)
    shapes = candidates(extent, ctx.info, source=ctx.site.source, image_base=ctx.image_base,
                        constants=constants(ctx.tree, ctx.info))
    guess = suggest(shapes, reader, ctx.info, ctx.segments, ctx.hull, source=ctx.site.source,
                    other_starts=ctx.other_starts, soft_starts=ctx.orphans, code_check=code_check(bv, ctx, cancelled),
                    should_cancel=cancelled)
    note = "" if cases_fit(extent.first_index, extent.count) else \
        f"the first index {extent.first_index} gives no 64-bit cases: first= is 0"
    return RemainingRow(ctx.site, extent, format_idiom(guess) if guess is not None else None, writable, over, note)


def _analysis_pending(ctx: SiteContext) -> bool:
    """Whether Binary Ninja still has to update the analysis of one of the jump's functions."""
    for function in ctx.functions:
        try:
            if bool(getattr(function, "needs_update", False)):
                return True
        except Exception:  # an API difference: assume the analysis is done
            continue
    return False


def solved_row(bv, ctx: SiteContext, *, max_entries: int, allow_partial: bool = False,
               cancelled: Cancelled = None) -> SolvedRow:
    """A jump this plugin solved, checked again against the view's bytes and branches (``allow_partial``: the
    setting it was applied with, so targets that fail validation are left out as they were then)."""
    entry = ctx.entry
    assert entry is not None
    text = format_idiom(entry.idiom)
    try:
        solution = solve(bv, ctx, entry.idiom, max_entries=max(max_entries, entry.idiom.count),
                         allow_partial=allow_partial, cancelled=cancelled)
    except ParseError as exc:
        return SolvedRow(ctx.site, text, entry.origin, len(entry.targets), "invalid", str(exc))
    count = len(entry.targets) or len(desired_raw(ctx, solution.apply_targets))
    if solution.blocked:
        return SolvedRow(ctx.site, text, entry.origin, count, "invalid", solution.blocked)
    now = set(code_addresses(ctx, current_raw(ctx)))
    missing = [t for t in code_addresses(ctx, solution.apply_targets) if t not in now]
    if missing and _analysis_pending(ctx):
        return SolvedRow(ctx.site, text, entry.origin, count, "pending",
                         "Binary Ninja has not finished analysing the jump's function; check again later")
    if missing:
        return SolvedRow(ctx.site, text, entry.origin, count, "changed",
                         f"{len(missing)} targets of the idiom are not branches of the jump now")
    return SolvedRow(ctx.site, text, entry.origin, count, "ok")


def scan(bv, *, max_entries: int, lookup_limit: int = 4095, unresolved: bool = True, allow_partial: bool = False,
         progress: Progress = None, cancelled: Cancelled = None) -> Scan:
    """Walk every function: solved jumps (stored state), Binary Ninja's resolved jumps (truncation) and, with
    ``unresolved``, the jumps it could not resolve (with hints); ``allow_partial``: see :func:`solved_row`."""
    result = Scan()
    state, read = _read_stored(bv, cancelled)
    result.ignored = len(read.rejected)
    segments = segment_map(bv)
    functions = list(getattr(bv, "functions", None) or [])
    starts = function_starts(bv, cancelled, functions)
    seen: Set[Tuple[str, int]] = set()
    for index, function in enumerate(functions):
        if index % _SCAN_POLL == 0:
            _check(cancelled, "cancelled while scanning")
            if progress is not None:
                progress(f"function {index}/{len(functions)}, {len(seen)} jumps")
        if len(seen) >= MAX_SITES:
            result.truncated = True
            log("warn", f"more than {MAX_SITES} indirect jumps; the rest are not checked")
            break
        at = "a function"
        try:
            at = f"the function at {int(function.start):#x}"
            branches = list(function.indirect_branches or [])
            pending = list(function.unresolved_indirect_branches or []) if unresolved else []
        except Exception as exc:
            log("debug", f"skipped {at}: {exc}")
            continue
        sources: Dict[Tuple[str, int], Any] = {}
        for branch in branches:
            sources.setdefault((_arch_name(branch.source_arch), int(branch.source_addr)), branch.source_arch)
        for key, arch in sources.items():
            if key in seen:
                continue
            seen.add(key)
            ctx = prepare(bv, SiteRef(function, arch, key[1]), state=state, segments=segments, starts=starts)
            if ctx.entry is not None:
                result.solved.append(solved_row(bv, ctx, max_entries=max_entries, allow_partial=allow_partial,
                                                cancelled=cancelled))
            elif any(auto for _arch, _address, auto in ctx.current):
                result.findings.append((check_site(bv, ctx, max_entries=max_entries, cancelled=cancelled), ctx))
        for arch, source in pending:
            key = (_arch_name(arch), int(source))
            if key in seen:
                continue
            seen.add(key)
            ctx = prepare(bv, SiteRef(function, arch, int(source)), state=state, segments=segments, starts=starts)
            if ctx.entry is not None:
                result.solved.append(solved_row(bv, ctx, max_entries=max_entries, allow_partial=allow_partial,
                                                cancelled=cancelled))
            else:
                result.remaining.append(remaining_row(bv, ctx, max_entries=max_entries, lookup_limit=lookup_limit,
                                                      cancelled=cancelled))
    for key, entry in state.items():
        if key not in seen:
            site = Site(key[0], key[1], key[1])
            result.solved.append(SolvedRow(site, format_idiom(entry.idiom), entry.origin, len(entry.targets),
                                           "missing", "no function contains this jump now"))
    result.sites = len(seen)
    return result


# --------------------------------------------------------------------------- results -> view


@dataclass(frozen=True)
class ApplyOptions:
    type_tables: bool = True
    case_comments: bool = True
    tag_sites: bool = True


@dataclass
class ApplyItem:
    """One jump to write: the idiom, the validated new targets and their case labels."""

    ctx: SiteContext
    idiom: Idiom
    targets: Tuple[int, ...]
    labels: Tuple[Tuple[int, str], ...]
    origin: str = "manual"
    intruders: Tuple[int, ...] = ()


@dataclass
class ApplySummary:
    jumps: int = 0
    unchanged: int = 0
    branches_set: int = 0
    tables_typed: int = 0
    types_kept: int = 0
    tables_untyped: int = 0
    symbols_named: int = 0
    comments: int = 0
    tags: int = 0
    intruders_removed: int = 0
    intruders_kept: int = 0
    errors: int = 0
    cancelled: bool = False
    reverted: bool = False
    stored: bool = True
    state_ignored: int = 0  # unreadable stored sites, kept
    notes: List[str] = field(default_factory=list)

    def rows(self) -> List[Tuple[str, str]]:
        return [("Jumps written", str(self.jumps)), ("Jumps already up to date", str(self.unchanged)),
                ("Functions given user branches", str(self.branches_set)), ("Tables typed", str(self.tables_typed)),
                ("Existing types kept", str(self.types_kept)),
                ("Tables left untyped (user data inside)", str(self.tables_untyped)),
                ("Table symbols defined", str(self.symbols_named)),
                ("Comments added or updated", str(self.comments)), ("Jumps tagged", str(self.tags)),
                ("Intruding data variables removed", str(self.intruders_removed)),
                ("Intruding user data variables kept", str(self.intruders_kept)),
                (f"Errors (see the log; the first {MAX_LOGGED_ERRORS} are listed)", str(self.errors))] + \
            ([("Unreadable stored idioms kept (at least)", str(self.state_ignored))] if self.state_ignored else [])


def item_from_solution(ctx: SiteContext, solution: Solution, origin: str = "manual") -> ApplyItem:
    wanted = set(solution.apply_targets)
    labels = tuple((t, label) for t, label in case_labels(solution.resolution) if t in wanted)
    return ApplyItem(ctx, solution.resolution.idiom, solution.apply_targets, labels, origin)


def item_from_finding(bv, ctx: SiteContext, finding: TruncationFinding, cancelled: Cancelled = None) -> ApplyItem:
    """The repair of a repairable finding: the extended idiom, its new targets and every case labeled."""
    if finding.idiom is None:
        raise ValueError("only a repairable finding can be applied")
    table, values = _readers(bv, finding.idiom, ctx.info, cancelled)
    resolution = evaluate(finding.idiom, table, values, ctx.info, ctx.site.source, should_cancel=cancelled)
    return ApplyItem(ctx, finding.idiom, tuple(finding.extra_targets), case_labels(resolution), "repair",
                     tuple(finding.intruders))


class _UndoState:
    reverted = False


@contextmanager
def _undo_group(bv) -> Iterator[_UndoState]:
    """One undo step; an exception inside reverts every change made in it (where the API allows)."""
    state = _UndoState()
    transaction = getattr(bv, "undoable_transaction", None)
    if callable(transaction):
        try:
            with transaction():
                yield state
        except Exception:
            state.reverted = True
            raise
        return
    begin = getattr(bv, "begin_undo_actions", None)
    token = begin(True) if callable(begin) else None
    try:
        yield state
    except Exception:
        revert = getattr(bv, "revert_undo_actions", None)
        if callable(revert):
            revert(token)
            state.reverted = True
        else:
            _commit(bv, token)
        raise
    _commit(bv, token)


def _commit(bv, token) -> None:
    commit = getattr(bv, "commit_undo_actions", None)
    if callable(commit):
        commit(token)


class _Writer:
    """Writes one batch of jumps; one failing write never stops the others."""

    def __init__(self, bv, summary: ApplySummary, options: ApplyOptions, cancelled: Cancelled) -> None:
        self.bv = bv
        self.summary = summary
        self.options = options
        self.cancelled = cancelled
        self.tag_ready: Optional[bool] = None

    def check(self) -> None:
        _check(self.cancelled, "cancelled while applying")

    def error(self, text: str) -> None:
        self.summary.errors += 1
        if self.summary.errors <= MAX_LOGGED_ERRORS:
            log("warn", text)
        elif self.summary.errors == MAX_LOGGED_ERRORS + 1:
            log("warn", f"more errors follow; only the first {MAX_LOGGED_ERRORS} are logged")

    def branches(self, item: ApplyItem, desired: List[Branch]) -> None:
        ctx = item.ctx
        pairs = [(arch, address) for _raw, arch, address in desired]  # already distinct (desired_branches)
        for function in ctx.functions:
            try:
                function.set_user_indirect_branches(ctx.site.source, pairs, ctx.ref.arch)
                self.summary.branches_set += 1
            except Exception as exc:
                self.error(f"could not set the branches of {ctx.site.source:#x} in {function.start:#x}: {exc}")

    def element_type(self, item: ApplyItem):
        idiom = item.idiom
        if idiom.kind == "absolute" and idiom.entry_size == item.ctx.info.address_size and not idiom.shift:
            return bn.Type.pointer(item.ctx.ref.arch, bn.Type.void())
        return bn.Type.int(idiom.entry_size, idiom.signed)

    def user_data_inside(self, address: int, length: int) -> Optional[int]:
        """The first user data variable that starts inside ``length`` bytes at ``address`` (after its start)."""
        try:
            for start in _data_var_starts(self.bv, address, address + length):
                variable = self.bv.get_data_var_at(start)
                if variable is not None and not getattr(variable, "auto_discovered", True):
                    return start
        except Exception:  # an API difference: nothing known inside
            return None
        return None

    def typed_array(self, address: int, element, count: int, length: int, name: str) -> None:
        inside = self.user_data_inside(address, length)
        if inside is not None:
            # Defining the array would replace the user's variable: leave the table untyped instead.
            self.summary.tables_untyped += 1
            self.summary.notes.append(f"left the table at {address:#x} untyped: the user data variable at "
                                      f"{inside:#x} lies inside it")
            return
        try:
            existing = self.bv.get_data_var_at(address)
            if existing is not None and not getattr(existing, "auto_discovered", True):
                old = getattr(existing, "type", None)
                if not (str(getattr(old, "element_type", None)) == str(element) and
                        isinstance(getattr(old, "count", None), int) and old.count < count):
                    self.summary.types_kept += 1
                    self.summary.notes.append(f"kept the user type of {address:#x}")
                    return
            self.bv.define_user_data_var(address, bn.Type.array(element, count))
            self.summary.tables_typed += 1
        except Exception as exc:
            self.error(f"could not type the table at {address:#x}: {exc}")
            return
        try:
            symbol = self.bv.get_symbol_at(address)
            if symbol is None or getattr(symbol, "auto", False):
                self.bv.define_user_symbol(bn.Symbol(bn.SymbolType.DataSymbol, address, name))
                self.summary.symbols_named += 1
        except Exception as exc:
            self.error(f"could not name the table at {address:#x}: {exc}")

    def tables(self, item: ApplyItem) -> None:
        idiom = item.idiom
        span = table_extent(idiom)
        if span is None or (idiom.stride and idiom.stride != idiom.entry_size) or idiom.field_offset:
            return  # instruction slots and strided tables are commented, not typed
        self.typed_array(idiom.table, self.element_type(item), idiom.count, span[1], f"jump_table_{idiom.table:x}")
        if idiom.value_table is not None:
            self.typed_array(idiom.value_table, bn.Type.int(idiom.value_size, False), idiom.value_count,
                             idiom.value_count * idiom.value_size, f"jump_table_index_{idiom.value_table:x}")

    def intruders(self, item: ApplyItem) -> None:
        for address in item.intruders:
            try:
                variable = self.bv.get_data_var_at(address)
                if variable is None:
                    continue
                if getattr(variable, "auto_discovered", False):
                    self.bv.undefine_data_var(address, True)
                    self.summary.intruders_removed += 1
                else:
                    self.summary.intruders_kept += 1
                    self.summary.notes.append(f"kept the user data variable at {address:#x} inside the table")
            except Exception as exc:
                self.error(f"could not remove the data variable at {address:#x}: {exc}")

    def comment(self, ctx: SiteContext, address: int, change: Callable[[str], str]) -> None:
        """Rewrite the comment at ``address`` with ``change`` where it is held: a function of the jump containing
        it, else another function that does, else the jump's function when near it, else the view."""
        low, high = ctx.hull
        try:
            holders = list(self.bv.get_functions_containing(address) or [])
        except Exception:
            holders = []
        owner = next((f for f in holders if f in ctx.functions), holders[0] if holders else None)
        if owner is None and low - DEFAULT_SLACK <= address <= high + DEFAULT_SLACK:
            owner = ctx.ref.function
        try:
            target = owner if owner is not None else self.bv
            existing = target.get_comment_at(address) or ""
            updated = change(existing)
            if updated != existing:
                target.set_comment_at(address, updated)
                self.summary.comments += 1
        except Exception as exc:
            self.error(f"could not comment {address:#x}: {exc}")

    def comments(self, item: ApplyItem) -> None:
        """Label each target with its cases; take this plugin's line for the jump off every target of the earlier
        idiom that the new one does not label (other lines are kept)."""
        ctx = item.ctx
        source = ctx.site.source
        labeled: Set[int] = set()
        for index, (raw, label) in enumerate(item.labels):
            if index % 256 == 0:
                self.check()
            address = normalize_target(ctx.info, raw)[0]
            labeled.add(address)
            self.comment(ctx, address, partial(merge_comment, line=comment_line(label, source), source=source))
        if ctx.entry is None:
            return
        earlier = ctx.entry.targets or self.earlier_targets(ctx, ctx.entry.idiom)
        stale = [a for a in dict.fromkeys(normalize_target(ctx.info, raw)[0] for raw in earlier) if a not in labeled]
        for index, address in enumerate(stale):
            if index % 256 == 0:
                self.check()
            self.comment(ctx, address, partial(strip_comment, source=source))

    def earlier_targets(self, ctx: SiteContext, idiom: Idiom) -> Tuple[int, ...]:
        """The earlier idiom's targets decoded again (its stored list was left out for size)."""
        try:
            table, values = _readers(self.bv, idiom, ctx.info, self.cancelled)
            return evaluate(idiom, table, values, ctx.info, ctx.site.source, should_cancel=self.cancelled).targets
        except ParseError as exc:
            self.error(f"could not decode the earlier idiom of {ctx.site.source:#x}: {exc}")
            return ()

    def tag(self, item: ApplyItem, count: int, *, replace: bool = False) -> None:
        """Tag the jump; ``replace`` first removes this plugin's earlier tag there (it names the earlier idiom)."""
        if self.tag_ready is None:
            try:
                if self.bv.get_tag_type(TAG_TYPE) is None:
                    self.bv.create_tag_type(TAG_TYPE, TAG_ICON)
                self.tag_ready = True
            except Exception as exc:
                self.tag_ready = False
                self.error(f"could not create the {TAG_TYPE} tag type: {exc}")
        if not self.tag_ready:
            return
        ctx = item.ctx
        text = tag_text(count, format_idiom(item.idiom))
        tagged = False
        for function in ctx.functions:
            if replace:
                try:
                    function.remove_user_address_tags_of_type(ctx.site.source, TAG_TYPE, ctx.ref.arch)
                except Exception as exc:
                    self.error(f"could not remove the earlier tag of {ctx.site.source:#x}: {exc}")
            try:
                function.add_tag(TAG_TYPE, text, ctx.site.source, False, ctx.ref.arch)
                tagged = True
            except Exception as exc:
                self.error(f"could not tag {ctx.site.source:#x}: {exc}")
        if tagged:
            self.summary.tags += 1


def _up_to_date(item: ApplyItem, desired: List[Branch]) -> bool:
    ctx = item.ctx
    if ctx.entry is None or ctx.entry.idiom != item.idiom:
        return False
    now = {(_arch_name(arch), address) for arch, address, _auto in ctx.current}
    return now == {(_arch_name(arch), address) for _raw, arch, address in desired}


def apply_items(bv, items: Sequence[ApplyItem], options: Optional[ApplyOptions] = None, *,
                progress: Progress = None, cancelled: Cancelled = None) -> ApplySummary:
    """Write ``items`` in one undo step: user branches on every function containing each jump (Binary Ninja's
    own targets kept), typed and named tables, case comments, a tag and the stored state.

    Up-to-date jumps (stored idiom and branches match) are skipped; with
    none left no undo step is made.  Cancelling reverts the step as far as
    Binary Ninja's undo goes (automatic data variables removed inside a typed
    table are not user actions and stay removed).  A stored state over its
    size limit is not updated (the view still changes).  A re-applied idiom
    replaces the jump's tag and this plugin's case lines; ``update_analysis``
    runs after the step.
    """
    options = options or ApplyOptions()
    summary = ApplySummary()
    work = []
    for item in items:
        desired = desired_branches(item.ctx, item.targets)
        if _up_to_date(item, desired):
            summary.unchanged += 1
        else:
            work.append((item, desired))
    if not work:
        return summary
    writer = _Writer(bv, summary, options, cancelled)
    if progress is not None:
        progress("reading the stored idioms")
    try:
        state, read = _read_stored(bv, cancelled)
    except AnalysisCancelled:  # before the undo step: nothing was changed
        summary.cancelled = True
        log("warn", "cancelled before anything was changed")
        return summary
    start = int(getattr(bv, "start", 0))
    summary.state_ignored = len(read.rejected)
    undo = _UndoState()
    try:
        with _undo_group(bv) as undo:
            for index, (item, desired) in enumerate(work):
                writer.check()
                if progress is not None:
                    progress(f"writing jump {index + 1}/{len(work)}")
                ctx = item.ctx
                if options.type_tables:
                    writer.intruders(item)
                writer.branches(item, desired)
                if options.type_tables:
                    writer.tables(item)
                if options.case_comments:
                    writer.comments(item)
                if options.tag_sites:
                    if ctx.entry is None:
                        writer.tag(item, len(desired))
                    elif ctx.entry.idiom != item.idiom or len(ctx.entry.targets) != len(desired):
                        writer.tag(item, len(desired), replace=True)
                raws = tuple(raw for raw, _arch, _address in desired)
                sources = set(_kept_sources(ctx))
                kept = tuple(raw for raw in raws if raw in sources)  # kept_raw(ctx), without asking again
                state[ctx.key] = StateEntry(ctx.info.name, (ctx.site.source - start) & U64, item.idiom, item.origin,
                                            raws, kept)
                summary.jumps += 1
            writer.check()
            try:
                # unreadable sites are kept as they are (or nothing is stored)
                text = encode_state(state.values(), start, keep=read) if read.rejected else \
                    encode_state(state.values(), start)
            except ParseError as exc:  # LimitError, or an entry the reader would refuse
                summary.stored = False
                summary.notes.append(f"the applied idioms were not stored in the view ({exc})")
                log("warn", f"the applied idioms were not stored in the view ({exc}); the view's changes are made")
            else:
                bv.store_metadata(STATE_KEY, text)
    except AnalysisCancelled:
        summary.cancelled = True
        summary.reverted = undo.reverted
        if summary.reverted:
            text = "cancelled while applying; every change of this run was undone"
            if summary.intruders_removed:
                text += (f", except that the {summary.intruders_removed} automatically discovered data variables "
                         "removed inside tables stay removed")
        else:
            text = "cancelled while applying; the changes made so far are kept (use Undo to revert them)"
        log("warn", text)
        return summary
    try:
        bv.update_analysis()
    except Exception as exc:
        log("debug", f"could not start the analysis update: {exc}")
    return summary
