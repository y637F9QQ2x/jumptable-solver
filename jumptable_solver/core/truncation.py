"""Find jump tables that Binary Ninja resolved but cut short, and decide whether they can be extended.

Binary Ninja stops a table at a data variable that starts inside it
(binaryninja-api #8672, #4528).  A table is *repairable* when:

1. Binary Ninja's own value-set bound of the jump table load (the guard on
   the index, or the load address's range) gives more entries than it
   resolved;
2. no data variable inside the bound is an object of its own (an array,
   such as the next jump table, or an address that code refers to);
3. exactly one table shape (or several that agree) reproduces Binary Ninja's
   resolved targets from the leading entries;
4. the entries past them decode, with that shape, to new targets that pass
   validation, including the view's own check that they are code.
"""

from __future__ import annotations

from typing import Callable, List, Optional, Tuple

from .errors import LimitError, ParseError
from .evaluate import evaluate
from .expr import check_tree, constants, load_extent, loads
from .model import (MAX_ENTRIES, MAX_TABLE_BYTES, VALUE_SIZES, ArchInfo, ExprNode, LoadExtent, Resolution,
                    ResolvedSite, SegmentMap, TruncationFinding, normalize_target)
from .reader import ByteReader
from .shapes import candidates, fit, with_count
from .validate import CodeCheck, validate

__all__ = ["check_truncation", "plan", "value_table"]


def _outer_load(tree: ExprNode) -> Optional[ExprNode]:
    check_tree(tree)
    found = loads(tree)
    return found[0] if found else None


def plan(tree: Optional[ExprNode], arch: ArchInfo) -> Optional[LoadExtent]:
    """The extent of the jump table: the outermost load of the jump's expression, when it has a bound.

    Inner loads (an MSVC value table that selects the jump table entry) are
    never taken for the jump table.  Raises ParseError for a malformed tree.
    """
    if tree is None:
        return None
    outer = _outer_load(tree)
    return load_extent(outer, arch, MAX_ENTRIES) if outer is not None else None


def value_table(tree: Optional[ExprNode], arch: ArchInfo) -> Optional[LoadExtent]:
    """A bounded 1-, 2- or 4-byte load inside the jump table's own address (an MSVC value table) when the jump
    table itself has no bound; else ``None``.  Raises ParseError for a malformed tree."""
    if tree is None:
        return None
    outer = _outer_load(tree)
    if outer is None or load_extent(outer, arch, MAX_ENTRIES) is not None:
        return None
    for inner in loads(outer.children[0]):
        if inner.size in VALUE_SIZES:
            extent = load_extent(inner, arch, MAX_ENTRIES)
            if extent is not None:
                return extent
    return None


def _known_count(resolved: ResolvedSite, extent: LoadExtent) -> Optional[int]:
    """How many entries Binary Ninja's table has: the typed array, else up to the intruding data variable."""
    stride = extent.element_stride
    variable = resolved.table_var
    if variable is not None and variable.address == extent.table and variable.count >= 1 and \
            variable.element_size == extent.entry_size and stride == extent.entry_size:
        return variable.count
    intruder = resolved.next_data_var
    if intruder is not None and extent.table < intruder < extent.table + extent.byte_length:
        return (intruder - extent.table + stride - 1) // stride
    return None


def check_truncation(resolved: ResolvedSite, reader: ByteReader, arch: ArchInfo, segments: SegmentMap, *,
                     max_entries: int = MAX_ENTRIES, code_check: Optional[CodeCheck] = None,
                     should_cancel: Optional[Callable[[], bool]] = None) -> TruncationFinding:
    """Classify one resolved jump as ``repairable``, ``complete``, ``rejected`` or ``unchecked`` (with a reason).

    ``reader`` holds the bytes of the table extent :func:`plan` gives.  A
    repairable finding carries the extended idiom, the full target list
    (Binary Ninja's targets, then the new ones), the verdicts of the new
    targets and the data variables that start inside the table.
    ``code_check`` (see :func:`~.validate.validate`) is strict here: a new
    target it doubts rejects the repair.  A table whose shapes take more than
    :data:`~.model.MAX_SHAPE_DECODES` entry reads to tell apart is rejected.
    """
    site = resolved.site

    def finding(status: str, reason: str, **fields) -> TruncationFinding:
        return TruncationFinding(site, status, reason, **fields)

    if resolved.tree is None:
        return finding("unchecked", "Binary Ninja has no IL for the jump")
    try:
        extent = plan(resolved.tree, arch)
        bases = constants(resolved.tree, arch)
    except ParseError as exc:
        return finding("unchecked", f"the jump's IL could not be read ({exc})")
    if extent is None:
        return finding("unchecked", "Binary Ninja gives no bound for the jump table load; describe the table with "
                                    "Specify Switch Idiom")
    known = frozenset(normalize_target(arch, t)[0] for t in resolved.auto_targets)
    if len(known) < 2:
        return finding("unchecked", "fewer than two resolved targets to confirm the table shape",
                       extent_count=extent.count)
    if extent.count > max_entries:
        return finding("rejected", f"Binary Ninja's bound gives {extent.count} entries, more than the maxEntries "
                                   f"setting ({max_entries})", extent_count=extent.count)
    if extent.byte_length > MAX_TABLE_BYTES:
        return finding("rejected", f"Binary Ninja's bound spans {extent.byte_length} bytes, more than "
                                   f"{MAX_TABLE_BYTES}", extent_count=extent.count)
    known_count = _known_count(resolved, extent)
    if known_count is not None and known_count >= extent.count:
        return finding("complete", "Binary Ninja's table already spans the bound", known_count=known_count,
                       extent_count=extent.count)
    end = extent.table + extent.byte_length
    foreign = [a for a in resolved.foreign_vars if extent.table < a < end]
    unchecked = frozenset(resolved.unchecked_vars)
    named = [a for a in foreign if a not in unchecked]
    if named:
        return finding("rejected", f"the data variable at {min(named):#x} inside Binary Ninja's bound is an object "
                                   "of its own (an array, such as another jump table, or an address code refers to); "
                                   "the bound may be wrong", known_count=known_count or 0, extent_count=extent.count)
    if foreign:
        checked = len([a for a in resolved.data_var_starts if extent.table < a < end and a not in unchecked])
        return finding("rejected", f"more than {checked} data variables inside Binary Ninja's bound, too many to "
                                   "check whether each is an object of its own; the bound may be wrong",
                       known_count=known_count or 0, extent_count=extent.count)
    shapes = candidates(extent, arch, source=site.source, image_base=resolved.image_base, constants=bases)
    try:
        fits = fit(shapes, reader, arch, known, known_count, source=site.source, should_cancel=should_cancel)
    except LimitError as exc:
        return finding("rejected", f"too many table shapes decode to Binary Ninja's {len(known)} targets "
                                   f"({exc.message})", extent_count=extent.count)
    if not fits:
        return finding("rejected", f"no table shape reproduces Binary Ninja's {len(known)} targets",
                       extent_count=extent.count)
    decoded: List[Tuple[int, Resolution]] = []
    outcomes = set()
    for shape, count in fits:  # stops at the first disagreement: only shapes that agree are decoded in full
        res = evaluate(with_count(shape, extent.count), reader, None, arch, site.source, should_cancel=should_cancel)
        outcomes.add((tuple(normalize_target(arch, case.target)[0] for case in res.cases), len(res.problems)))
        if len(outcomes) > 1:
            return finding("rejected", f"ambiguous: {len(fits)} table shapes reproduce Binary Ninja's targets but "
                                       "disagree on the entries past them", extent_count=extent.count)
        decoded.append((count, res))
    count, resolution = decoded[0]
    idiom = resolution.idiom
    if resolution.problems:
        return finding("rejected", f"{resolution.problems[0].reason} (the bound may be wrong)", idiom=idiom,
                       known_count=count, extent_count=extent.count)
    extra = tuple(t for t in resolution.targets if normalize_target(arch, t)[0] not in known)
    if count >= extent.count or not extra:
        return finding("complete", "the entries past Binary Ninja's table repeat its targets", idiom=idiom,
                       known_count=count, extent_count=extent.count)
    verdicts = validate(Resolution(idiom, (), extra), arch, segments, hull=resolved.hull,
                        other_function_starts=resolved.other_starts, soft_function_starts=resolved.soft_starts,
                        code_check=code_check, strict_code=True, should_cancel=should_cancel)
    bad = [v for v in verdicts if not v.ok]
    if bad:
        return finding("rejected", f"{len(bad)} of {len(extra)} new targets fail validation (first: "
                                   f"{bad[0].target:#x} is {bad[0].reasons[0] if bad[0].reasons else 'invalid'})",
                       idiom=idiom, known_count=count, extent_count=extent.count, extra_targets=extra,
                       verdicts=verdicts)
    intruders = tuple(a for a in resolved.data_var_starts if extent.table < a < end)
    if resolved.next_data_var is not None and extent.table < resolved.next_data_var < end and \
            resolved.next_data_var not in intruders:
        intruders = (resolved.next_data_var,) + intruders
    targets = tuple(sorted(resolved.auto_targets)) + extra
    return finding("repairable", f"Binary Ninja resolved {count} of {extent.count} entries; {len(extra)} new targets",
                   idiom=idiom, known_count=count, extent_count=extent.count, extra_targets=extra,
                   intruders=intruders, targets=targets, verdicts=verdicts)
