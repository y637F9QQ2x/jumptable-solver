"""Read the extent of a jump table from the jump's address expression and Binary Ninja's value sets.

The adapter mirrors the jump's SSA MLIL into a small :class:`~.model.ExprNode`
tree (``jump``, ``load``, ``add``, ``mul``, ``lsl``, ``zx``, ``sx``,
``const``, SSA ``var`` nodes expanded to their definition, ``phi`` and
``other`` leaves).  Every function here walks the tree iteratively and visits a
shared node once; :func:`check_tree` refuses trees whose longest path is
longer than :data:`~.model.MAX_EXPR_DEPTH` nodes, whatever the operand
order, or that have more than :data:`~.model.MAX_EXPR_NODES` nodes.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Set, Tuple

from .errors import LimitError, ParseError
from .model import (ENTRY_SIZES, MAX_CONSTANTS, MAX_ENTRIES, MAX_EXPR_DEPTH, MAX_EXPR_NODES, MAX_STRIDE, U64,
                    ArchInfo, ExprNode, LoadExtent, VRange)

__all__ = ["ARITY", "check_tree", "constants", "load_extent", "load_extents", "loads"]

#: ``(op, fewest children, most children)`` of every operation a tree may contain.
ARITY = (("jump", 1, 1), ("load", 1, 1), ("var", 0, 1), ("phi", 0, 0), ("add", 2, 2), ("sub", 2, 2), ("mul", 2, 2),
         ("lsl", 2, 2), ("zx", 1, 1), ("sx", 1, 1), ("const", 0, 0), ("other", 0, 0))
_MIN_VALUE = -(1 << 63)
#: Most addends of one nested sum (``a + b + c``) that are taken apart.
_MAX_ADDENDS = 16


def _in_range(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and _MIN_VALUE <= value <= U64


def _check_vrange(vrange: Any) -> None:
    if vrange is None:
        return
    if not isinstance(vrange, VRange):
        raise ParseError("a value range is not a VRange")
    if not (_in_range(vrange.start) and _in_range(vrange.end) and _in_range(vrange.step)):
        raise ParseError("a value range does not fit in 64 bits")
    if not isinstance(vrange.signed, bool):
        raise ParseError("a value range has no signedness")


def _check_node(current: Any, arity: dict) -> Tuple[Any, ...]:
    """The operands of one node, after checking its fields (raises ParseError)."""
    if not isinstance(current, ExprNode):
        raise ParseError("an expression node is not an ExprNode")
    op = current.op
    if not isinstance(op, str) or op not in arity:
        raise ParseError(f"unknown expression operation {str(op)[:24]!r}")
    children = current.children
    if not isinstance(children, tuple):
        raise ParseError(f"the children of a {op} node are not a tuple")
    low, high = arity[op]
    if not low <= len(children) <= high:
        raise ParseError(f"a {op} node has {len(children)} operands")
    if not isinstance(current.size, int) or isinstance(current.size, bool) or not 0 <= current.size <= 16:
        raise ParseError(f"a {op} node has an invalid size")
    if current.value is not None and not _in_range(current.value):
        raise ParseError(f"a {op} node has a value that does not fit in 64 bits")
    if op == "const" and current.value is None:
        raise ParseError("a constant has no value")
    _check_vrange(current.vrange)
    return children


def check_tree(node: Any) -> int:
    """Check the shape of a tree; returns its number of distinct nodes or raises ParseError/LimitError.

    The depth limit applies to the longest path through the tree (shared
    nodes count on every path through them), so the answer does not depend
    on the operand order.  A node that refers back to one of its own
    ancestors (only a hand-made object can) does not lengthen the path.
    """
    arity = {op: (low, high) for op, low, high in ARITY}
    height: Dict[int, int] = {}
    entered: Set[int] = set()
    stack: List[Tuple[Any, bool]] = [(node, False)]
    while stack:
        current, leaving = stack.pop()
        if leaving:
            longest = 0
            for child in current.children:
                longest = max(longest, height.get(id(child), 0))  # 0: a back edge to an ancestor
            if longest + 1 > MAX_EXPR_DEPTH:
                raise LimitError(f"the expression is nested deeper than {MAX_EXPR_DEPTH} levels")
            height[id(current)] = longest + 1
            continue
        if isinstance(current, ExprNode) and id(current) in entered:
            continue
        children = _check_node(current, arity)
        entered.add(id(current))
        if len(entered) > MAX_EXPR_NODES:
            raise LimitError(f"the expression has more than {MAX_EXPR_NODES} nodes")
        stack.append((current, True))
        stack.extend((child, False) for child in children)
    return len(entered)


def _preorder(tree: ExprNode) -> List[ExprNode]:
    """Every distinct node, parents before children and left operands first (the tree must be checked)."""
    order: List[ExprNode] = []
    seen: Set[int] = set()
    stack = [tree]
    while stack:
        current = stack.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        order.append(current)
        stack.extend(reversed(current.children))
    return order


def loads(tree: ExprNode) -> Tuple[ExprNode, ...]:
    """The load nodes of a checked tree, outermost first."""
    return tuple(node for node in _preorder(tree) if node.op == "load")


def _peel(node: ExprNode) -> List[ExprNode]:
    """``node`` and what it stands for through extensions and expanded SSA variables."""
    chain = [node]
    while len(chain) <= MAX_EXPR_DEPTH:
        current = chain[-1]
        if current.op in ("zx", "sx") or (current.op == "var" and current.children):
            chain.append(current.children[0])
        else:
            break
    return chain


def _constant(node: ExprNode, mask: int) -> Optional[int]:
    """The value of ``node`` when it is a constant (directly, through a variable or by its value set)."""
    for current in _peel(node):
        if current.op == "const":
            return current.value & mask
        vrange = current.vrange
        if vrange is not None and vrange.start == vrange.end:
            return vrange.start & mask
    return None


def _addends(node: ExprNode) -> List[ExprNode]:
    """The terms of a (nested) sum, through extensions and variables; ``[]`` when there are too many.

    A term is kept as it is used in the sum (not what it is defined as), so
    the value set at the use, where the guard constrains a variable, stays
    in sight of :func:`_index_chain`; only nested sums are looked through.
    """
    terms: List[ExprNode] = []
    pending = [node]
    while pending:
        current = pending.pop()
        inner = _peel(current)[-1]
        if inner.op == "add":
            pending.extend(reversed(inner.children))
        else:
            terms.append(current)
        if len(terms) + len(pending) > _MAX_ADDENDS:
            return []
    return terms


def _usable(vrange: Optional[VRange]) -> bool:
    return vrange is not None and vrange.step >= 1 and vrange.end > vrange.start


def _index_chain(index: ExprNode, mask: int) -> List[Tuple[ExprNode, int]]:
    """``(node, multiplier)`` from the index term down to the index variable: ``term == node * multiplier``."""
    chain: List[Tuple[ExprNode, int]] = []
    current, multiplier = index, 1
    while len(chain) <= MAX_EXPR_DEPTH:
        chain.append((current, multiplier))
        op = current.op
        if op in ("zx", "sx") or (op == "var" and current.children):
            current = current.children[0]
            continue
        if op in ("mul", "lsl"):
            left, right = current.children
            factor = _constant(right, mask)
            operand = left
            if factor is None and op == "mul":
                factor, operand = _constant(left, mask), right
            if factor is None:
                break
            if op == "lsl":
                factor = 1 << factor if factor < 13 else 0
            if not 1 <= factor <= MAX_STRIDE or multiplier * factor > MAX_STRIDE:
                break
            current, multiplier = operand, multiplier * factor
            continue
        break
    return chain


def _from_index(address: ExprNode, size: int, mask: int, limit: int) -> Optional[LoadExtent]:
    """The extent from the index's value set; of the usable ranges along the index chain, the one with the
    fewest entries wins (the outermost on a tie).

    The guard constrains the index where the table is read (the outermost
    variable); its definition may carry a wider range from its bit width or
    a mask (``zx`` of a byte: 0 to 255).  The narrowest range never extends a
    table past what the guard allows.

    The first index is in units of the index variable (the deepest node of
    the chain), also when the winning range is that of a scaled node (the
    ``lsl`` of a guarded index, whose range is a byte offset).
    """
    terms = _addends(address)
    if not terms:
        return None
    base = 0
    variable: List[ExprNode] = []
    for term in terms:
        value = _constant(term, mask)
        if value is None:
            variable.append(term)
        else:
            base += value
    if len(variable) != 1:
        return None
    chain = _index_chain(variable[0], mask)
    scale = chain[-1][1]  # the multiplier of the index variable itself: term == index * scale
    best: Optional[LoadExtent] = None
    for node, multiplier in chain:
        vrange = node.vrange
        if not _usable(vrange):
            continue
        stride = multiplier * vrange.step
        count = (vrange.end - vrange.start) // vrange.step + 1
        if stride < size or stride > MAX_STRIDE or not 2 <= count <= limit:
            continue
        if best is None or count < best.count:
            offset = multiplier * vrange.start
            first = offset // scale if offset % scale == 0 else 0
            best = LoadExtent((base + offset) & mask, size, count, first, "index", 0 if stride == size else stride)
    return best


def _from_address(address: ExprNode, size: int, mask: int, limit: int) -> Optional[LoadExtent]:
    for node in _peel(address):
        vrange = node.vrange
        if not _usable(vrange) or vrange.step != size:
            continue
        count = (vrange.end - vrange.start) // vrange.step + 1
        if 2 <= count <= limit:
            return LoadExtent(vrange.start & mask, size, count, 0, "address")
    return None


def load_extent(load: ExprNode, arch: ArchInfo, max_entries: int = MAX_ENTRIES) -> Optional[LoadExtent]:
    """The table one ``load`` node of a checked tree reads, or ``None`` without a bound (see :func:`load_extents`)."""
    if not isinstance(max_entries, int) or max_entries < 1:
        raise ValueError("max_entries must be a positive integer")
    if load.op != "load" or load.size not in ENTRY_SIZES:
        return None
    limit = min(max_entries, MAX_ENTRIES)
    address = load.children[0]
    return _from_index(address, load.size, arch.mask, limit) or _from_address(address, load.size, arch.mask, limit)


def load_extents(tree: Any, arch: ArchInfo, max_entries: int = MAX_ENTRIES) -> Tuple[LoadExtent, ...]:
    """The table each load of ``tree`` reads, outermost load first (at most one extent per load).

    For a load of ``const + index * scale`` (or ``<< k``; constants may be
    nested sums, extensions and expanded variables) the value set of the
    index (the dominating guard; of the ranges along the index's chain of
    extensions and variables, the one with the fewest entries) gives
    ``count = (end - start) / step + 1`` entries from
    ``table = const + start * scale``.  Otherwise the address's own value
    set is used when its step equals the load size.  Tables of fewer than 2
    or more than ``max_entries`` entries are left out.
    """
    check_tree(tree)
    if not isinstance(max_entries, int) or max_entries < 1:
        raise ValueError("max_entries must be a positive integer")
    found: List[LoadExtent] = []
    for load in loads(tree):
        extent = load_extent(load, arch, max_entries)
        if extent is not None and extent not in found:
            found.append(extent)
    return tuple(found)


def constants(tree: Any, arch: ArchInfo) -> Tuple[int, ...]:
    """Distinct non-zero constants of ``tree`` (masked to the address width), in tree order, at most 64.

    They are the candidate bases of relative tables (an ``adr`` label, an image base).
    """
    check_tree(tree)
    mask = arch.mask
    found: List[int] = []
    for node in _preorder(tree):
        value = None
        if node.op == "const":
            value = node.value
        elif node.vrange is not None and node.vrange.start == node.vrange.end:
            value = node.vrange.start
        if value is None:
            continue
        value &= mask
        if value and value not in found:
            found.append(value)
            if len(found) >= MAX_CONSTANTS:
                break
    return tuple(found)
