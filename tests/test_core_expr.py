from __future__ import annotations

import pytest

from jumptable_solver.core.errors import LimitError, ParseError
from jumptable_solver.core.expr import ARITY, check_tree, constants, load_extents, loads
from jumptable_solver.core.model import MAX_EXPR_DEPTH, MAX_EXPR_NODES, ExprNode, LoadExtent, VRange

from tables import AARCH64, THUMB, X64, X86


def const(value: int, size: int = 8) -> ExprNode:
    return ExprNode("const", size, value)


def node(op: str, *children: ExprNode, size: int = 8, vrange: VRange = None, value: int = None) -> ExprNode:
    return ExprNode(op, size, value, tuple(children), vrange)


def rel32(table: int, index: ExprNode, *, address_range: VRange = None) -> ExprNode:
    address = node("add", node("var", const(table)), node("lsl", index, const(2, 1)), vrange=address_range)
    load = node("load", address, size=4)
    return node("jump", node("add", node("var", node("sx", load)), node("var", const(table))), size=0)


def test_extent_from_the_guard_on_the_index():
    tree = rel32(0x402000, node("var", vrange=VRange(0, 11)))
    assert load_extents(tree, X64) == (LoadExtent(0x402000, 4, 12, 0, "index", 0),)
    assert check_tree(tree) == 13


def test_a_nonzero_first_index_moves_the_table():
    tree = rel32(0x402000, node("zx", node("var", vrange=VRange(3, 9)), size=8))
    (extent,) = load_extents(tree, X64)
    assert (extent.table, extent.count, extent.first_index) == (0x40200C, 7, 3)


def test_multiply_and_shift_scales_and_nested_sums():
    index = node("var", vrange=VRange(0, 4))
    for scaled in (node("mul", index, const(8)), node("mul", const(8), index), node("lsl", index, const(3))):
        address = node("add", node("add", const(0x140000000), scaled), const(0x2000))
        (extent,) = load_extents(node("jump", node("load", address, size=8)), X64)
        assert (extent.table, extent.entry_size, extent.count, extent.stride) == (0x140002000, 8, 5, 0)


def test_strided_tables_keep_their_stride():
    address = node("add", const(0x402208), node("mul", node("var", vrange=VRange(0, 3)), const(16)))
    (extent,) = load_extents(node("jump", node("load", address, size=8)), X64)
    assert (extent.table, extent.stride, extent.count, extent.byte_length) == (0x402208, 16, 4, 56)


def test_the_innermost_usable_range_wins_and_bad_ranges_are_skipped():
    inner = node("var", vrange=VRange(0, 0xFFFFFFFF))  # an unbounded register: too many entries
    outer = node("zx", inner, vrange=VRange(0, 5))
    (extent,) = load_extents(node("jump", node("load", node("add", const(0x1000), node("lsl", outer, const(2))),
                                               size=4)), X64)
    assert extent.count == 6
    stepped = node("var", vrange=VRange(0, 10, 2))
    (extent,) = load_extents(node("jump", node("load", node("add", const(0x1000), node("lsl", stepped, const(1))),
                                               size=4)), X64)
    assert (extent.count, extent.stride) == (6, 0)  # step 2 * scale 2 = 4 = the load size
    overlapping = node("var", vrange=VRange(0, 10, 1))
    assert load_extents(node("jump", node("load", node("add", const(0x1000), overlapping), size=4)), X64) == ()


def test_extent_from_the_address_range():
    address = node("add", node("var"), node("var"), vrange=VRange(0x402000, 0x40202C, 4))
    (extent,) = load_extents(node("jump", node("load", address, size=4)), X64)
    assert extent == LoadExtent(0x402000, 4, 12, 0, "address", 0)
    wrong_step = node("add", node("var"), node("var"), vrange=VRange(0x402000, 0x40202C, 2))
    assert load_extents(node("jump", node("load", wrong_step, size=4)), X64) == ()


def test_the_index_range_is_preferred_over_a_clamped_address_range():
    tree = rel32(0x402000, node("var", vrange=VRange(0, 11)), address_range=VRange(0x402000, 0x402010, 4))
    (extent,) = load_extents(tree, X64)
    assert extent.count == 12 and extent.origin == "index"


def test_loads_without_bounds_or_with_odd_sizes_give_nothing():
    assert load_extents(node("jump", node("load", node("var"), size=4)), X64) == ()
    assert load_extents(node("jump", node("load", node("var", vrange=VRange(0, 9, 4)), size=3)), X64) == ()
    two_vars = node("add", node("var", vrange=VRange(0, 3)), node("var", vrange=VRange(0, 3)))
    assert load_extents(node("jump", node("load", two_vars, size=4)), X64) == ()
    no_factor = node("add", const(0x1000), node("mul", node("var", vrange=VRange(0, 3)), node("var")))
    assert load_extents(node("jump", node("load", no_factor, size=4)), X64) == ()
    huge_shift = node("add", const(0x1000), node("lsl", node("var", vrange=VRange(0, 3)), const(40)))
    assert load_extents(node("jump", node("load", huge_shift, size=4)), X64) == ()
    one_entry = node("add", const(0x1000), node("var", vrange=VRange(0, 0)))
    assert load_extents(node("jump", node("load", one_entry, size=1)), X64) == ()
    with pytest.raises(ValueError):
        load_extents(node("jump", const(1)), X64, 0)


def test_too_many_addends_are_not_taken_apart():
    total = node("var", vrange=VRange(0, 3))
    for _ in range(20):
        total = node("add", total, const(1))
    assert load_extents(node("jump", node("load", total, size=1)), X64) == ()


def test_two_level_tables_list_the_outer_load_first():
    inner = node("load", node("add", const(0x2020), node("var", vrange=VRange(0, 9))), size=1,
                 vrange=VRange(0, 3))
    outer = node("load", node("add", const(0x2000), node("lsl", node("zx", inner), const(2))), size=4)
    extents = load_extents(node("jump", node("add", node("zx", outer), const(0x140000000))), X64)
    assert [(e.table, e.entry_size, e.count) for e in extents] == [(0x2000, 4, 4), (0x2020, 1, 10)]
    assert [n.size for n in loads(node("jump", outer))] == [4, 1]


def test_constants_are_the_candidate_bases():
    adr = node("var", vrange=VRange(0x10400, 0x10400))
    tree = node("jump", node("add", adr, node("lsl", node("sx", node("load", node("add", const(0x11000),
                                                                                    node("var", vrange=VRange(0, 5))),
                                                                       size=1)), const(2))))
    assert constants(tree, AARCH64) == (0x10400, 0x11000, 2)
    many = node("jump", node("add", *[const(i) for i in (1, 2)]))
    assert constants(many, X64) == (1, 2)
    wide = node("jump", node("add", const(-1), const(0)))
    assert constants(wide, X86) == (0xFFFFFFFF,)
    big = node("jump", node("var"))
    level = [const(value) for value in range(1, 81)]
    while len(level) > 1:
        level = [node("add", *level[i:i + 2]) if i + 1 < len(level) else level[i] for i in range(0, len(level), 2)]
    found = constants(node("jump", level[0]), X64)
    assert found == tuple(range(1, 65)) and constants(big, X64) == ()


def test_check_tree_refuses_malformed_trees():
    cases = [
        ("not a node", "not an ExprNode"),
        (ExprNode("mystery"), "unknown expression operation"),
        (ExprNode(3), "unknown expression operation"),  # type: ignore[arg-type]
        (ExprNode("add", 8, None, [const(1), const(2)]), "not a tuple"),  # type: ignore[arg-type]
        (node("add", const(1)), "operands"),
        (ExprNode("const"), "no value"),
        (ExprNode("const", 8, 1 << 64), "64 bits"),
        (ExprNode("var", -1), "invalid size"),
        (ExprNode("var", True), "invalid size"),  # type: ignore[arg-type]
        (ExprNode("var", 8, None, (), "range"), "not a VRange"),  # type: ignore[arg-type]
        (ExprNode("var", 8, None, (), VRange(0, 1 << 65)), "64 bits"),
        (ExprNode("var", 8, None, (), VRange(0, 1, 1, "yes")), "signedness"),  # type: ignore[arg-type]
        (node("jump", "child"), "not an ExprNode"),  # type: ignore[arg-type]
    ]
    for tree, message in cases:
        with pytest.raises(ParseError, match=message):
            check_tree(tree)


def test_depth_and_size_limits():
    deep = const(1)
    for _ in range(MAX_EXPR_DEPTH):
        deep = node("zx", deep)
    with pytest.raises(LimitError):
        check_tree(deep)
    wide = [const(i) for i in range(MAX_EXPR_NODES)]
    while len(wide) > 1:
        wide = [node("add", wide[i], wide[i + 1]) if i + 1 < len(wide) else wide[i] for i in range(0, len(wide), 2)]
    with pytest.raises(LimitError):
        check_tree(wide[0])


def test_shared_nodes_and_cycles_terminate():
    shared = node("var", vrange=VRange(0, 3))
    tree = node("jump", node("load", node("add", const(0x1000), node("lsl", shared, const(2))), size=4))
    assert check_tree(node("add", tree, tree)) == check_tree(tree) + 1
    cyclic = ExprNode("var", 8, None, (), None)
    object.__setattr__(cyclic, "children", (cyclic,))
    loop = node("jump", node("load", node("add", const(0x1000), node("lsl", cyclic, const(2))), size=4))
    assert check_tree(loop) >= 1 and load_extents(loop, X64) == ()
    summed = ExprNode("add", 8, None, (), None)
    object.__setattr__(summed, "children", (summed, summed))
    assert load_extents(node("jump", node("load", summed, size=4)), X64) == ()
    scaled = ExprNode("mul", 8, None, (), VRange(0, 3))
    object.__setattr__(scaled, "children", (scaled, const(4)))
    assert load_extents(node("jump", node("load", node("add", const(0x10), scaled), size=4)), X64) != ()


def test_the_arity_table_covers_every_operation():
    assert {op for op, _low, _high in ARITY} == {"jump", "load", "var", "phi", "add", "sub", "mul", "lsl", "zx", "sx",
                                                 "const", "other"}


def test_a_definition_site_width_range_never_widens_the_table():
    # switch (x & 0xf) with a guard to 0..7: the definition says 0..255 (a zero-extended byte), the use 0..7.
    for definition, use in ((VRange(0, 0xFF), VRange(0, 7)), (VRange(0, 7), VRange(0, 0xFF))):
        byte = node("var", vrange=VRange(0, 0xFF))
        index = node("var", node("zx", byte, vrange=definition), vrange=use)
        (extent,) = load_extents(rel32(0x402000, index), X64)
        assert (extent.table, extent.count) == (0x402000, 8)
    masked = node("var", node("var", vrange=VRange(0, 15)), vrange=VRange(0, 7))
    assert load_extents(rel32(0x402000, masked), X64)[0].count == 8


def test_the_guard_on_an_unscaled_index_bounds_a_byte_table():
    # Thumb tbb [pc, r0] or AArch64 ldrb [x9, x8]: the index is added unscaled. Its use carries the guard (0 to 7),
    # its definition a wider range (a 4-bit mask: 0 to 15); the guard must win, as it does through a shift.
    index = node("var", node("other", vrange=VRange(0, 15)), vrange=VRange(0, 7))
    tree = node("jump", node("load", node("add", const(0x8104, 4), index, size=4), size=1), size=0)
    assert load_extents(tree, THUMB) == (LoadExtent(0x8104, 1, 8, 0, "index", 0),)
    # A zero-extended byte: the definition says 0 to 255, the guarded use 0 to 7.
    byte = node("zx", node("var", node("var", vrange=VRange(0, 0xFF)), vrange=VRange(0, 7)))
    tree = node("jump", node("load", node("add", const(0x11000), byte), size=1))
    (extent,) = load_extents(tree, AARCH64)
    assert (extent.table, extent.count, extent.first_index) == (0x11000, 8, 0)
    # The same with the constant base behind an SSA variable and the operands swapped.
    swapped = node("add", byte, node("var", const(0x11000)))
    assert load_extents(node("jump", node("load", swapped, size=1)), AARCH64)[0].count == 8
    # A wider guard than the definition still gives the definition's (narrower) range.
    loose = node("var", node("other", vrange=VRange(0, 3)), vrange=VRange(0, 0xFF))
    tree = node("jump", node("load", node("add", const(0x8104, 4), loose, size=4), size=1), size=0)
    assert load_extents(tree, THUMB)[0].count == 4


def test_the_first_index_of_a_scaled_range_is_in_index_units():
    # Binary Ninja gives the shift itself a range in bytes (12 to 36, step 4) that ties with the index's (3 to 9):
    # the table and count are the same either way, and the first index is the index's 3, not the byte offset 12.
    scaled = node("lsl", node("zx", node("var", vrange=VRange(3, 9))), const(2, 1), vrange=VRange(12, 36, 4))
    tree = node("jump", node("load", node("add", const(0x402000), scaled), size=4))
    (extent,) = load_extents(tree, X64)
    assert (extent.table, extent.count, extent.first_index) == (0x40200C, 7, 3)
    # Only the scaled node has a range: its byte offset is still converted to the index's units.
    alone = node("mul", node("var"), const(8), vrange=VRange(-16, 24, 8))
    (extent,) = load_extents(node("jump", node("load", node("add", const(0x402100), alone), size=8)), X64)
    assert (extent.table, extent.count, extent.first_index) == (0x4020F0, 6, -2)
    # A byte offset that is not a whole number of entries has no index to give: case 0 is entry 0.
    odd = node("lsl", node("var"), const(2, 1), vrange=VRange(2, 30, 4))
    (extent,) = load_extents(node("jump", node("load", node("add", const(0x402000), odd), size=4)), X64)
    assert (extent.table, extent.count, extent.first_index) == (0x402002, 8, 0)
    # An unscaled index keeps its own start.
    plain = node("var", node("other", vrange=VRange(0, 15)), vrange=VRange(5, 9))
    (extent,) = load_extents(node("jump", node("load", node("add", const(0x8104, 4), plain, size=4), size=1),
                                  size=0), THUMB)
    assert (extent.table, extent.count, extent.first_index) == (0x8109, 5, 5)


def _chain(length: int) -> ExprNode:
    """A chain of ``length`` nodes: a constant under ``length - 1`` extensions."""
    chain = const(1)
    for _ in range(length - 1):
        chain = node("zx", chain)
    return chain


def test_the_depth_limit_does_not_depend_on_the_operand_order():
    for length, refused in ((MAX_EXPR_DEPTH - 1, False), (MAX_EXPR_DEPTH, True)):
        long = _chain(length)
        x = const(2)
        for tree in (node("add", x, long), node("add", long, x)):
            if refused:
                with pytest.raises(LimitError):
                    check_tree(tree)
            else:
                assert check_tree(tree) == length + 2
    # A shared subtree reached at two depths: the deeper path counts, whichever operand comes first.
    shared = _chain(MAX_EXPR_DEPTH - 9)
    deep = shared
    for _ in range(9):
        deep = node("sx", deep)
    for tree in (node("add", shared, deep), node("add", deep, shared)):
        with pytest.raises(LimitError):
            check_tree(tree)
    fits = _chain(MAX_EXPR_DEPTH - 10)
    deeper = fits
    for _ in range(9):
        deeper = node("sx", deeper)
    for tree in (node("add", fits, deeper), node("add", deeper, fits)):
        assert check_tree(tree) == MAX_EXPR_DEPTH - 10 + 9 + 1
