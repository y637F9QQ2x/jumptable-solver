from __future__ import annotations

import json
import os
import time

import binaryninja as bn
import pytest

from jumptable_solver import bn_adapter as adapter
from jumptable_solver.core.errors import AnalysisCancelled, ParseError
from jumptable_solver.core.expr import check_tree
from jumptable_solver.core.idiom import format_idiom, parse_idiom
from jumptable_solver.core.model import (MAX_ENTRIES, MAX_EXPR_NODES, MAX_TABLE_BYTES, Case, ExprNode, Idiom,
                                         Resolution, Site, Solution)
from jumptable_solver.core.state import STATE_KEY, StateEntry, decode_state, encode_state

from tables import IL, RO, RW, RX, make_view, pack, pic_view, rel32_jump, tbb_view, unsigned, x64_arch

PIC_IDIOM = "table=0x402000 count=8 size=4 signed kind=relative base=table shift=0 first=0 default=0x401400"


def context(fixture, state=None):
    ref = adapter.find_site(fixture.view, fixture.source)
    assert ref is not None
    return adapter.prepare(fixture.view, ref, state=state if state is not None else adapter.load_state(fixture.view))


def apply_idiom(fixture, text=PIC_IDIOM, options=adapter.ApplyOptions(), allow_partial=False):
    ctx = context(fixture)
    solution = adapter.solve(fixture.view, ctx, parse_idiom(text, source=ctx.site.source, arch=ctx.info),
                             max_entries=4096, allow_partial=allow_partial)
    return ctx, solution, adapter.apply_items(fixture.view, [adapter.item_from_solution(ctx, solution)], options)


# --------------------------------------------------------------------------- reading the view


def test_arch_info_and_segments():
    fixture = tbb_view()
    info = adapter.arch_info(fixture.arch)
    assert (info.name, info.pc_bias, info.interworking, info.alignment, info.address_size) == ("thumb2", 4, True, 2, 4)
    assert adapter.arch_info(fixture.extra["arm"]).pc_bias == 8
    big = adapter.arch_info(bn.Architecture("mips32", 4, bn.Endianness.BigEndian, 4))
    assert big.big_endian and big.pc_bias is None
    odd = adapter.arch_info(type("Odd", (), {"name": None, "address_size": "8", "instr_alignment": None})())
    assert (odd.name, odd.address_size, odd.alignment) == ("unknown", 8, 1)
    segments = adapter.segment_map(pic_view().view)
    assert segments.executable(0x401000) and not segments.executable(0x402000) and segments.writable(0x403000)
    empty = bn.BinaryView(b"\x00" * 16, start=0x10, segments=[])
    assert adapter.segment_map(empty).executable(0x10)
    broken = bn.BinaryView(b"\x00" * 16, start=0x10, segments=[object()])
    assert adapter.segment_map(broken).mapped(0x10)
    assert any("skipped a segment" in t for _l, t, _g in bn.LOG)


def test_read_range_is_chunked_short_and_cancellable(monkeypatch):
    monkeypatch.setattr(adapter, "READ_CHUNK", 16)
    view = bn.BinaryView(bytes(range(40)), start=0x100)
    assert adapter.read_range(view, 0x100, 40) == bytes(range(40)) and len(view.reads) == 3
    assert adapter.read_range(view, 0x120, 100) == bytes(range(32, 40))
    assert adapter.read_range(view, 0x50, 4) == b"" and adapter.read_range(view, 0x100, -5) == b""
    with pytest.raises(AnalysisCancelled):
        adapter.read_range(view, 0x100, 40, lambda: True)
    view.fail["read"] = RuntimeError("unmapped")
    assert adapter.read_range(view, 0x100, 40) == b""
    reader = adapter.reader_for(bn.BinaryView(b"\x00\x01", start=0x10), 0x10, 2, True)
    assert reader.uint(0x10, 2) == 1


def test_find_site_prefers_the_block_jump():
    fixture = pic_view()
    for address in (0x401040, 0x401050, 0x401057):
        ref = adapter.find_site(fixture.view, address)
        assert ref is not None and ref.source == 0x401050 and ref.function is fixture.function
    assert adapter.find_site(fixture.view, 0x401000) is None  # another block without a jump
    assert adapter.find_site(fixture.view, 0x402000) is None  # no function
    resolved = pic_view(resolved=True)
    assert adapter.find_site(resolved.view, 0x401044).source == 0x401050
    resolved.function.blocks.clear()
    assert adapter.find_site(resolved.view, 0x401050).source == 0x401050  # the jump itself, no block
    plain = pic_view(resolved=True)
    plain.function.branches.clear()
    assert adapter.find_site(plain.view, 0x401050).source == 0x401050  # its LLIL is a jump
    assert adapter.find_site(plain.view, 0x401044) is None


def test_find_site_survives_api_failures():
    fixture = pic_view()
    fixture.function.fail["get_basic_block_at"] = RuntimeError("x")
    fixture.function.fail["get_llil_at"] = RuntimeError("x")
    assert adapter.find_site(fixture.view, 0x401050).source == 0x401050  # unresolved list still answers
    fixture.function.unresolved.clear()
    fixture.function.fail["indirect_branches"] = RuntimeError("x")
    assert adapter.find_site(fixture.view, 0x401050) is None
    fixture.view.fail["get_functions_containing"] = RuntimeError("x")
    assert adapter.find_site(fixture.view, 0x401050) is None
    broken = pic_view(resolved=True)
    broken.function.fail["unresolved_indirect_branches"] = RuntimeError("x")
    assert adapter.find_site(broken.view, 0x401050).source == 0x401050  # found through the resolved branches


# --------------------------------------------------------------------------- the IL mirror


def test_mirror_expands_ssa_variables_and_shares_repeated_ones():
    tree = adapter.mirror(rel32_jump(0x402000, 8, resolved=True))
    assert tree.op == "jump"
    add = tree.children[0]
    rax2, rdx_second = add.children
    load = rax2.children[0].children[0]
    rdx_first = load.children[0].children[0]
    assert load.op == "load" and load.size == 4 and rdx_first is rdx_second
    assert rdx_first.children[0].op == "const" and rdx_first.children[0].value == 0x402000
    index = load.children[0].children[1].children[0]
    assert index.op == "var" and (index.vrange.start, index.vrange.end) == (0, 7)


def test_mirror_value_sets():
    il = IL()
    pairs = [
        (bn.PossibleValueSet.constant(5), (5, 5, 1, False)),
        (bn.PossibleValueSet.constant_ptr(0x401000), (0x401000, 0x401000, 1, False)),
        (bn.PossibleValueSet.signed_range_value([bn.ValueRange(-4, 4, 1)]), (-4, 4, 1, True)),
        (bn.PossibleValueSet.in_set_of_values([0, 2, 4, 6]), (0, 6, 2, False)),
    ]
    for values, expected in pairs:
        node = adapter.mirror(il.op("MLIL_JUMP", 0, dest=il.var("x", 9, values=values)))
        vrange = node.children[0].vrange
        assert (vrange.start, vrange.end, vrange.step, vrange.signed) == expected
    for values in (bn.PossibleValueSet.in_set_of_values([0, 1, 3]), bn.PossibleValueSet.in_set_of_values([7]),
                   bn.PossibleValueSet.unsigned_range_value([bn.ValueRange(0, 1, 1), bn.ValueRange(5, 6, 1)]),
                   bn.PossibleValueSet.undetermined(), RuntimeError("no value set"),
                   bn.PossibleValueSet(bn.RegisterValueType.ConstantValue, value="x")):
        node = adapter.mirror(il.op("MLIL_JUMP", 0, dest=il.var("y", 1, values=values)))
        assert node.children[0].vrange is None


def test_mirror_stops_at_phis_and_unknown_operations():
    il = IL()
    il.phi("i", 3, ("i", 1), ("i", 2))
    il.define("j", 1, il.op("MLIL_AND", left=il.var("i", 3), right=il.const(7)))
    tree = adapter.mirror(il.op("MLIL_JUMP", 0, dest=il.op("MLIL_LOAD", 8, src=il.op(
        "MLIL_SUB", left=il.var("j", 1), right=il.op("MLIL_ZX", src=il.var("i", 3))))))
    load = tree.children[0]
    subtraction = load.children[0]
    assert subtraction.op == "sub" and subtraction.children[0].children[0].op == "other"
    phi_holder = subtraction.children[1].children[0]
    assert phi_holder.op == "var" and phi_holder.children[0].op == "phi"
    loop = IL()
    loop.define("k", 1, loop.op("MLIL_ADD", left=loop.var("k", 1), right=loop.const(1)))
    looped = adapter.mirror(loop.op("MLIL_JUMP", 0, dest=loop.var("k", 1)))
    inner = looped.children[0].children[0].children[0]
    assert inner.op == "var" and inner.children == ()  # the cycle is cut
    undefined = adapter.mirror(il.op("MLIL_JUMP", 0, dest=il.var("never", 1)))
    assert undefined.children[0].children == ()
    weird = adapter.mirror(il.op("MLIL_JUMP", 0, dest=il.op("MLIL_CONST", 8, constant=1 << 70)))
    assert weird.children[0].op == "other"


def test_mirror_budgets_and_non_jumps():
    il = IL()
    expression = il.var("v", 0)
    for version in range(1, 40):
        il.define("v", version, il.op("MLIL_ADD", left=il.var("v", version - 1), right=il.const(version)))
        expression = il.var("v", version)
    tree = adapter.mirror(il.op("MLIL_JUMP", 0, dest=expression))
    from jumptable_solver.core.expr import check_tree
    assert check_tree(tree) <= 512
    deep = il.const(1)
    for _ in range(200):
        deep = il.op("MLIL_ZX", src=deep)
    assert check_tree(adapter.mirror(il.op("MLIL_JUMP", 0, dest=deep))) <= 512
    assert adapter.mirror(None) is None
    assert adapter.mirror(il.op("MLIL_SET_VAR", 8)) is None
    assert adapter.mirror(type("NoSSA", (), {"ssa_form": property(lambda s: None)})()) is None
    broken = il.op("MLIL_JUMP", 0)  # no dest operand
    assert adapter.mirror(broken) is None and any("could not read the jump's IL" in t for _l, t, _g in bn.LOG)


def test_jump_tree_without_il():
    fixture = tbb_view()
    assert adapter.jump_tree(fixture.function, fixture.arch, fixture.source) is None
    fixture.function.fail["get_llil_at"] = RuntimeError("x")
    assert adapter.jump_tree(fixture.function, fixture.arch, fixture.source) is None


# --------------------------------------------------------------------------- context and solving


def test_prepare_collects_the_context():
    fixture = pic_view(resolved=True, known=5)
    other = fixture.view.add_fake_function(0x401200, 0x401210)
    ctx = context(fixture)
    assert ctx.site.source == 0x401050 and ctx.site.function_start == 0x401000 and ctx.info.name == "x86_64"
    assert ctx.hull == (0x401000, 0x4013FF) and other.start in ctx.other_starts and 0x401000 not in ctx.other_starts
    assert ctx.image_base == 0x400000 and ctx.tree.op == "jump" and ctx.key == ("x86_64", 0x401050)
    assert [(a, auto) for _arch, a, auto in ctx.current] == [(0x401100 + 0x20 * i, True) for i in range(5)]
    assert adapter.kept_raw(ctx) == [0x401100 + 0x20 * i for i in range(5)]
    fixture.function.fail["get_indirect_branches_at"] = RuntimeError("x")
    assert context(fixture).current == []


def test_a_jump_shared_by_several_functions():
    fixture = pic_view()
    twin = fixture.view.add_fake_function(0x401040, 0x401060)
    thumb = fixture.view.add_fake_function(0x401048, 0x401058, arch=bn.Architecture("thumb2", 4))
    ctx = context(fixture)
    assert ctx.functions == [fixture.function, twin] and thumb not in ctx.functions
    _ctx, solution, summary = apply_idiom(fixture)
    assert summary.branches_set == 2 and twin.branches[("x86_64", 0x401050)]
    assert solution.functions == (0x401000, 0x401040)


def test_solve_decodes_and_validates():
    fixture = pic_view()
    ctx = context(fixture)
    solution = adapter.solve(fixture.view, ctx, parse_idiom(PIC_IDIOM), max_entries=4096, allow_partial=False)
    assert solution.blocked is None and len(solution.apply_targets) == 9
    wrong = parse_idiom("table=0x402000 count=8 size=4 unsigned kind=relative base=table")
    blocked = adapter.solve(fixture.view, ctx, wrong, max_entries=4096, allow_partial=False)
    assert blocked.blocked and blocked.apply_targets == ()
    with pytest.raises(ParseError):
        adapter.solve(fixture.view, ctx, parse_idiom("table=0x402000 count=100"), max_entries=50,
                      allow_partial=False)
    msvc = make_view(x64_arch(), 0x140000000, 0x3000, [(0x140000000, 0x1000, RO), (0x140001000, 0x1000, RX),
                                                        (0x140002000, 0x1000, RO)],
                     [(0x140002000, pack(0x1100, 4) + pack(0x1140, 4)), (0x140002020, bytes([0, 1, 1, 0]))])
    function = msvc.add_fake_function(0x140001000, 0x140001400)
    function.unresolved.append((msvc.arch, 0x140001050))
    ref = adapter.SiteRef(function, msvc.arch, 0x140001050)
    two_level = parse_idiom("table=0x140002000 count=2 size=4 kind=relative base=0x140000000 first=1 "
                            "values=0x140002020 vcount=4")
    solution = adapter.solve(msvc, adapter.prepare(msvc, ref), two_level, max_entries=16, allow_partial=False)
    assert solution.apply_targets == (0x140001100, 0x140001140)
    assert [c.value for c in solution.resolution.cases] == [1, 2, 3, 4]


def test_form_defaults_from_state_bound_and_suggestion():
    fixture = pic_view()
    ctx = context(fixture)
    idiom, defaults, note = adapter.form_defaults(fixture.view, ctx, 4096)
    assert idiom is not None and idiom.signed and idiom.kind == "relative" and "guess" in note
    _ctx, _solution, _summary = apply_idiom(fixture)
    stored, _defaults, note = adapter.form_defaults(fixture.view, context(fixture), 4096)
    assert stored == parse_idiom(PIC_IDIOM) and "applied to this jump earlier" in note
    zeros = pic_view()
    zeros.view._data[0x2000:0x2020] = bytes(32)
    idiom, defaults, note = adapter.form_defaults(zeros.view, context(zeros), 4096)
    assert idiom is None and defaults["table"] == 0x402000 and defaults["count"] == 8 and "No table shape" in note
    idiom, defaults, note = adapter.form_defaults(zeros.view, context(zeros), 4)
    assert idiom is None and "more than the maxEntries" in note
    thumb = tbb_view()
    idiom, defaults, note = adapter.form_defaults(thumb.view, context(thumb), 4096)
    assert idiom is None and defaults == {"table": 0, "count": 1} and "no bound" in note
    broken = context(pic_view())
    broken.tree = ExprNode("mystery")
    assert adapter.form_defaults(pic_view().view, broken, 4096)[0] is None


# --------------------------------------------------------------------------- applying


def test_apply_writes_branches_types_comments_tag_and_state_in_one_step():
    fixture = pic_view()
    ctx, solution, summary = apply_idiom(fixture)
    view = fixture.view
    branches = fixture.function.branches[("x86_64", 0x401050)]
    assert [b.dest_addr for b in branches] == list(solution.apply_targets) and not any(b.auto_defined for b in branches)
    assert fixture.function.unresolved == []
    variable = view.get_data_var_at(0x402000)
    assert str(variable.type) == "int32_t[0x8]" and not variable.auto_discovered
    assert view.get_symbol_at(0x402000).name == "jump_table_402000"
    assert fixture.function.comments[0x401160] == "[jumptable-solver] case 3 (switch at 0x401050)"
    assert fixture.function.comments[0x401400] == "[jumptable-solver] default (switch at 0x401050)"
    assert view.tag_types["Jump Table Solver"].icon and fixture.function.tags[0][2] == 0x401050
    assert "9 targets: " + PIC_IDIOM in fixture.function.tags[0][1]
    (entry,) = decode_state(view.query_metadata(STATE_KEY), start=view.start)
    assert entry.offset == 0x1050 and entry.idiom == parse_idiom(PIC_IDIOM) and entry.origin == "manual"
    assert view.undo_begun == 1 and view.undo_groups == 1 and view.analysis_updates == 1
    assert (summary.jumps, summary.tables_typed, summary.symbols_named, summary.tags, summary.comments) == \
        (1, 1, 1, 1, 9)
    assert dict(summary.rows())["Jumps written"] == "1"


def test_reapplying_the_same_idiom_changes_nothing():
    fixture = pic_view()
    apply_idiom(fixture)
    _ctx, _solution, summary = apply_idiom(fixture)
    assert summary.unchanged == 1 and summary.jumps == 0
    assert fixture.view.undo_begun == 1 and len(fixture.function.tags) == 1


def test_reapplying_another_idiom_replaces_only_our_lines_and_keeps_auto_targets():
    fixture = pic_view(resolved=True, known=3)
    fixture.function.comments[0x401100] = "my note"
    apply_idiom(fixture)
    assert fixture.function.comments[0x401100] == "my note\n[jumptable-solver] case 0 (switch at 0x401050)"
    shorter = PIC_IDIOM.replace("count=8", "count=2").replace(" default=0x401400", "")
    ctx, solution, summary = apply_idiom(fixture, shorter)
    targets = [b.dest_addr for b in fixture.function.branches[("x86_64", 0x401050)]]
    assert targets == [0x401100, 0x401120, 0x401140]  # Binary Ninja's three targets are kept
    assert summary.jumps == 1 and len(fixture.function.tags) == 1  # tagged once
    assert fixture.function.comments[0x401100].count("[jumptable-solver]") == 1


def test_options_switch_parts_off():
    fixture = pic_view()
    apply_idiom(fixture, options=adapter.ApplyOptions(type_tables=False, case_comments=False, tag_sites=False))
    assert fixture.view.get_data_var_at(0x402000) is None and fixture.function.comments == {}
    assert fixture.function.tags == [] and fixture.function.branches


def test_user_types_and_symbols_are_kept():
    fixture = pic_view()
    fixture.view.define_user_data_var(0x402000, bn.Type.int(8, False))
    fixture.view.define_user_symbol(bn.Symbol(bn.SymbolType.DataSymbol, 0x402000, "my_table"))
    _ctx, _solution, summary = apply_idiom(fixture)
    assert str(fixture.view.get_data_var_at(0x402000).type) == "uint64_t"
    assert fixture.view.get_symbol_at(0x402000).name == "my_table"
    assert summary.types_kept == 1 and summary.symbols_named == 0 and "kept the user type" in summary.notes[0]
    longer = pic_view()
    longer.view.define_user_data_var(0x402000, bn.Type.array(bn.Type.int(4, True), 3))
    longer.view.define_auto_symbol(bn.auto_symbol(bn.SymbolType.DataSymbol, 0x402000, "jump_table_402000"))
    _ctx, _solution, summary = apply_idiom(longer)
    assert str(longer.view.get_data_var_at(0x402000).type) == "int32_t[0x8]" and summary.symbols_named == 1


def test_absolute_and_value_tables_are_typed():
    view = make_view(x64_arch(), 0x400000, 0x4000, [(0x401000, 0x1000, RX), (0x402000, 0x1000, RO)],
                     [(0x402000, b"".join(pack(0x401100 + 0x10 * i, 8) for i in range(3))),
                      (0x402100, bytes([0, 2, 1, 1]))])
    function = view.add_fake_function(0x401000, 0x401400)
    function.unresolved.append((view.arch, 0x401050))
    ctx = adapter.prepare(view, adapter.SiteRef(function, view.arch, 0x401050))
    idiom = parse_idiom("table=0x402000 count=3 size=8 values=0x402100 vcount=4")
    solution = adapter.solve(view, ctx, idiom, max_entries=64, allow_partial=False)
    adapter.apply_items(view, [adapter.item_from_solution(ctx, solution)])
    assert str(view.get_data_var_at(0x402000).type) == "void*[0x3]"
    assert str(view.get_data_var_at(0x402100).type) == "uint8_t[0x4]"
    assert view.get_symbol_at(0x402100).name == "jump_table_index_402100"
    assert function.comments[0x401110] == "[jumptable-solver] case 2, 3 (switch at 0x401050)"


def test_strided_and_slot_tables_are_only_commented():
    view = make_view(x64_arch(), 0x400000, 0x4000, [(0x401000, 0x1000, RX), (0x402000, 0x1000, RO)],
                     [(0x402200, b"".join(pack(i, 8) + pack(0x401800 + 0x40 * i, 8) for i in range(4)))])
    function = view.add_fake_function(0x401000, 0x401400)
    function.unresolved.append((view.arch, 0x401050))
    ctx = adapter.prepare(view, adapter.SiteRef(function, view.arch, 0x401050))
    idiom = parse_idiom("table=0x402200 count=4 size=8 kind=absolute stride=16 offset=8")
    solution = adapter.solve(view, ctx, idiom, max_entries=64, allow_partial=False)
    summary = adapter.apply_items(view, [adapter.item_from_solution(ctx, solution)])
    assert view.get_data_var_at(0x402200) is None and summary.tables_typed == 0
    assert function.comments[0x4018C0] == "[jumptable-solver] case 3 (switch at 0x401050)"  # near the function
    assert [b.dest_addr for b in function.branches[("x86_64", 0x401050)]] == [0x401800, 0x401840, 0x401880, 0x4018C0]


def test_thumb_targets_use_the_associated_architecture():
    fixture = tbb_view()
    ctx = context(fixture)
    solution = adapter.solve(fixture.view, ctx, parse_idiom("tbb count=5", source=0x8100, arch=ctx.info),
                             max_entries=64, allow_partial=False)
    adapter.apply_items(fixture.view, [adapter.item_from_solution(ctx, solution)])
    branches = fixture.function.branches[("thumb2", 0x8100)]
    assert [(b.dest_arch.name, b.dest_addr) for b in branches] == [("thumb2", t) for t in (0x810A, 0x8110, 0x8120,
                                                                                           0x8130)]
    assert bn.ARCH_QUERIES == []  # even TBB targets never ask for another architecture
    arm = fixture.extra["arm"]
    view = make_view(arm, 0x8000, 0x2000, [(0x8000, 0x1000, RX), (0x9000, 0x1000, RO)],
                     [(0x9000, pack(0x8301, 4) + pack(0x8340, 4))])
    function = view.add_fake_function(0x8000, 0x8400)
    function.unresolved.append((arm, 0x8050))
    arm_ctx = adapter.prepare(view, adapter.SiteRef(function, arm, 0x8050))
    solution = adapter.solve(view, arm_ctx, parse_idiom("table=0x9000 count=2 size=4", arch=arm_ctx.info),
                             max_entries=64, allow_partial=False)
    adapter.apply_items(view, [adapter.item_from_solution(arm_ctx, solution)])
    assert [(b.dest_arch.name, b.dest_addr) for b in function.branches[("armv7", 0x8050)]] == \
        [("thumb2", 0x8300), ("armv7", 0x8340)]
    assert bn.ARCH_QUERIES == [("armv7", 0x8301)]
    assert adapter.raw_target(arm_ctx, arm.thumb, 0x8300) == 0x8301
    assert adapter.raw_target(arm_ctx, arm, 0x8340) == 0x8340
    arm.get_associated_arch_by_address = None  # an API difference: bit 0 is cleared, the source arch is kept
    assert adapter.branch_target(arm_ctx, 0x8301) == (arm, 0x8300)


def test_a_failing_write_is_counted_and_the_rest_continues():
    fixture = pic_view()
    fixture.view.fail["define_user_data_var"] = RuntimeError("no")
    fixture.view.fail["create_tag_type"] = RuntimeError("no")
    fixture.function.fail["set_comment_at"] = RuntimeError("no")
    _ctx, _solution, summary = apply_idiom(fixture)
    assert summary.errors == 2 + 9 and summary.jumps == 1 and fixture.function.branches
    for name in ("define_user_data_var", "create_tag_type"):
        del fixture.view.fail[name]
    fixture.function.fail.clear()
    fixture.view.fail["define_user_symbol"] = RuntimeError("no")
    fixture.function.fail["set_user_indirect_branches"] = RuntimeError("no")
    fixture.function.fail["add_tag"] = RuntimeError("no")
    second = pic_view()
    second.view.fail = fixture.view.fail
    second.function.fail = fixture.function.fail
    _ctx, _solution, summary = apply_idiom(second)
    assert summary.errors == 3 and summary.branches_set == 0


def test_errors_beyond_the_logged_limit_are_counted():
    summary = adapter.ApplySummary()
    writer = adapter._Writer(None, summary, adapter.ApplyOptions(), None)
    for index in range(adapter.MAX_LOGGED_ERRORS + 5):
        writer.error(f"error {index}")
    assert summary.errors == adapter.MAX_LOGGED_ERRORS + 5
    assert sum("more errors follow" in t for _l, t, _g in bn.LOG) == 1


def test_an_exception_inside_the_step_reverts_everything():
    fixture = pic_view()
    fixture.view.fail["store_metadata"] = RuntimeError("disk full")
    with pytest.raises(RuntimeError):
        apply_idiom(fixture)
    assert fixture.view.reverted == 1 and fixture.function.branches == {} and fixture.view.data_vars == {}
    assert fixture.function.comments == {} and fixture.function.unresolved


def test_cancelling_during_apply_reverts_the_step():
    fixture = pic_view()
    ctx = context(fixture)
    solution = adapter.solve(fixture.view, ctx, parse_idiom(PIC_IDIOM), max_entries=4096, allow_partial=False)
    calls = []
    summary = adapter.apply_items(fixture.view, [adapter.item_from_solution(ctx, solution)],
                                  cancelled=lambda: len(calls) > 1 or bool(calls.append(1)))
    assert summary.cancelled and summary.reverted and fixture.function.branches == {}
    assert fixture.view.analysis_updates == 0
    assert any("every change of this run was undone" in t for _l, t, _g in bn.LOG)


def test_the_begin_commit_api_is_used_without_transactions():
    fixture = pic_view()
    fixture.view.use_transaction = False
    apply_idiom(fixture)
    assert fixture.view.undo_begun == 1 and fixture.view.undo_groups == 1
    failing = pic_view()
    failing.view.use_transaction = False
    failing.view.fail["store_metadata"] = RuntimeError("x")
    with pytest.raises(RuntimeError):
        apply_idiom(failing)
    assert failing.view.reverted == 1 and failing.function.branches == {}
    bare = pic_view()
    bare.view.use_transaction = False
    bare.view.revert_undo_actions = None
    bare.view.fail["store_metadata"] = RuntimeError("x")
    with pytest.raises(RuntimeError):
        apply_idiom(bare)
    assert bare.view.reverted == 0 and bare.view.undo_groups == 1  # committed: the changes so far are kept


def test_cancelling_without_revert_keeps_the_changes():
    fixture = pic_view()
    fixture.view.use_transaction = False
    fixture.view.revert_undo_actions = None
    ctx = context(fixture)
    solution = adapter.solve(fixture.view, ctx, parse_idiom(PIC_IDIOM), max_entries=4096, allow_partial=False)
    calls = []
    summary = adapter.apply_items(fixture.view, [adapter.item_from_solution(ctx, solution)],
                                  cancelled=lambda: len(calls) > 1 or bool(calls.append(1)))
    assert summary.cancelled and not summary.reverted
    assert any("changes made so far are kept" in t for _l, t, _g in bn.LOG)


def test_update_analysis_failure_is_only_logged():
    fixture = pic_view()
    fixture.view.update_analysis = None
    apply_idiom(fixture)
    assert any("could not start the analysis update" in t for _l, t, _g in bn.LOG)


# --------------------------------------------------------------------------- stored state


def test_state_round_trip_and_rebase():
    fixture = pic_view()
    apply_idiom(fixture)
    state = adapter.load_state(fixture.view)
    assert list(state) == [("x86_64", 0x401050)]
    raw = json.loads(fixture.view.query_metadata(STATE_KEY))
    raw["start"] = 0x300000  # as if the view was rebased by +0x100000 after the idiom was stored
    fixture.view.put_metadata(STATE_KEY, json.dumps(raw))
    moved = adapter.load_state(fixture.view)
    (entry,) = moved.values()
    assert list(moved) == [("x86_64", 0x401050)] and entry.idiom.table == 0x502000


def test_corrupt_or_foreign_state_is_ignored_with_a_warning():
    fixture = pic_view()
    for value in ("{not json", {"format": "other"}, json.dumps({"format": "jumptable-solver-state", "version": 9})):
        fixture.view.put_metadata(STATE_KEY, value)
        assert adapter.load_state(fixture.view) == {}
    assert sum("is ignored" in t for _l, t, _g in bn.LOG) == 3
    assert adapter.load_state(object()) == {}
    _ctx, _solution, summary = apply_idiom(fixture)  # a corrupt state is replaced by a valid one
    assert summary.jumps == 1 and len(adapter.load_state(fixture.view)) == 1


# --------------------------------------------------------------------------- scanning


def test_scan_finds_the_8672_truncation_and_repairs_it():
    fixture = pic_view(resolved=True, known=5, intruder=True, count=12)
    scan = adapter.scan(fixture.view, max_entries=4096)
    ((finding, ctx),) = scan.findings
    assert finding.status == "repairable" and finding.known_count == 5 and finding.extent_count == 12
    assert finding.intruders == (0x402014,) and scan.remaining == [] and scan.sites == 1
    item = adapter.item_from_finding(fixture.view, ctx, finding)
    summary = adapter.apply_items(fixture.view, [item])
    assert summary.intruders_removed == 1 and 0x402014 in fixture.view.blacklisted
    targets = [b.dest_addr for b in fixture.function.branches[("x86_64", 0x401050)]]
    assert targets == [0x401100 + 0x20 * i for i in range(12)]
    assert str(fixture.view.get_data_var_at(0x402000).type) == "int32_t[0xc]"
    (entry,) = adapter.load_state(fixture.view).values()
    assert entry.origin == "repair" and entry.auto == tuple(0x401100 + 0x20 * i for i in range(5))
    again = adapter.scan(fixture.view, max_entries=4096)
    assert again.findings == [] and [row.verdict for row in again.solved] == ["ok"]


def test_a_user_intruder_is_kept():
    fixture = pic_view(resolved=True, known=5, user_intruder=True, count=12)
    ((finding, ctx),) = adapter.scan(fixture.view, max_entries=4096).findings
    summary = adapter.apply_items(fixture.view, [adapter.item_from_finding(fixture.view, ctx, finding)])
    assert summary.intruders_kept == 1 and fixture.view.get_data_var_at(0x402014) is not None
    assert "kept the user data variable" in summary.notes[0]


def test_typed_tables_give_the_known_count():
    fixture = pic_view(resolved=True, known=5, typed=True, count=12)
    ((finding, _ctx),) = adapter.scan(fixture.view, max_entries=4096).findings
    assert finding.status == "repairable" and finding.known_count == 5
    complete = pic_view(resolved=True, count=8)
    ((finding, _ctx),) = adapter.scan(complete.view, max_entries=4096).findings
    assert finding.status == "complete"
    too_big = pic_view(resolved=True, known=5, count=12)
    ((finding, _ctx),) = adapter.scan(too_big.view, max_entries=10).findings
    assert finding.status == "rejected" and "maxEntries" in finding.reason


def test_scan_lists_remaining_jumps_with_hints():
    fixture = pic_view()
    scan = adapter.scan(fixture.view, max_entries=4096, lookup_limit=4)
    (row,) = scan.remaining
    assert row.extent.count == 8 and row.over_limit and not row.writable
    assert row.suggestion == "table=0x402000 count=8 size=4 signed kind=relative base=table shift=0 first=0"
    small = adapter.scan(fixture.view, max_entries=4)
    assert small.remaining[0].suggestion is None and "maxEntries" in small.remaining[0].note
    writable = pic_view(index_values=unsigned(0, 3))
    writable.function.llil[0x401050].mlil = rel32_jump(0x403000, 4, resolved=False)
    (row,) = adapter.scan(writable.view, max_entries=4096).remaining
    assert row.writable and row.suggestion is None
    writable.view.is_offset_writable_semantics = lambda address: False  # .data.rel.ro: read-only after relocation
    assert not adapter.scan(writable.view, max_entries=4096).remaining[0].writable
    writable.view.is_offset_writable_semantics = lambda address: 1 / 0
    assert adapter.scan(writable.view, max_entries=4096).remaining[0].writable
    thumb = tbb_view()
    (row,) = adapter.scan(thumb.view, max_entries=4096).remaining
    assert row.extent is None and "no bound" in row.note
    assert adapter.scan(thumb.view, max_entries=4096, unresolved=False).remaining == []


def test_scan_reports_solved_and_missing_sites():
    fixture = pic_view()
    apply_idiom(fixture)
    scan = adapter.scan(fixture.view, max_entries=4096)
    assert [row.verdict for row in scan.solved] == ["ok"] and scan.remaining == [] and scan.findings == []
    fixture.function.branches[("x86_64", 0x401050)] = fixture.function.branches[("x86_64", 0x401050)][:2]
    assert adapter.scan(fixture.view, max_entries=4096).solved[0].verdict == "changed"
    fixture.view._data[0x2000:0x2020] = bytes(32)
    assert adapter.scan(fixture.view, max_entries=4096).solved[0].verdict == "invalid"
    fixture.view._functions.clear()
    (row,) = adapter.scan(fixture.view, max_entries=4096).solved
    assert row.verdict == "missing" and "no function" in row.note


def test_solved_row_of_an_invalid_stored_idiom():
    fixture = pic_view()
    apply_idiom(fixture)
    ctx = context(fixture)
    ctx.info = adapter.arch_info(bn.Architecture("tiny", 2))  # the table address no longer fits
    row = adapter.solved_row(fixture.view, ctx, max_entries=4096)
    assert row.verdict == "invalid"


def test_an_unresolved_jump_with_a_stored_idiom_counts_as_solved():
    fixture = pic_view()
    apply_idiom(fixture)
    fixture.function.branches.clear()
    fixture.function.unresolved.append((fixture.arch, 0x401050))
    (row,) = adapter.scan(fixture.view, max_entries=4096).solved
    assert row.verdict == "changed"


def test_scan_skips_user_only_sites_duplicates_and_failing_functions():
    fixture = pic_view(resolved=True)
    fixture.function.set_user_indirect_branches(0x401050, [(fixture.arch, 0x401100)])
    fixture.view.update_analysis()  # user branches replace Binary Ninja's once the analysis is updated
    twin = fixture.view.add_fake_function(0x401040, 0x401060)
    twin.add_auto_branches(0x401050, [0x401100, 0x401120])
    failing = fixture.view.add_fake_function(0x401500, 0x401600)
    failing.fail["indirect_branches"] = RuntimeError("x")
    scan = adapter.scan(fixture.view, max_entries=4096)
    assert scan.findings == [] and scan.sites == 1
    assert any("skipped the function at 0x401500" in t for _l, t, _g in bn.LOG)


def test_scan_progress_cancellation_and_site_cap(monkeypatch):
    fixture = pic_view()
    progress = []
    adapter.scan(fixture.view, max_entries=4096, progress=progress.append)
    assert progress == ["function 0/1, 0 jumps"]
    with pytest.raises(AnalysisCancelled):
        adapter.scan(fixture.view, max_entries=4096, cancelled=lambda: True)
    monkeypatch.setattr(adapter, "MAX_SITES", 1)
    many = pic_view()
    other = many.view.add_fake_function(0x401800, 0x401900)
    other.unresolved.append((many.arch, 0x401850))
    scan = adapter.scan(many.view, max_entries=4096)
    assert scan.truncated and len(scan.remaining) == 1


def test_check_site_without_a_bound_or_with_a_broken_tree():
    fixture = pic_view(resolved=True)
    ctx = context(fixture)
    ctx.tree = ExprNode("mystery")
    assert adapter.check_site(fixture.view, ctx, max_entries=4096).status == "unchecked"
    ctx.tree = None
    assert adapter.check_site(fixture.view, ctx, max_entries=4096).status == "unchecked"
    row = adapter.remaining_row(fixture.view, ctx, max_entries=4096, lookup_limit=4095)
    assert row.extent is None
    ctx.tree = ExprNode("mystery")
    assert adapter.remaining_row(fixture.view, ctx, max_entries=4096, lookup_limit=4095).extent is None


def test_table_var_and_data_var_listing_tolerate_odd_objects():
    fixture = pic_view(typed=True, known=4)
    assert adapter._table_var(fixture.view, 0x402000).count == 4
    assert adapter._table_var(fixture.view, 0x402004) is None
    fixture.view.define_auto_data_var(0x402008, bn.Type.int(4))
    assert adapter._table_var(fixture.view, 0x402008) is None  # not an array
    fixture.view.fail["get_data_var_at"] = RuntimeError("x")
    assert adapter._table_var(fixture.view, 0x402000) is None
    fixture.view.fail["get_next_data_var_start_after"] = RuntimeError("x")
    assert adapter._data_var_starts(fixture.view, 0x402000, 0x402100) == ()
    view = pic_view().view
    for address in range(0x402004, 0x402004 + 4 * 20, 4):
        view.define_auto_data_var(address, bn.Type.int(4))
    assert len(adapter._data_var_starts(view, 0x402000, 0x402020)) == 7


def test_item_from_finding_needs_an_idiom():
    fixture = pic_view(resolved=True)
    ctx = context(fixture)
    from jumptable_solver.core.model import TruncationFinding
    with pytest.raises(ValueError):
        adapter.item_from_finding(fixture.view, ctx, TruncationFinding(ctx.site, "rejected", "x"))
    slot = TruncationFinding(ctx.site, "repairable", "x", parse_idiom("table=0x401100 count=2 kind=slot stride=4"),
                             extra_targets=(0x401104,))
    item = adapter.item_from_finding(fixture.view, ctx, slot)
    assert item.targets == (0x401104,) and dict(item.labels)[0x401104] == "case 1"


def test_logging_ui_and_reports():
    adapter.log("info", "hello")
    assert bn.LOG[-1] == ("info", "hello", "Jump Table Solver")
    assert adapter.ui_enabled() is False
    bn.STATE["ui"] = True
    assert adapter.ui_enabled() is True
    adapter.show_message("T", "error", error=True)
    adapter.show_message("T", "warning", warning=True)
    adapter.show_message("T", "info")
    assert [m[3] for m in bn.MESSAGES] == [bn.MessageBoxIcon.ErrorIcon, bn.MessageBoxIcon.WarningIcon,
                                           bn.MessageBoxIcon.InformationIcon]
    view = bn.BinaryView(b"")
    adapter.show_report(view, "T", "md", "txt")
    adapter.show_report(None, "T2", "md", "txt")
    assert bn.REPORTS[-2][0] is view and bn.REPORTS[-1][0] is None


def test_ui_probe_failures_count_as_headless(monkeypatch):
    monkeypatch.setattr(bn, "core_ui_enabled", lambda: 1 / 0)
    assert adapter.ui_enabled() is False
    monkeypatch.setattr(bn, "core_ui_enabled", None)
    assert adapter.ui_enabled() is False


def test_format_of_the_stored_idiom_matches_the_tag():
    fixture = pic_view()
    apply_idiom(fixture)
    (entry,) = adapter.load_state(fixture.view).values()
    assert format_idiom(entry.idiom) in fixture.function.tags[0][1]


def test_writable_tables_and_their_targets():
    view = make_view(x64_arch(), 0x400000, 0x4000, [(0x401000, 0x1000, RX), (0x403000, 0x1000, RW)],
                     [(0x403000, b"".join(pack(0x401100 + 0x10 * i, 8) for i in range(3)))])
    function = view.add_fake_function(0x401000, 0x401400)
    function.unresolved.append((view.arch, 0x401050))
    ctx = adapter.prepare(view, adapter.SiteRef(function, view.arch, 0x401050))
    solution = adapter.solve(view, ctx, parse_idiom("table=0x403000 count=3 size=8"), max_entries=64,
                             allow_partial=False)
    assert solution.blocked is None  # a writable table is solvable when the user describes it


def test_targets_far_from_every_function_get_view_comments():
    view = make_view(x64_arch(), 0x400000, 0x30000, [(0x401000, 0x1000, RX), (0x402000, 0x1000, RO),
                                                     (0x420000, 0x1000, RX)],
                     [(0x402000, pack(0x420010, 8) + pack(0x401100, 8))])
    function = view.add_fake_function(0x401000, 0x401400)
    handler = view.add_fake_function(0x420010, 0x420020)
    function.unresolved.append((view.arch, 0x401050))
    ctx = adapter.prepare(view, adapter.SiteRef(function, view.arch, 0x401050))
    far = view.add_fake_function(0x420800, 0x420900)
    solution = adapter.solve(view, ctx, parse_idiom("table=0x402000 count=2 size=8"), max_entries=8,
                             allow_partial=False)
    assert solution.blocked and "start of another function" in solution.blocked
    view._functions.pop(handler.start)
    view._functions.pop(far.start)
    ctx = adapter.prepare(view, adapter.SiteRef(function, view.arch, 0x401050))
    solution = adapter.solve(view, ctx, parse_idiom("table=0x402000 count=2 size=8"), max_entries=8,
                             allow_partial=False)
    adapter.apply_items(view, [adapter.item_from_solution(ctx, solution)])
    assert view.comments[0x420010] == "[jumptable-solver] case 0 (switch at 0x401050)"
    assert function.comments[0x401100] == "[jumptable-solver] case 1 (switch at 0x401050)"
    view.fail["get_functions_containing"] = RuntimeError("x")
    assert adapter._functions_with_jump(view, ctx.ref) == [function]


# --------------------------------------------------------------------------- limits and edge cases


def _strided_jump(resolved: bool):
    """A load of 8 bytes with a stride of 4096 bytes over 4096 entries: about 16 MiB, far over the read limit."""
    il = IL()
    index = il.var("rax", 1, values=unsigned(0, 4095))
    address = il.op("MLIL_ADD", left=il.const(0x402000),
                    right=il.op("MLIL_MUL", left=index, right=il.op("MLIL_CONST", 8, constant=4096)))
    return il.op("MLIL_JUMP_TO" if resolved else "MLIL_JUMP", 0, dest=il.op("MLIL_LOAD_SSA", 8, src=address))


def test_bounds_over_the_byte_limit_are_never_read():
    resolved = pic_view(resolved=True)
    resolved.function.llil[0x401050].mlil = _strided_jump(True)
    ctx = context(resolved)
    resolved.view.reads.clear()
    finding = adapter.check_site(resolved.view, ctx, max_entries=4096)
    assert finding.status == "rejected" and "bytes" in finding.reason and resolved.view.reads == []
    unresolved = pic_view()
    unresolved.function.llil[0x401050].mlil = _strided_jump(False)
    ctx = context(unresolved)
    unresolved.view.reads.clear()
    row = adapter.remaining_row(unresolved.view, ctx, max_entries=4096, lookup_limit=4095)
    assert row.suggestion is None and "bytes" in row.note and unresolved.view.reads == []
    idiom, defaults, note = adapter.form_defaults(unresolved.view, ctx, 4096)
    assert idiom is None and defaults["stride"] == 4096 and "bytes" in note and unresolved.view.reads == []

    class Endless:
        requested = 0

        def read(self, address, length):
            Endless.requested += length
            return bytes(length)

    assert len(adapter.read_range(Endless(), 0, 1 << 30)) == MAX_TABLE_BYTES == Endless.requested


def test_labels_are_built_in_linear_time():
    count = MAX_ENTRIES
    targets = tuple(0x10000000 + 4 * i for i in range(count))
    resolution = Resolution(Idiom(0x1000, count, 4), tuple(Case(i, i, t) for i, t in enumerate(targets)), targets)
    solution = Solution(Site("x86_64", 0x401050, 0x401000), resolution, (), targets)
    ctx = context(pic_view())
    started = time.process_time()  # CPU time: other processes cannot stretch it, unlike a wall-clock bound
    item = adapter.item_from_solution(ctx, solution)
    elapsed = time.process_time() - started
    assert len(item.labels) == count
    if os.environ.get("JUMPTABLE_SOLVER_PERF"):  # CPU-time algorithmic-regression guard: machine-dependent, opt-in
        assert elapsed < 10


def test_function_starts_are_shared_not_copied():
    fixture = pic_view()
    other = fixture.view.add_fake_function(0x401200, 0x401210)
    starts = adapter.function_starts(fixture.view)
    assert starts == frozenset({0x401000, other.start})
    ref = adapter.find_site(fixture.view, 0x401050)
    ctx = adapter.prepare(fixture.view, ref, starts=starts)
    assert ctx.starts is starts and ctx.own == frozenset({0x401000})
    assert other.start in ctx.other_starts and 0x401000 not in ctx.other_starts and "x" not in ctx.other_starts
    with pytest.raises(AnalysisCancelled):
        adapter.function_starts(fixture.view, lambda: True)
    with pytest.raises(AnalysisCancelled):
        adapter.prepare(fixture.view, ref, cancelled=lambda: True)

    class Odd:
        @property
        def start(self):
            raise RuntimeError("no start")

    view = type("View", (), {"functions": [Odd(), fixture.function]})()
    assert adapter.function_starts(view) == frozenset({0x401000})


def test_the_mirror_stays_within_the_budgets_for_large_and_phi_heavy_il():
    il = IL()
    for number in range(16):
        il.phi(f"p{number}", 1, (f"p{number}", 0), (f"q{number}", 0))
    level = [il.var(f"p{i % 16}", 1) for i in range(1024)]
    while len(level) > 1:
        level = [il.op("MLIL_ADD", left=level[i], right=level[i + 1]) for i in range(0, len(level), 2)]
    tree = adapter.mirror(il.op("MLIL_JUMP", 0, dest=il.op("MLIL_LOAD_SSA", 8, src=level[0])))
    assert tree is not None and check_tree(tree) <= MAX_EXPR_NODES
    deep = IL()
    chain = deep.const(1)
    for _ in range(50):
        chain = deep.op("MLIL_ZX", src=chain)
    deep.define("d", 1, chain)
    nested = deep.var("d", 1)
    for _ in range(30):
        nested = deep.op("MLIL_SX", src=nested)
    shared = adapter.mirror(deep.op("MLIL_JUMP", 0, dest=deep.op("MLIL_ADD", left=deep.var("d", 1), right=nested)))
    assert check_tree(shared) <= MAX_EXPR_NODES  # reusing "d" 30 levels deeper would exceed the depth limit
    shallow = shared.children[0].children[0]
    assert shallow.op == "var" and shallow.children  # the shallow use keeps its expansion


class _Var:
    """A variable with a display name and a stable identifier, as Binary Ninja's Variable."""

    def __init__(self, name: str, identifier) -> None:
        self.name = name
        self._identifier = identifier

    @property
    def identifier(self):
        if isinstance(self._identifier, Exception):
            raise self._identifier
        return self._identifier

    def __str__(self) -> str:
        return self.name


def test_ssa_variables_with_the_same_name_stay_apart():
    il = IL()
    one, two = bn.SSAVariable(_Var("rax", 1), 1), bn.SSAVariable(_Var("rax", 2), 1)
    il.function.define(one, il.op("MLIL_SET_VAR_SSA", 8, dest=one, src=il.const(0x1000)))
    il.function.define(two, il.op("MLIL_SET_VAR_SSA", 8, dest=two, src=il.const(0x2000)))
    expression = il.op("MLIL_ADD", left=il.op("MLIL_VAR_SSA", 8, src=one), right=il.op("MLIL_VAR_SSA", 8, src=two))
    left, right = adapter.mirror(il.op("MLIL_JUMP", 0, dest=expression)).children[0].children
    assert left is not right and (left.children[0].value, right.children[0].value) == (0x1000, 0x2000)
    broken = bn.SSAVariable(_Var("rbx", RuntimeError("no identifier")), 1)
    assert adapter._ssa_key(broken) == ("name", "rbx", 1)
    assert adapter._ssa_key(bn.SSAVariable(_Var("rcx", True), 3)) == ("name", "rcx", 3)


def test_the_jump_need_not_be_the_first_llil_instruction():
    fixture = pic_view(resolved=True)
    jump = fixture.function.llil[0x401050]
    fixture.function.llil[0x401050] = [bn.LowLevelILInstruction(bn.LowLevelILOperation.LLIL_SET_REG, 0x401050), jump]
    ctx = context(fixture)
    assert ctx.tree is not None and ctx.tree.op == "jump"
    fixture.function.blocks.clear()
    fixture.function.branches.clear()
    assert adapter.find_site(fixture.view, 0x401050).source == 0x401050  # the cursor on the jump
    only = pic_view(resolved=True)
    only.function.llil[0x401050] = [bn.LowLevelILInstruction(bn.LowLevelILOperation.LLIL_SET_REG, 0x401050,
                                                             jump.mlil)]
    assert adapter.jump_tree(only.function, only.arch, 0x401050) is not None  # no jump: the first instruction's IL
    old = pic_view(resolved=True)
    old.function.get_low_level_ils_at = None  # an older API: the first instruction only
    assert adapter.jump_tree(old.function, old.arch, 0x401050) is not None
    assert adapter._llils_at(old.function, 0x409999, old.arch) == []


def test_a_thumb_block_inside_an_arm_function_is_found():
    fixture = tbb_view()
    arm = fixture.extra["arm"]
    view = fixture.view
    view._functions.clear()
    function = view.add_fake_function(0x8000, 0x8400, arch=arm)
    function.add_block(0x80F0, 0x8104, fixture.arch)  # a Thumb block in an ARM function
    function.unresolved.append((fixture.arch, 0x8100))
    assert function.get_basic_block_at(0x80F4) is None  # the function's own architecture finds nothing there
    ref = adapter.find_site(view, 0x80F4)
    assert ref is not None and ref.source == 0x8100 and ref.arch is fixture.arch
    view.get_basic_blocks_at = None  # an older API: the function is asked, which only knows ARM blocks
    assert adapter.find_site(view, 0x80F4) is None


def test_a_kept_target_keeps_its_architecture():
    fixture = tbb_view()
    arm = fixture.extra["arm"]
    fixture.function.unresolved.clear()
    fixture.function.add_auto_branches(0x8100, [0x8200], arch=fixture.arch, dest_arch=arm)  # ARM code (interworking)
    ctx = context(fixture)
    solution = adapter.solve(fixture.view, ctx, parse_idiom("tbb count=5", source=0x8100, arch=ctx.info),
                             max_entries=64, allow_partial=False)
    adapter.apply_items(fixture.view, [adapter.item_from_solution(ctx, solution)])
    branches = {(b.dest_arch.name, b.dest_addr) for b in fixture.function.branches[("thumb2", 0x8100)]}
    assert ("armv7", 0x8200) in branches and ("thumb2", 0x8200) not in branches
    again = context(fixture)
    summary = adapter.apply_items(fixture.view, [adapter.item_from_solution(again, adapter.solve(
        fixture.view, again, parse_idiom("tbb count=5", source=0x8100, arch=again.info), max_entries=64,
        allow_partial=False))])
    assert summary.unchanged == 1 and summary.jumps == 0


def test_another_table_inside_the_bound_is_not_repaired_over():
    fixture = pic_view(resolved=True, known=8, typed=True, count=16)
    fixture.view.define_auto_data_var(0x402020, bn.Type.array(bn.Type.int(4, True), 8))  # the next jump table
    ((finding, _ctx),) = adapter.scan(fixture.view, max_entries=4096).findings
    assert finding.status == "rejected" and "object of its own" in finding.reason
    referenced = pic_view(resolved=True, known=5, intruder=True, count=12)
    referenced.view.code_refs[0x402014] = [bn.ReferenceSource(referenced.function, referenced.arch, 0x401070)]
    ((finding, _ctx),) = adapter.scan(referenced.view, max_entries=4096).findings
    assert finding.status == "rejected" and "0x402014" in finding.reason
    crowded = pic_view(resolved=True, known=5, intruder=True, count=100)
    for address in range(0x402018, 0x402018 + 4 * 70, 4):
        crowded.view.define_auto_data_var(address, bn.Type.int(4))
    starts = adapter._data_var_starts(crowded.view, 0x402000, 0x402000 + 400)
    assert adapter._foreign_vars(crowded.view, starts) == starts[adapter.MAX_FOREIGN_CHECKS:]
    crowded.view.fail["get_code_refs"] = RuntimeError("x")
    crowded.view.fail["get_data_var_at"] = RuntimeError("x")
    assert not adapter._own_object(crowded.view, 0x402014)


def test_targets_must_be_code_in_the_view():
    fixture = pic_view()
    fixture.view.data_sections.append((0x401140, 0x401141))
    ctx = context(fixture)
    blocked = adapter.solve(fixture.view, ctx, parse_idiom(PIC_IDIOM), max_entries=4096, allow_partial=False)
    assert blocked.blocked and "0x401140 is not in a code section" in blocked.blocked
    undecodable = pic_view()
    undecodable.view.undecodable.add(0x401160)
    ctx = context(undecodable)
    blocked = adapter.solve(undecodable.view, ctx, parse_idiom(PIC_IDIOM), max_entries=4096, allow_partial=False)
    assert blocked.blocked and "not a valid instruction" in blocked.blocked
    overlapping = pic_view()
    block = overlapping.function.add_block(0x401150, 0x401170)
    block.instructions = [0x401150, 0x40115E, 0x401168]
    ctx = context(overlapping)
    solution = adapter.solve(overlapping.view, ctx, parse_idiom(PIC_IDIOM), max_entries=4096, allow_partial=False)
    (doubted,) = [v for v in solution.verdicts if v.target == 0x401160]
    assert solution.blocked is None and doubted.ok and "inside the instruction at 0x40115e" in doubted.warnings[0]
    repair = pic_view(resolved=True, known=5, intruder=True, count=12)
    repair.view.undecodable.add(0x4011E0)
    ((finding, _ctx),) = adapter.scan(repair.view, max_entries=4096).findings
    assert finding.status == "rejected" and "not a valid instruction" in finding.reason


def test_the_code_check_remembers_and_polls():
    fixture = pic_view()
    ctx = context(fixture)
    calls = []
    check = adapter.code_check(fixture.view, ctx, lambda: bool(calls.append(1)))
    assert check(0x401100, False) == (None, None) and check(0x401100, False) == (None, None)
    for address in range(0x401000, 0x401000 + 300):
        check(address, False)
    assert len(calls) == 1  # polled once, at the 256th new target
    with pytest.raises(AnalysisCancelled):
        stop = adapter.code_check(fixture.view, ctx, lambda: True)
        for address in range(0x401000, 0x401000 + 300):
            stop(address, False)
    bare = type("Bare", (), {})()
    assert adapter._code_reasons(bare, ctx, 0x401100, False) == (None, None)
    broken = pic_view()
    broken.view.is_offset_code_semantics = lambda address: 1 / 0
    broken.view.get_instruction_length = lambda address, arch: 1 / 0
    broken.view.get_basic_blocks_at = lambda address: 1 / 0
    assert adapter._code_reasons(broken.view, context(broken), 0x401100, False) == (None, None)
    thumb = tbb_view()
    arm = thumb.extra["arm"]
    arm_ctx = adapter.prepare(thumb.view, adapter.SiteRef(thumb.function, arm, 0x8100))
    thumb.function.add_block(0x8108, 0x8120, thumb.arch).instructions = [0x8108, 0x810C]
    assert adapter._code_reasons(thumb.view, arm_ctx, 0x810A, True)[1] == "inside the instruction at 0x8108"


def test_case_blocks_split_off_by_a_linear_sweep_only_warn():
    fixture = pic_view()
    orphan = fixture.view.add_fake_function(0x401160, 0x401170)  # created by analysis, called by nothing
    ctx = context(fixture)
    solution = adapter.solve(fixture.view, ctx, parse_idiom(PIC_IDIOM), max_entries=4096, allow_partial=False)
    (warned,) = [v for v in solution.verdicts if v.target == 0x401160]
    assert solution.blocked is None and warned.ok and "nothing else calls" in warned.warnings[0]
    fixture.view.code_refs[0x401160] = [bn.ReferenceSource(None, fixture.arch, 0x401080)]  # from inside the hull
    assert adapter.solve(fixture.view, context(fixture), parse_idiom(PIC_IDIOM), max_entries=4096,
                         allow_partial=False).blocked is None
    fixture.view.code_refs[0x401160].append(bn.ReferenceSource(None, fixture.arch, 0x405000))  # a call from afar
    called = adapter.solve(fixture.view, context(fixture), parse_idiom(PIC_IDIOM), max_entries=4096,
                           allow_partial=False)
    assert called.blocked and "start of another function" in called.blocked
    user = pic_view()
    user.view.add_fake_function(0x401160, 0x401170, auto=False)
    assert "start of another function" in adapter.solve(user.view, context(user), parse_idiom(PIC_IDIOM),
                                                        max_entries=4096, allow_partial=False).blocked
    orphans = context(pic_view()).orphans
    assert "x" not in orphans and 0x500000 not in orphans and 0x401100 not in orphans  # no function there
    many = pic_view()
    many.view.add_fake_function(0x401160, 0x401170)
    many.view.code_refs[0x401160] = [bn.ReferenceSource(None, many.arch, 0x401080)] * 70
    assert 0x401160 not in context(many).orphans  # too many references to call it an orphan
    old = pic_view()
    old.view.add_fake_function(0x401160, 0x401170)
    old.view.get_functions_at = None
    assert 0x401160 in context(old).orphans  # an older API: get_function_at
    old.view.get_code_refs = None
    assert 0x401160 not in context(old).orphans
    assert orphan.auto


def test_user_data_inside_a_table_leaves_it_untyped():
    fixture = pic_view()
    fixture.view.define_user_data_var(0x402010, bn.Type.int(4, True))
    _ctx, _solution, summary = apply_idiom(fixture)
    assert summary.tables_untyped == 1 and fixture.view.get_data_var_at(0x402000) is None
    assert fixture.view.get_data_var_at(0x402010) is not None and "untyped" in summary.notes[-1]
    assert dict(summary.rows())["Tables left untyped (user data inside)"] == "1"
    repaired = pic_view(resolved=True, known=5, user_intruder=True, count=12)
    ((finding, ctx),) = adapter.scan(repaired.view, max_entries=4096).findings
    summary = adapter.apply_items(repaired.view, [adapter.item_from_finding(repaired.view, ctx, finding)])
    assert summary.tables_untyped == 1 and repaired.view.get_data_var_at(0x402000) is None
    assert repaired.view.get_data_var_at(0x402014) is not None
    writer = adapter._Writer(type("Broken", (), {})(), adapter.ApplySummary(), adapter.ApplyOptions(), None)
    assert writer.user_data_inside(0x402000, 16) is None


def test_intruders_are_left_alone_when_tables_are_not_typed():
    fixture = pic_view(resolved=True, known=5, intruder=True, count=12)
    ((finding, ctx),) = adapter.scan(fixture.view, max_entries=4096).findings
    summary = adapter.apply_items(fixture.view, [adapter.item_from_finding(fixture.view, ctx, finding)],
                                  adapter.ApplyOptions(type_tables=False))
    assert summary.intruders_removed == 0 and fixture.view.get_data_var_at(0x402014) is not None
    assert len(fixture.function.branches[("x86_64", 0x401050)]) == 12


def test_a_cancelled_repair_cannot_bring_removed_automatic_variables_back():
    fixture = pic_view(resolved=True, known=5, intruder=True, count=12)
    ((finding, ctx),) = adapter.scan(fixture.view, max_entries=4096).findings
    calls = []
    summary = adapter.apply_items(fixture.view, [adapter.item_from_finding(fixture.view, ctx, finding)],
                                  cancelled=lambda: len(calls) > 0 or bool(calls.append(1)))
    assert summary.cancelled and summary.reverted and summary.intruders_removed == 1
    assert fixture.view.get_data_var_at(0x402000) is None  # the typed table (a user action) was undone
    assert fixture.view.get_data_var_at(0x402014) is None and 0x402014 in fixture.view.blacklisted
    assert any("stay removed" in t for _l, t, _g in bn.LOG)


def test_a_jump_whose_analysis_is_not_updated_yet_is_pending():
    fixture = pic_view()
    fixture.view.update_analysis = lambda: None  # Binary Ninja updates in the background: not done yet
    apply_idiom(fixture)
    (row,) = adapter.scan(fixture.view, max_entries=4096).solved
    assert row.verdict == "pending" and "not finished analysing" in row.note and row.targets == 9
    odd = context(fixture)
    odd.functions = [type("Odd", (), {"needs_update": property(lambda self: 1 / 0)})()]
    assert adapter._analysis_pending(odd) is False
    del fixture.view.update_analysis
    fixture.view.update_analysis()
    assert adapter.scan(fixture.view, max_entries=4096).solved[0].verdict == "ok"


def test_a_state_too_large_to_store_keeps_the_earlier_one(monkeypatch):
    fixture = pic_view()
    apply_idiom(fixture)
    real = adapter.encode_state
    monkeypatch.setattr(adapter, "encode_state", lambda entries, start: real(entries, start, limit=50))
    shorter = PIC_IDIOM.replace("count=8", "count=4").replace(" default=0x401400", "")
    _ctx, _solution, summary = apply_idiom(fixture, shorter)
    assert summary.jumps == 1 and not summary.stored and "not stored" in summary.notes[-1]
    (entry,) = adapter.load_state(fixture.view).values()
    assert entry.idiom == parse_idiom(PIC_IDIOM)  # the earlier record is kept, not overwritten
    assert any("were not stored" in t for _l, t, _g in bn.LOG)


def test_stored_idioms_that_do_not_fit_the_view_are_dropped():
    view = bn.BinaryView(bytes(16), start=0x1000, arch=bn.Architecture("x86", 4))
    entries = [StateEntry("x86", 0x10, parse_idiom("table=0x100000000 count=1"), "manual"),
               StateEntry("x86", 0x20, parse_idiom("table=0x2000 count=1"), "manual")]
    view.put_metadata(STATE_KEY, encode_state(entries, 0x1000))
    assert list(adapter.load_state(view)) == [("x86", 0x1020)]
    assert any("do not fit the view's 32-bit addresses" in t for _l, t, _g in bn.LOG)


def test_the_dialog_starts_at_the_first_index_and_knows_value_tables():
    fixture = pic_view(index_values=unsigned(3, 9))
    _idiom, defaults, _note = adapter.form_defaults(fixture.view, context(fixture), 4096)
    assert defaults["first"] == 3 and defaults["table"] == 0x40200C
    il = IL()
    index = il.var("rcx", 1, values=unsigned(0, 9))
    inner = il.op("MLIL_LOAD_SSA", 1, src=il.op("MLIL_ADD", left=il.const(0x402100), right=index))
    scaled = il.op("MLIL_LSL", left=il.op("MLIL_ZX", src=inner), right=il.op("MLIL_CONST", 1, constant=2))
    outer = il.op("MLIL_LOAD_SSA", 4, src=il.op("MLIL_ADD", left=il.const(0x402000), right=scaled))
    two_level = pic_view()
    two_level.function.llil[0x401050].mlil = il.op("MLIL_JUMP", 0, dest=il.op(
        "MLIL_ADD", left=il.op("MLIL_ZX", src=outer), right=il.const(0x400000)))
    ctx = context(two_level)
    idiom, defaults, note = adapter.form_defaults(two_level.view, ctx, 4096)
    assert idiom is None and (defaults["values"], defaults["vcount"], defaults["vsize"]) == (0x402100, 10, 0)
    assert "value table" in note
    row = adapter.remaining_row(two_level.view, ctx, max_entries=4096, lookup_limit=4095)
    assert row.extent is None and "value table at 0x402100" in row.note
    broken = context(pic_view())
    broken.tree = ExprNode("mystery")
    assert adapter._value_hint(broken) is None


def test_the_fake_models_the_real_interworking_and_dialog_fields():
    arm = bn.Architecture("armv7", 4, bn.Endianness.LittleEndian, 4)
    thumb, address = arm.get_associated_arch_by_address(0x8301)
    assert (thumb.name, address) == ("thumb2", 0x8300) and arm.get_associated_arch_by_address(0x8302)[0] is arm
    assert bn.IntegerField("x", (1 << 64) - 5).default == -5 and bn.AddressField("y", None, 0, -1).default == (1 << 64) - 1


# --------------------------------------------------------------------------- unreadable stored sites are kept


def _with_a_bad_site(fixture, start=None):
    """The fixture's stored state plus one site that cannot be read (written for ``start``, default the view's)."""
    data = json.loads(fixture.view.query_metadata(STATE_KEY))
    bad = {"idiom": "table=0x402000 count=2", "origin": "bogus", "targets": [], "auto": []}
    data["sites"]["x86_64@0x9000"] = bad
    if start is not None:
        data["start"] = start
    fixture.view.put_metadata(STATE_KEY, json.dumps(data))
    return bad


def test_one_unreadable_site_does_not_lose_the_others_and_is_kept_when_writing():
    fixture = pic_view()
    apply_idiom(fixture)
    bad = _with_a_bad_site(fixture)
    assert list(adapter.load_state(fixture.view)) == [("x86_64", 0x401050)]  # the good site is still read
    assert any("at least 1 stored sites were ignored (the stored state has an unknown origin)" in t
               for _l, t, _g in bn.LOG)
    scan = adapter.scan(fixture.view, max_entries=4096)
    assert scan.ignored == 1 and [row.verdict for row in scan.solved] == ["ok"]
    shorter = PIC_IDIOM.replace("count=8", "count=4").replace(" default=0x401400", "")
    _ctx, _solution, summary = apply_idiom(fixture, shorter)
    assert summary.jumps == 1 and summary.stored and summary.state_ignored == 1
    assert ("Unreadable stored idioms kept (at least)", "1") in summary.rows()
    raw = json.loads(fixture.view.query_metadata(STATE_KEY))
    assert raw["sites"]["x86_64@0x9000"] == bad  # written back unchanged, not erased
    (entry,) = adapter.load_state(fixture.view).values()
    assert entry.idiom == parse_idiom(shorter)
    assert not any("could not be read" in name for name, _v in adapter.ApplySummary().rows())


def test_unreadable_sites_of_another_view_start_are_not_overwritten():
    fixture = pic_view()
    apply_idiom(fixture)
    _with_a_bad_site(fixture, start=0x300000)
    before = fixture.view.query_metadata(STATE_KEY)
    shorter = PIC_IDIOM.replace("count=8", "count=4").replace(" default=0x401400", "")
    _ctx, _solution, summary = apply_idiom(fixture, shorter)
    assert summary.jumps == 1 and not summary.stored and "another view start" in summary.notes[-1]
    assert fixture.view.query_metadata(STATE_KEY) == before


def test_idioms_too_wide_for_the_view_are_kept_in_the_stored_state():
    view = bn.BinaryView(bytes(16), start=0x1000, arch=bn.Architecture("x86", 4))
    entries = [StateEntry("x86", 0x10, parse_idiom("table=0x100000000 count=1"), "manual"),
               StateEntry("x86", 0x20, parse_idiom("table=0x2000 count=1"), "manual")]
    view.put_metadata(STATE_KEY, encode_state(entries, 0x1000))
    state, read = adapter._read_stored(view)
    assert list(state) == [("x86", 0x1020)] and [site.key for site in read.rejected] == ["x86@0x10"]
    kept = encode_state(read.entries, 0x1000, keep=read)
    assert len(decode_state(kept, start=0x1000)) == 2  # nothing lost


def test_jumps_tagged_counts_only_jumps_that_got_a_tag():
    fixture = pic_view()
    fixture.function.fail["add_tag"] = RuntimeError("no")
    _ctx, _solution, summary = apply_idiom(fixture)
    assert summary.jumps == 1 and summary.tags == 0 and summary.errors >= 1
    again = pic_view()
    _ctx, _solution, summary = apply_idiom(again)
    assert summary.tags == 1 and again.function.tags


def test_a_first_index_past_the_case_range_is_noted(monkeypatch):
    import dataclasses
    fixture = pic_view()
    ctx = context(fixture)
    real = adapter.plan
    monkeypatch.setattr(adapter, "plan", lambda tree, info: dataclasses.replace(real(tree, info),
                                                                                first_index=(1 << 63) - 2))
    idiom, defaults, note = adapter.form_defaults(fixture.view, ctx, 4096)
    assert "gives no 64-bit cases: first= is 0" in note and defaults.get("first", 0) == 0
    assert idiom is None or idiom.first_case == 0
    row = adapter.remaining_row(fixture.view, ctx, max_entries=4096, lookup_limit=4095)
    assert "gives no 64-bit cases" in row.note
    assert row.suggestion is None or "first=0" in row.suggestion or "first=" not in row.suggestion
