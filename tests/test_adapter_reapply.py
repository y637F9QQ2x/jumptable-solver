"""Re-applying idioms: the report's re-check, the tag and comments of an earlier idiom, Thumb duplicates and
cancelling while the stored state is read."""

from __future__ import annotations

import json

import binaryninja as bn
import pytest

from jumptable_solver import bn_adapter as adapter
from jumptable_solver.core.errors import AnalysisCancelled
from jumptable_solver.core.idiom import parse_idiom
from jumptable_solver.core.report import preview_summary
from jumptable_solver.core.state import STATE_KEY, StateEntry, decode_state, encode_state

from tables import RO, RX, make_view, pack, pic_view

PIC = "table=0x402000 count=8 size=4 signed kind=relative base=table shift=0 first=0"
SITE = ("x86_64", 0x401050)


def context(fixture):
    ref = adapter.find_site(fixture.view, fixture.source)
    assert ref is not None
    return adapter.prepare(fixture.view, ref, state=adapter.load_state(fixture.view))


def apply_idiom(fixture, text, *, allow_partial=False, options=adapter.ApplyOptions(), cancelled=None):
    ctx = context(fixture)
    solution = adapter.solve(fixture.view, ctx, parse_idiom(text, source=ctx.site.source, arch=ctx.info),
                             max_entries=4096, allow_partial=allow_partial)
    summary = adapter.apply_items(fixture.view, [adapter.item_from_solution(ctx, solution)], options,
                                  cancelled=cancelled)
    return ctx, solution, summary


# --------------------------------------------------------------------------- the report's re-check


def test_a_partially_applied_idiom_is_checked_with_the_same_setting():
    fixture = pic_view()
    _ctx, solution, summary = apply_idiom(fixture, PIC + " default=0x500000", allow_partial=True)  # unmapped default
    assert summary.jumps == 1 and len(solution.apply_targets) == 8 and 0x500000 not in solution.apply_targets
    (row,) = adapter.scan(fixture.view, max_entries=4096, allow_partial=True).solved
    assert (row.verdict, row.note) == ("ok", "")
    (row,) = adapter.scan(fixture.view, max_entries=4096, allow_partial=False).solved
    assert row.verdict == "invalid" and "0x500000 is not in any segment" in row.note
    assert adapter.scan(fixture.view, max_entries=4096).solved[0].verdict == "invalid"  # the default is strict
    ctx = context(fixture)
    assert adapter.solved_row(fixture.view, ctx, max_entries=4096, allow_partial=True).verdict == "ok"


# --------------------------------------------------------------------------- the tag of an earlier idiom


def test_a_different_idiom_replaces_the_tag():
    fixture = pic_view()
    apply_idiom(fixture, PIC + " default=0x401400")
    assert [t[1] for t in fixture.function.tags] == ["9 targets: " + PIC + " default=0x401400"]
    _ctx, _solution, summary = apply_idiom(fixture, PIC)
    (tag,) = fixture.function.tags
    assert tag[1].startswith("8 targets:") and "default=" not in tag[1] and tag[1] == "8 targets: " + PIC
    assert (tag[0], tag[2], tag[3], tag[4]) == ("Jump Table Solver", 0x401050, False, "x86_64")
    assert summary.tags == 1 and summary.errors == 0
    _ctx, _solution, again = apply_idiom(fixture, PIC)  # the same idiom: nothing to do, the tag stays
    assert again.unchanged == 1 and again.tags == 0 and len(fixture.function.tags) == 1


def test_a_tag_that_cannot_be_removed_is_reported_and_the_new_one_still_written():
    fixture = pic_view()
    apply_idiom(fixture, PIC + " default=0x401400")
    fixture.function.fail["remove_user_address_tags_of_type"] = RuntimeError("no")
    _ctx, _solution, summary = apply_idiom(fixture, PIC)
    assert summary.errors == 1 and [t[1][:10] for t in fixture.function.tags] == ["9 targets:", "8 targets:"]


def test_the_tag_is_replaced_when_only_the_target_count_changed():
    fixture = pic_view()
    apply_idiom(fixture, PIC)
    fixture.function.add_auto_branches(0x401050, [0x401300])  # Binary Ninja's own target now: it is kept
    _ctx, _solution, summary = apply_idiom(fixture, PIC)
    (tag,) = fixture.function.tags
    assert summary.jumps == 1 and tag[1] == "9 targets: " + PIC


# --------------------------------------------------------------------------- comments of an earlier idiom


def test_case_lines_of_targets_the_new_idiom_drops_are_removed():
    fixture = pic_view()
    comments = fixture.function.comments
    comments[0x401400] = "my note"
    apply_idiom(fixture, PIC + " default=0x401400")
    assert comments[0x401400] == "my note\n[jumptable-solver] default (switch at 0x401050)"
    _ctx, _solution, summary = apply_idiom(fixture, PIC)
    assert 0x401400 not in [b.dest_addr for b in fixture.function.branches[SITE]]
    assert comments[0x401400] == "my note" and "(switch at 0x401050)" not in comments[0x401400]
    assert comments[0x401100] == "[jumptable-solver] case 0 (switch at 0x401050)"
    shorter = PIC.replace("count=8", "count=3")
    _ctx, _solution, summary = apply_idiom(fixture, shorter)
    assert comments[0x401140] == "[jumptable-solver] case 2 (switch at 0x401050)"
    assert all("(switch at 0x401050)" not in comments[0x401100 + 0x20 * i] for i in range(3, 8))
    assert summary.comments == 5  # the five dropped targets; the three kept ones already had the right line


def test_lines_of_other_switches_and_user_lines_are_kept():
    fixture = pic_view()
    comments = fixture.function.comments
    comments[0x401400] = "[jumptable-solver] case 9 (switch at 0x401999)\nuser line"
    apply_idiom(fixture, PIC + " default=0x401400")
    apply_idiom(fixture, PIC)
    assert comments[0x401400] == "[jumptable-solver] case 9 (switch at 0x401999)\nuser line"


def test_an_earlier_idiom_stored_without_its_targets_is_decoded_again():
    fixture = pic_view()
    apply_idiom(fixture, PIC + " default=0x401400")
    raw = json.loads(fixture.view.query_metadata(STATE_KEY))
    raw["sites"]["x86_64@0x1050"]["targets"] = []  # left out of the stored state for size
    fixture.view.put_metadata(STATE_KEY, json.dumps(raw))
    assert context(fixture).entry.targets == ()
    _ctx, _solution, summary = apply_idiom(fixture, PIC)
    assert fixture.function.comments[0x401400] == "" and summary.errors == 0


def test_an_earlier_idiom_that_no_longer_decodes_is_reported():
    fixture = pic_view()
    apply_idiom(fixture, PIC)
    ctx = context(fixture)
    ctx.info = adapter.arch_info(bn.Architecture("tiny", 2))  # the table address no longer fits
    summary = adapter.ApplySummary()
    writer = adapter._Writer(fixture.view, summary, adapter.ApplyOptions(), None)
    assert writer.earlier_targets(ctx, ctx.entry.idiom) == () and summary.errors == 1
    assert any("could not decode the earlier idiom of 0x401050" in t for _l, t, _g in bn.LOG)


def test_comments_off_leaves_every_comment_alone():
    fixture = pic_view()
    apply_idiom(fixture, PIC + " default=0x401400")
    before = dict(fixture.function.comments)
    apply_idiom(fixture, PIC, options=adapter.ApplyOptions(case_comments=False))
    assert fixture.function.comments == before


# --------------------------------------------------------------------------- Thumb targets named twice


def _thumb_jump():
    """A Thumb-2 jump at 0x8100 that Binary Ninja resolved to 0x8200 and 0x8210 (even, as it reports them), with an
    absolute table whose four entries are the same code with bit 0 set (0x8201, 0x8211, 0x8221, 0x8231)."""
    arm = bn.Architecture("armv7", 4, bn.Endianness.LittleEndian, 4)
    thumb = bn.Architecture("thumb2", 4, bn.Endianness.LittleEndian, 2)
    arm.thumb = thumb
    table = b"".join(pack(target, 4) for target in (0x8201, 0x8211, 0x8221, 0x8231))
    view = make_view(arm, 0x8000, 0x2000, [(0x8000, 0x1000, RX), (0x9000, 0x1000, RO)], [(0x9000, table)])
    function = view.add_fake_function(0x8000, 0x8400, arch=thumb)
    function.add_block(0x80F0, 0x8104, thumb)
    function.add_auto_branches(0x8100, [0x8200, 0x8210], arch=thumb)
    return view, function, adapter.prepare(view, adapter.SiteRef(function, thumb, 0x8100))


def test_a_thumb_target_and_its_odd_raw_form_count_once():
    view, function, ctx = _thumb_jump()
    solution = adapter.solve(view, ctx, parse_idiom("table=0x9000 count=4 size=4 kind=absolute", arch=ctx.info),
                             max_entries=64, allow_partial=False)
    assert solution.blocked is None and solution.apply_targets == (0x8201, 0x8211, 0x8221, 0x8231)
    desired = adapter.desired_raw(ctx, solution.apply_targets)
    assert desired == [0x8200, 0x8210, 0x8221, 0x8231] and adapter.kept_raw(ctx) == [0x8200, 0x8210]
    current = adapter.code_addresses(ctx, adapter.current_raw(ctx))
    assert preview_summary(solution, current, adapter.code_addresses(ctx, desired)).startswith(
        "Apply 4 targets to the jump at 0x8100 (2 new, 0 removed, 2 kept)")
    adapter.apply_items(view, [adapter.item_from_solution(ctx, solution)])
    (tag,) = function.tags
    assert tag[1].startswith("4 targets:")
    assert [(b.dest_arch.name, b.dest_addr) for b in function.branches[("thumb2", 0x8100)]] == \
        [("thumb2", 0x8200), ("thumb2", 0x8210), ("thumb2", 0x8220), ("thumb2", 0x8230)]
    (entry,) = decode_state(view.query_metadata(STATE_KEY), start=view.start)
    assert entry.targets == (0x8200, 0x8210, 0x8221, 0x8231) and entry.auto == (0x8200, 0x8210)
    again = adapter.prepare(view, adapter.SiteRef(function, ctx.ref.arch, 0x8100), state=adapter.load_state(view))
    summary = adapter.apply_items(view, [adapter.item_from_solution(again, solution)])
    assert summary.unchanged == 1  # the same four branches: up to date


# --------------------------------------------------------------------------- cancelling while the state is read


def test_cancelling_while_the_stored_state_is_read_changes_nothing():
    fixture = pic_view()
    apply_idiom(fixture, PIC)
    view = fixture.view
    begun, mutations = view.undo_begun, list(view.mutations)
    ctx = context(fixture)
    solution = adapter.solve(view, ctx, parse_idiom(PIC + " default=0x401400"), max_entries=4096,
                             allow_partial=False)
    progress = []
    summary = adapter.apply_items(view, [adapter.item_from_solution(ctx, solution)], progress=progress.append,
                                  cancelled=lambda: True)
    assert summary.cancelled and not summary.reverted and summary.jumps == 0
    assert view.undo_begun == begun and view.mutations == mutations and view.analysis_updates == 1
    assert progress == ["reading the stored idioms"]
    assert any("cancelled before anything was changed" in t for _l, t, _g in bn.LOG)
    assert not any("changes made so far are kept" in t for _l, t, _g in bn.LOG)


def test_the_stored_idioms_are_checked_again_with_cancellation_polls():
    view = pic_view().view
    idiom = parse_idiom("table=0x402000 count=2")
    view.put_metadata(STATE_KEY, encode_state([StateEntry("x86_64", offset, idiom, "manual")
                                               for offset in range(300)], view.start))
    calls = []
    assert len(adapter.load_state(view, lambda: bool(calls.append(1)))) == 300
    assert len(calls) == 4  # two while decoding (entries 0 and 256), two while checking the idioms again
    answers = iter([False, False, True])  # the decoding finishes; the check is cancelled at its first poll
    with pytest.raises(AnalysisCancelled, match="reading the stored state"):
        adapter.load_state(view, lambda: next(answers))
