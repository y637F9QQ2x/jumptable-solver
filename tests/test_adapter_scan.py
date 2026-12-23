"""Scanning: the function start list, progress, and a bound with too many data variables to check."""

from __future__ import annotations

import binaryninja as bn
import pytest

from jumptable_solver import bn_adapter as adapter
from jumptable_solver.core.errors import AnalysisCancelled

from tables import pic_view


def test_scan_lists_function_starts_once_with_cancel_and_skips_odd_functions(monkeypatch):
    fixture = pic_view(resolved=True, known=5, intruder=True, count=12)

    class Odd:
        @property
        def start(self):
            raise RuntimeError("no start")

    real = list(fixture.view.functions)
    monkeypatch.setattr(type(fixture.view), "functions", property(lambda self: [Odd()] + real))
    scan = adapter.scan(fixture.view, max_entries=4096)
    assert [f.status for f, _ctx in scan.findings] == ["repairable"] and scan.sites == 1
    assert any("skipped a function: no start" in t for _l, t, _g in bn.LOG)
    listed = [fixture.function]
    assert adapter.function_starts(None, None, listed) == frozenset({0x401000})
    polls = []
    monkeypatch.setattr(adapter, "_STARTS_POLL", 1)
    with pytest.raises(AnalysisCancelled):
        adapter.scan(fixture.view, max_entries=4096, cancelled=lambda: polls.append(1) or len(polls) > 1)
    assert len(polls) == 2  # the second poll is the start listing's, before the first function is scanned


def test_scan_progress_counts_the_jumps_checked(monkeypatch):
    fixture = pic_view(resolved=True, known=5, intruder=True, count=12)
    fixture.view.add_fake_function(0x401800, 0x401900)
    monkeypatch.setattr(adapter, "_SCAN_POLL", 1)
    progress = []
    adapter.scan(fixture.view, max_entries=4096, progress=progress.append)
    assert progress == ["function 0/2, 0 jumps", "function 1/2, 1 jumps"]


def test_a_crowded_bound_is_rejected_as_too_many_to_check():
    crowded = pic_view(resolved=True, known=5, intruder=True, count=100)
    for address in range(0x402018, 0x402018 + 4 * 70, 4):
        crowded.view.define_auto_data_var(address, bn.Type.int(4))
    ((finding, _ctx),) = adapter.scan(crowded.view, max_entries=4096).findings
    assert finding.status == "rejected"
    assert f"more than {adapter.MAX_FOREIGN_CHECKS} data variables inside Binary Ninja's bound" in finding.reason
    assert "too many to check" in finding.reason and "the data variable at" not in finding.reason


def test_the_site_cap_is_exact_and_ignores_functions_without_jumps(monkeypatch):
    monkeypatch.setattr(adapter, "MAX_SITES", 1)
    tail = pic_view()
    tail.view.add_fake_function(0x401800, 0x401900)  # no indirect jump: nothing is left unchecked
    scan = adapter.scan(tail.view, max_entries=4096)
    assert scan.truncated is False and scan.sites == 1 and len(scan.remaining) == 1
    assert not any("indirect jumps; the rest are not checked" in t for _l, t, _g in bn.LOG)
    crowded = pic_view()
    crowded.function.unresolved += [(crowded.arch, 0x401060), (crowded.arch, 0x401070)]
    bn.LOG.clear()
    scan = adapter.scan(crowded.view, max_entries=4096)
    assert scan.truncated is True and scan.sites == 1 and len(scan.remaining) == 1  # one function, no overshoot
    assert sum("indirect jumps; the rest are not checked" in t for _l, t, _g in bn.LOG) == 1
    monkeypatch.setattr(adapter, "MAX_SITES", 3)
    scan = adapter.scan(crowded.view, max_entries=4096)
    assert scan.truncated is False and scan.sites == 3 and len(scan.remaining) == 3


def test_a_stored_idiom_past_the_cut_is_not_checked_rather_than_missing(monkeypatch):
    from test_adapter import apply_idiom

    fixture = pic_view()
    apply_idiom(fixture)
    early = fixture.view.add_fake_function(0x400e00, 0x400f00)  # listed first, so it fills the cap
    early.unresolved.append((fixture.arch, 0x400e50))
    monkeypatch.setattr(adapter, "MAX_SITES", 1)
    scan = adapter.scan(fixture.view, max_entries=4096)
    (row,) = scan.solved
    assert scan.truncated and row.site.source == 0x401050
    assert row.verdict == "not checked" and row.note == "the scan stopped at the jump cap"
    monkeypatch.setattr(adapter, "MAX_SITES", 100000)
    assert [row.verdict for row in adapter.scan(fixture.view, max_entries=4096).solved] == ["ok"]
