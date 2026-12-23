from __future__ import annotations

from jumptable_solver.core.evaluate import evaluate
from jumptable_solver.core.idiom import parse_idiom
from jumptable_solver.core.model import (MAX_REPORT_ROWS, MAX_SITES, EntryProblem, LoadExtent, RemainingRow, Resolution, Site, Solution,
                                         SolvedRow, TargetVerdict, TruncationFinding)
from jumptable_solver.core.report import (COMMENT_PREFIX, LOOKUP_SETTING, WRITABLE_SETTING, comment_line,
                                          markdown_report, md_escape, merge_comment, plain, plaintext_report,
                                          preview_markdown, preview_plaintext, preview_summary, site_text,
                                          strip_comment, tag_text, triage, verdict_text)
from jumptable_solver.core.validate import validate

from tables import x64_pic

SITE = Site("x86_64", 0x401050, 0x401000)
DASHES = (chr(0x2014), chr(0x2013))


def solution(blocked=None):
    fixture = x64_pic()
    resolution = evaluate(fixture.idiom, fixture.reader(), None, fixture.arch, fixture.source)
    verdicts = validate(resolution, fixture.arch, fixture.segments, hull=fixture.hull)
    return Solution(SITE, resolution, verdicts, () if blocked else resolution.targets, blocked, (0x401000,))


def test_escaping_and_plain_text():
    assert md_escape("a|b*c_[x]<y>`#\\") == "a\\|b\\*c\\_\\[x\\]\\<y\\>\\`\\#\\\\"
    assert md_escape("tab\there\x7f") == "tab\\x09here\\x7f"
    assert plain("a\nb") == "a\\x0ab" and plain("x" * 10, 4) == "xxxx..." and plain("ok") == "ok"
    assert site_text(SITE) == "0x401050 (x86_64)"


def test_comment_lines_are_per_jump_and_replaceable():
    line = comment_line("case 1, 5 to 7", 0x401050)
    assert line == f"{COMMENT_PREFIX} case 1, 5 to 7 (switch at 0x401050)"
    other = comment_line("default", 0x402000)
    existing = f"user note\n{comment_line('case 0', 0x401050)}\n{other}"
    assert strip_comment(existing, 0x401050) == f"user note\n{other}"
    assert merge_comment(existing, line, 0x401050) == f"user note\n{other}\n{line}"
    assert merge_comment("", line, 0x401050) == line and merge_comment(None, line, 1) == line
    assert strip_comment(None, 1) == "" and merge_comment(line, line, 0x401050) == line
    assert tag_text(3, "table=0x1 count=3") == "3 targets: table=0x1 count=3"


def test_verdict_text():
    assert verdict_text(None) == "not checked"
    assert verdict_text(TargetVerdict(1, True)) == "ok"
    assert verdict_text(TargetVerdict(1, True, (), ("in writable memory",))) == "ok (in writable memory)"
    assert verdict_text(TargetVerdict(1, False, ("a", "b"))) == "rejected: a; b"


def test_preview_lists_cases_problems_and_the_diff():
    ready = solution()
    current = [0x401100, 0x409999]
    desired = [0x401100, 0x401120]
    markdown = preview_markdown("Preview", ready, current=current, desired=desired)
    assert "`table=0x402000 count=8 size=4 signed kind=relative base=table shift=0 first=0 default=0x401400`" in markdown
    assert "| 3 | 3 | `0x401160` | ok |" in markdown and "| default | - | `0x401400` | ok |" in markdown
    assert "- Added (1): 0x401120" in markdown and "- Removed (1): 0x409999" in markdown and "- Kept: 1" in markdown
    assert "**Ready to apply:** 2 targets (8 from the idiom)." in markdown
    plaintext = preview_plaintext("Preview", ready, current=current, desired=desired)
    assert "Idiom: table=0x402000" in plaintext and "Ready to apply: 2 targets" in plaintext
    question = preview_summary(ready, current, desired)
    assert question.startswith("Apply 2 targets to the jump at 0x401050 (1 new, 1 removed, 1 kept)")
    for text in (markdown, plaintext, question):
        assert not any(dash in text for dash in DASHES)


def test_preview_of_a_blocked_solution_with_problems():
    blocked = solution("1 of 8 targets failed validation")
    resolution = blocked.resolution
    many = Resolution(resolution.idiom, resolution.cases * 300, resolution.targets,
                      tuple(EntryProblem(i, f"entry {i} could not be read") for i in range(MAX_REPORT_ROWS + 5)))
    big = Solution(SITE, many, blocked.verdicts, (), "blocked: reasons", (0x401000,))
    markdown = preview_markdown("Blocked", big, current=[], desired=[])
    assert "**Not applied:** blocked: reasons" in markdown and "... 700 more" in markdown
    assert "- ... 5 more" in markdown and "## Entries that could not be decoded" in markdown
    plaintext = preview_plaintext("Blocked", big, current=[], desired=[])
    assert "Not applied: blocked: reasons" in plaintext and "... 5 more problems" in plaintext
    assert "... 700 more" in plaintext
    assert preview_summary(big, [], []).endswith("cannot be applied: blocked: reasons")
    lots = preview_markdown("Lots", solution(), current=list(range(100)), desired=[])
    assert "and 36 more" in lots


def _finding(status, reason="r", **fields):
    return TruncationFinding(SITE, status, reason, **fields)


def test_triage_sorts_findings():
    findings = [_finding("repairable"), _finding("rejected"), _finding("unchecked"), _finding("complete"),
                _finding("complete")]
    result = triage([], findings, [], lookup_limit=100)
    assert (len(result.repairable), len(result.rejected), len(result.unchecked), result.complete) == (1, 1, 1, 2)
    assert result.lookup_limit == 100


def test_report_sections_and_hints():
    idiom = parse_idiom("table=0x402000 count=12 size=4 signed kind=relative base=table")
    solved = [SolvedRow(SITE, "table=0x1 count=1", "manual", 3, "ok"),
              SolvedRow(SITE, "table=0x2 count=1", "repair", 4, "changed", "2 targets missing")]
    findings = [_finding("repairable", idiom=idiom, known_count=5, extent_count=12, extra_targets=(1, 2),
                         intruders=(0x402014,)),
                _finding("rejected", "no table shape reproduces Binary Ninja's 5 targets"),
                _finding("unchecked", "no bound | pipe")]
    remaining = [RemainingRow(SITE, LoadExtent(0x402000, 4, 5000, 0, "index", 16), "table=0x402000 count=5000",
                              writable=True, over_limit=True),
                 RemainingRow(SITE, None, None, note="no bound for the table load")]
    result = triage(solved, findings, remaining)
    markdown = markdown_report("Report", "a.out", result, [("Jumps written", "1")])
    for needle in ("## Solved", "## Repairable", "## Rejected", "## Remaining", "## Unchecked",
                   "## Changes to the view", "| Jumps written | 1 |", "| Solved by this plugin | 2 |",
                   "| Repairable (cut short) | 1 |", "changed: 2 targets missing", "0x402014",
                   "table=0x402000 count=12 size=4 signed", WRITABLE_SETTING.replace("_", "\\_"),
                   LOOKUP_SETTING.replace("_", "\\_"), "5000 entries is more than", "(4095)", "stride 16",
                   "no bound \\| pipe", "no bound for the table load", "Use Specify Switch Idiom"):
        assert needle in markdown, needle
    assert markdown.index("## Rejected") < markdown.index("## Remaining") < markdown.index("## Unchecked")
    plaintext = plaintext_report("Report", "a.out", result, [("Jumps written", "1")])
    for needle in ("Solved 0x401050 (manual, 3 targets, ok): table=0x1 count=1", "Changed: Jumps written: 1",
                   "Repairable 0x401050: 5 of 12 entries, 2 new targets", "Rejected 0x401050: no table shape",
                   "Unchecked 0x401050: no bound | pipe", WRITABLE_SETTING, "suggestion table=0x402000 count=5000",
                   "changed: 2 targets missing"):
        assert needle in plaintext, needle
    for text in (markdown, plaintext):
        assert not any(dash in text for dash in DASHES)


def test_empty_report():
    markdown = markdown_report("Report", "a.out", triage([], [], []))
    for needle in ("No jump has been solved", "No resolved table was found cut short", "No table was rejected",
                   "Binary Ninja resolved every indirect jump", "Every resolved table was checked"):
        assert needle in markdown
    assert "Changes to the view" not in markdown
    assert plaintext_report("Report", "a.out", triage([], [], [])).startswith("Report\nJump tables of a.out")


def test_sections_are_capped():
    count = MAX_REPORT_ROWS + 3
    solved = [SolvedRow(SITE, "t", "manual", 1, "ok")] * count
    findings = ([_finding("repairable")] * count + [_finding("rejected")] * count + [_finding("unchecked")] * count)
    remaining = [RemainingRow(SITE)] * count
    result = triage(solved, findings, remaining)
    markdown = markdown_report("Report", "a.out", result)
    assert markdown.count("... 3 more") == 5
    plaintext = plaintext_report("Report", "a.out", result)
    for kind in ("solved", "repairable", "rejected", "remaining", "unchecked"):
        assert f"... 3 more {kind}" in plaintext
    repairable_rows = [line for line in markdown.splitlines() if line.startswith("| `0x401050` | 0 |")]
    assert len(repairable_rows) == MAX_REPORT_ROWS


def test_the_repair_preview_lists_every_new_target_and_data_variable():
    idiom = parse_idiom("table=0x402000 count=12 size=4 signed kind=relative base=table")
    extra = tuple(0x401100 + 0x20 * i for i in range(5, 12))
    verdicts = tuple(TargetVerdict(t, True, (), ("in writable memory",) if t == extra[0] else ()) for t in extra)
    row = _finding("repairable", idiom=idiom, known_count=5, extent_count=12, extra_targets=extra,
                   intruders=(0x402014, 0x402024), verdicts=verdicts)
    result = triage([], [row], [])
    markdown = markdown_report("Report", "a.out", result)
    assert "### New targets of each repairable table" in markdown
    (line,) = [text for text in markdown.splitlines() if text.startswith("- Jump `0x401050`")]
    for value in extra + (0x402014, 0x402024):
        assert f"{value:#x}" in line
    assert "0x4011a0: ok (in writable memory)" in line and "stay removed after an undo" in markdown
    plaintext = plaintext_report("Report", "a.out", result)
    assert "Repairable 0x401050 new targets: 0x4011a0, 0x4011c0" in plaintext
    assert "Repairable 0x401050 warning: 0x4011a0: ok (in writable memory)" in plaintext
    assert "Repairable 0x401050 data variables inside the table: 0x402014, 0x402024" in plaintext
    many = triage([], [row] * 205, [])
    assert "The new targets of 5 further jumps are not spelled out here." in markdown_report("R", "a", many)
    assert "The new targets of 5 further repairable jumps" in plaintext_report("R", "a", many)
    lots = _finding("repairable", extra_targets=tuple(range(100)),
                    verdicts=tuple(TargetVerdict(t, True, (), ("x",)) for t in range(20)))
    detail = markdown_report("R", "a", triage([], [lots], []))
    assert "and 36 more" in detail and "and 4 more with warnings" in detail


def test_unreadable_stored_idioms_are_counted_in_the_totals():
    assert "could not be read" not in markdown_report("Report", "a.out", triage([], [], []))
    result = triage([], [], [], ignored_state=3)
    assert result.ignored_state == 3
    assert "| Stored idioms that could not be read (at least) | 3 |" in markdown_report("Report", "a.out", result)
    assert "Stored idioms that could not be read (at least): 3" in plaintext_report("Report", "a.out", result)


def test_a_scan_cut_at_the_site_cap_reports_lower_bounds():
    plain_result = triage([], [], [])
    assert plain_result.sites_truncated is False
    assert "at least" not in markdown_report("Report", "a.out", plain_result)
    assert "stopped after" not in plaintext_report("Report", "a.out", plain_result)
    result = triage([], [_finding("rejected", "x")], [], sites_truncated=True, ignored_state=2)
    assert result.sites_truncated is True
    markdown = markdown_report("Report", "a.out", result)
    plaintext = plaintext_report("Report", "a.out", result)
    for label in ("Solved by this plugin", "Repairable (cut short)", "Rejected", "Remaining unresolved", "Unchecked",
                  "Complete"):
        assert f"| {label} (at least) |" in markdown, label
        assert f"{label} (at least): " in plaintext, label
    assert "| Rejected (at least) | 1 |" in markdown and "Rejected (at least): 1" in plaintext
    assert "| Stored idioms that could not be read (at least) | 2 |" in markdown
    warning = f"the scan stopped after {MAX_SITES} indirect jumps; the rest were not checked"
    assert f"**Warning: {warning}" in markdown and f"Warning: {warning}" in plaintext
    assert markdown.index("stopped after") < markdown.index("## Solved")
    for text in (markdown, plaintext):
        assert not any(dash in text for dash in DASHES)


def test_a_stored_idiom_past_the_scan_cut_reads_not_checked():
    unchecked = SolvedRow(SITE, "table=0x2 count=1", "specify", 4, "not checked", "the scan stopped at the jump cap")
    result = triage([unchecked], [], [], sites_truncated=True)
    markdown = markdown_report("Report", "a.out", result)
    plaintext = plaintext_report("Report", "a.out", result)
    assert "| Solved by this plugin (at least) | 1 |" in markdown and "Solved by this plugin (at least): 1" in plaintext
    assert "| not checked: the scan stopped at the jump cap |" in markdown
    assert "(specify, 4 targets, not checked: the scan stopped at the jump cap)" in plaintext
    assert "no function contains" not in markdown + plaintext
