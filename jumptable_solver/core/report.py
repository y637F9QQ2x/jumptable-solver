"""Comment lines, the preview of one idiom and the Markdown and plain-text reports."""

from __future__ import annotations

from typing import Iterable, List, Optional, Sequence, Tuple

from .idiom import format_idiom
from .model import (MAX_REPORT_ROWS, MAX_SITES, LoadExtent, RemainingRow, Site, Solution, SolvedRow, TargetVerdict,
                    Triage, TruncationFinding)

__all__ = ["COMMENT_PREFIX", "MAX_COMMENT", "WRITABLE_SETTING", "LOOKUP_SETTING", "comment_line", "markdown_report",
           "md_escape", "merge_comment", "plain", "plaintext_report", "preview_markdown", "preview_plaintext",
           "preview_summary", "site_text", "strip_comment", "tag_text", "triage", "verdict_text"]

COMMENT_PREFIX = "[jumptable-solver]"
#: Longest comment line or tag text written to the view.
MAX_COMMENT = 1024
WRITABLE_SETTING = "analysis.conservative.solveIndirectJumpTablesInWritableMemory"
LOOKUP_SETTING = "analysis.limits.maxLookupTableSize"
#: Repairable jumps whose new targets are spelled out, and new targets (and warnings) listed per jump.
MAX_DETAIL_JUMPS = 200
MAX_DETAIL_TARGETS = 64
MAX_DETAIL_WARNINGS = 16
_MD_SPECIAL = "\\`*_[]<>|#"


def md_escape(text: object) -> str:
    """``text`` as inert Markdown on one line."""
    out = []
    for char in str(text):
        if char in _MD_SPECIAL:
            out.append("\\" + char)
        elif ord(char) < 0x20 or ord(char) == 0x7F:
            out.append(f"\\x{ord(char):02x}")
        else:
            out.append(char)
    return "".join(out)


def plain(text: object, limit: int = MAX_COMMENT) -> str:
    """``text`` on one line (control characters escaped), cut to ``limit`` characters."""
    head = str(text)[:limit + 1]
    escaped = "".join(c if ord(c) >= 0x20 and ord(c) != 0x7F else f"\\x{ord(c):02x}" for c in head)
    return escaped if len(escaped) <= limit else escaped[:limit] + "..."


def site_text(site: Site) -> str:
    return f"{site.source:#x} ({site.arch_name})"


def comment_line(label: str, source: int) -> str:
    """The comment line placed on a case target of the jump at ``source``."""
    return plain(f"{COMMENT_PREFIX} {label} (switch at {source:#x})")


def _ours(line: str, source: int) -> bool:
    return line.startswith(COMMENT_PREFIX) and line.endswith(f"(switch at {source:#x})")


def strip_comment(existing: Optional[str], source: int) -> str:
    """``existing`` without the lines this plugin wrote for the jump at ``source`` (other lines are kept)."""
    if not existing:
        return ""
    return "\n".join(line for line in str(existing).split("\n") if not _ours(line, source))


def merge_comment(existing: Optional[str], line: str, source: int) -> str:
    """``existing`` with this plugin's line for the jump at ``source`` replaced by ``line``."""
    kept = strip_comment(existing, source)
    return f"{kept}\n{line}" if kept else line


def tag_text(solution_targets: int, idiom_text: str) -> str:
    return plain(f"{solution_targets} targets: {idiom_text}")


def verdict_text(verdict: Optional[TargetVerdict]) -> str:
    if verdict is None:
        return "not checked"
    if not verdict.ok:
        return "rejected: " + "; ".join(verdict.reasons)
    if verdict.warnings:
        return "ok (" + "; ".join(verdict.warnings) + ")"
    return "ok"


def _cap(rows: Sequence, limit: int = MAX_REPORT_ROWS) -> Tuple[Sequence, int]:
    return rows[:limit], max(0, len(rows) - limit)


def _addresses(values: Iterable[int], limit: int = 64) -> str:
    items = list(values)
    text = ", ".join(f"{v:#x}" for v in items[:limit])
    if len(items) > limit:
        text += f" and {len(items) - limit} more"
    return text or "none"


# --------------------------------------------------------------------------- preview of one idiom


def _diff(current: Sequence[int], desired: Sequence[int]) -> Tuple[List[int], List[int], int]:
    now = set(current)
    wanted = set(desired)
    return sorted(wanted - now), sorted(now - wanted), len(wanted & now)


def preview_summary(solution: Solution, current: Sequence[int], desired: Sequence[int]) -> str:
    """The question asked before applying one idiom."""
    added, removed, kept = _diff(current, desired)
    jump = solution.site.source
    if solution.blocked:
        return f"The idiom for the jump at {jump:#x} cannot be applied: {solution.blocked}"
    return (f"Apply {len(desired)} targets to the jump at {jump:#x} ({len(added)} new, {len(removed)} removed, "
            f"{kept} kept) in {len(solution.functions) or 1} function(s)? The changes are one undo step.")


def preview_markdown(title: str, solution: Solution, *, current: Sequence[int], desired: Sequence[int]) -> str:
    """Markdown preview: the idiom, every case with its target and verdict, problems and the target diff."""
    resolution = solution.resolution
    idiom_text = format_idiom(resolution.idiom)
    verdicts = {v.target: v for v in solution.verdicts}
    lines = [f"# {md_escape(title)}", "",
             f"Jump at `{solution.site.source:#x}` ({md_escape(solution.site.arch_name)}) in "
             f"{len(solution.functions) or 1} function(s): {md_escape(_addresses(solution.functions))}.", "",
             "## Idiom", "", f"`{idiom_text}`", "", "## Cases", "",
             "| Case | Entry | Target | Check |", "|---|---|---|---|"]
    rows, more = _cap(resolution.cases)
    for case in rows:
        value = "default" if case.value is None else str(case.value)
        entry = "-" if case.entry < 0 else str(case.entry)
        lines.append(f"| {value} | {entry} | `{case.target:#x}` | {md_escape(verdict_text(verdicts.get(case.target)))} |")
    if more:
        lines.append(f"| ... {more} more | | | |")
    if resolution.problems:
        lines += ["", "## Entries that could not be decoded", ""]
        rows, more = _cap(resolution.problems)
        lines += [f"- {md_escape(p.reason)}" for p in rows]
        if more:
            lines.append(f"- ... {more} more")
    added, removed, kept = _diff(current, desired)
    lines += ["", "## Changes to the jump's targets", "",
              f"- Added ({len(added)}): {_addresses(added)}",
              f"- Removed ({len(removed)}): {_addresses(removed)}",
              f"- Kept: {kept}", ""]
    if solution.blocked:
        lines.append(f"**Not applied:** {md_escape(solution.blocked)}")
    else:
        lines.append(f"**Ready to apply:** {len(desired)} targets ({len(solution.apply_targets)} from the idiom).")
    return "\n".join(lines) + "\n"


def preview_plaintext(title: str, solution: Solution, *, current: Sequence[int], desired: Sequence[int]) -> str:
    resolution = solution.resolution
    verdicts = {v.target: v for v in solution.verdicts}
    lines = [title, f"Jump at {solution.site.source:#x} ({plain(solution.site.arch_name, 64)})",
             f"Idiom: {format_idiom(resolution.idiom)}", "Cases:"]
    rows, more = _cap(resolution.cases)
    for case in rows:
        value = "default" if case.value is None else str(case.value)
        lines.append(f"  {value}: {case.target:#x} {verdict_text(verdicts.get(case.target))}")
    if more:
        lines.append(f"  ... {more} more")
    rows, more = _cap(resolution.problems)
    lines += [f"Problem: {p.reason}" for p in rows]
    if more:
        lines.append(f"... {more} more problems")
    added, removed, kept = _diff(current, desired)
    lines += [f"Added ({len(added)}): {_addresses(added)}", f"Removed ({len(removed)}): {_addresses(removed)}",
              f"Kept: {kept}", f"Not applied: {solution.blocked}" if solution.blocked else
              f"Ready to apply: {len(desired)} targets"]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- triage report


def triage(solved: Sequence[SolvedRow], findings: Sequence[TruncationFinding], remaining: Sequence[RemainingRow],
           *, lookup_limit: int = 4095, ignored_state: int = 0, sites_truncated: bool = False) -> Triage:
    """Sort the findings of a scan into the report's sections (``ignored_state``: stored sites that could not be
    read; ``sites_truncated``: the scan stopped at :data:`~.model.MAX_SITES` jumps)."""
    by_status = {status: [f for f in findings if f.status == status]
                 for status in ("repairable", "rejected", "unchecked", "complete")}
    return Triage(tuple(solved), tuple(by_status["repairable"]), tuple(by_status["rejected"]), tuple(remaining),
                  tuple(by_status["unchecked"]), len(by_status["complete"]), lookup_limit, ignored_state,
                  bool(sites_truncated))


def _repair_details(row: TruncationFinding) -> Tuple[str, List[str], str]:
    """``(new targets, warnings, data variables)`` of one repairable jump, capped, as plain text."""
    targets = _addresses(row.extra_targets, MAX_DETAIL_TARGETS)
    warned = [v for v in row.verdicts if v.warnings or not v.ok]
    warnings = [f"{v.target:#x}: {verdict_text(v)}" for v in warned[:MAX_DETAIL_WARNINGS]]
    if len(warned) > MAX_DETAIL_WARNINGS:
        warnings.append(f"and {len(warned) - MAX_DETAIL_WARNINGS} more with warnings")
    return targets, warnings, _addresses(row.intruders, MAX_DETAIL_TARGETS)


def _detail_rows(result: Triage) -> Tuple[Sequence[TruncationFinding], int]:
    rows = [row for row in result.repairable if row.extra_targets or row.intruders]
    return rows[:MAX_DETAIL_JUMPS], max(0, len(rows) - MAX_DETAIL_JUMPS)


def _extent_text(extent: Optional[LoadExtent]) -> str:
    if extent is None:
        return "none"
    stride = f", stride {extent.stride}" if extent.stride else ""
    return f"{extent.count} x {extent.entry_size} bytes at {extent.table:#x}{stride} (from the {extent.origin})"


def _remaining_notes(row: RemainingRow, lookup_limit: int) -> List[str]:
    notes = []
    if row.writable:
        notes.append(f"the table is in writable memory: Binary Ninja solves such tables when {WRITABLE_SETTING} is on")
    if row.over_limit and row.extent is not None:
        notes.append(f"{row.extent.count} entries is more than {LOOKUP_SETTING} ({lookup_limit})")
    if row.note:
        notes.append(row.note)
    return notes


def _totals(result: Triage) -> List[Tuple[str, int]]:
    counts = [("Solved by this plugin", len(result.solved)), ("Repairable (cut short)", len(result.repairable)),
              ("Rejected", len(result.rejected)), ("Remaining unresolved", len(result.remaining)),
              ("Unchecked", len(result.unchecked)), ("Complete", result.complete)]
    if result.sites_truncated:
        counts = [(f"{name} (at least)", count) for name, count in counts]
    return counts + \
        ([("Stored idioms that could not be read (at least)", result.ignored_state)] if result.ignored_state else [])


def _truncated_warning(result: Triage) -> List[str]:
    if not result.sites_truncated:
        return []
    return [f"Warning: the scan stopped after {MAX_SITES} indirect jumps; the rest were not checked, so every "
            "count is a lower bound."]


def markdown_report(title: str, file_name: str, result: Triage, applied: Sequence[Tuple[str, str]] = ()) -> str:
    """The report of a scan: totals, the changes made, and the Solved, Repairable, Rejected, Remaining and
    Unchecked sections (each at most :data:`~.model.MAX_REPORT_ROWS` rows)."""
    lines = [f"# {md_escape(title)}", "", f"Jump tables of {md_escape(file_name)}.", "", "| Jumps | Count |",
             "|---|---|"]
    lines += [f"| {name} | {count} |" for name, count in _totals(result)]
    lines += [line for text in _truncated_warning(result) for line in ("", f"**{text}**")]
    if applied:
        lines += ["", "## Changes to the view", "", "| Change | Count |", "|---|---|"]
        lines += [f"| {md_escape(name)} | {md_escape(value)} |" for name, value in applied]
    lines += ["", "## Solved", ""]
    if result.solved:
        lines += ["| Jump | Origin | Targets | Check | Idiom |", "|---|---|---|---|---|"]
        rows, more = _cap(result.solved)
        for row in rows:
            check = row.verdict + (f": {row.note}" if row.note else "")
            lines.append(f"| `{row.site.source:#x}` | {row.origin} | {row.targets} | {md_escape(check)} | "
                         f"`{row.idiom_text}` |")
        if more:
            lines.append(f"| ... {more} more | | | | |")
    else:
        lines.append("No jump has been solved by this plugin yet.")
    lines += ["", "## Repairable", ""]
    if result.repairable:
        lines += ["| Jump | Binary Ninja's entries | Bound | New targets | Data variables inside | Idiom |",
                  "|---|---|---|---|---|---|"]
        rows, more = _cap(result.repairable)
        for row in rows:
            idiom = f"`{format_idiom(row.idiom)}`" if row.idiom is not None else ""
            lines.append(f"| `{row.site.source:#x}` | {row.known_count} | {row.extent_count} | "
                         f"{len(row.extra_targets)} | {md_escape(_addresses(row.intruders, 8))} | {idiom} |")
        if more:
            lines.append(f"| ... {more} more | | | | | |")
        details, hidden = _detail_rows(result)
        if details:
            lines += ["", "### New targets of each repairable table", "",
                      "Every new target passed validation; warnings are listed. Automatically discovered data "
                      "variables inside a table are removed when the table is typed (they stay removed after an "
                      "undo), user ones are kept.", ""]
            for row in details:
                targets, warnings, inside = _repair_details(row)
                text = f"- Jump `{row.site.source:#x}`: new targets {md_escape(targets)}"
                if warnings:
                    text += f"; warnings: {md_escape('; '.join(warnings))}"
                lines.append(text + f"; data variables inside the table: {md_escape(inside)}")
            if hidden:
                lines.append(f"- The new targets of {hidden} further jumps are not spelled out here.")
    else:
        lines.append("No resolved table was found cut short.")
    for heading, rows_in, empty in (("Rejected", result.rejected, "No table was rejected."),
                                    ("Unchecked", result.unchecked, "Every resolved table was checked.")):
        lines += ["", f"## {heading}", ""]
        if rows_in:
            lines += ["| Jump | Reason |", "|---|---|"]
            rows, more = _cap(rows_in)
            lines += [f"| `{row.site.source:#x}` | {md_escape(row.reason)} |" for row in rows]
            if more:
                lines.append(f"| ... {more} more | |")
        else:
            lines.append(empty)
        if heading == "Rejected":
            lines += ["", "## Remaining", ""]
            if result.remaining:
                lines += ["| Jump | Function | Binary Ninja's bound | Suggested idiom (unconfirmed) | Notes |",
                          "|---|---|---|---|---|"]
                rows, more = _cap(result.remaining)
                for row in rows:
                    suggestion = f"`{row.suggestion}`" if row.suggestion else "none"
                    notes = "; ".join(_remaining_notes(row, result.lookup_limit)) or ""
                    lines.append(f"| `{row.site.source:#x}` | `{row.site.function_start:#x}` | "
                                 f"{md_escape(_extent_text(row.extent))} | {suggestion} | {md_escape(notes)} |")
                if more:
                    lines.append(f"| ... {more} more | | | | |")
                lines += ["", "Use Specify Switch Idiom on a remaining jump to describe its table; the dialog is "
                              "pre-filled with the bound and the suggestion."]
            else:
                lines.append("Binary Ninja resolved every indirect jump.")
    return "\n".join(lines) + "\n"


def plaintext_report(title: str, file_name: str, result: Triage, applied: Sequence[Tuple[str, str]] = ()) -> str:
    lines = [title, f"Jump tables of {plain(file_name, 256)}"]
    lines += [f"{name}: {count}" for name, count in _totals(result)]
    lines += _truncated_warning(result)
    lines += [f"Changed: {name}: {value}" for name, value in applied]
    rows, more = _cap(result.solved)
    lines += [f"Solved {row.site.source:#x} ({row.origin}, {row.targets} targets, {row.verdict}"
              f"{': ' + row.note if row.note else ''}): {row.idiom_text}" for row in rows]
    if more:
        lines.append(f"... {more} more solved")
    rows, more = _cap(result.repairable)
    lines += [f"Repairable {row.site.source:#x}: {row.known_count} of {row.extent_count} entries, "
              f"{len(row.extra_targets)} new targets" for row in rows]
    if more:
        lines.append(f"... {more} more repairable")
    details, hidden = _detail_rows(result)
    for row in details:
        targets, warnings, inside = _repair_details(row)
        lines.append(f"Repairable {row.site.source:#x} new targets: {targets}")
        lines += [f"Repairable {row.site.source:#x} warning: {plain(text, 256)}" for text in warnings]
        lines.append(f"Repairable {row.site.source:#x} data variables inside the table: {inside}")
    if hidden:
        lines.append(f"The new targets of {hidden} further repairable jumps are not spelled out here.")
    rows, more = _cap(result.rejected)
    lines += [f"Rejected {row.site.source:#x}: {row.reason}" for row in rows]
    if more:
        lines.append(f"... {more} more rejected")
    rows, more = _cap(result.remaining)
    for row in rows:
        notes = "; ".join(_remaining_notes(row, result.lookup_limit))
        lines.append(f"Remaining {row.site.source:#x}: bound {_extent_text(row.extent)}; suggestion "
                     f"{row.suggestion or 'none'}{'; ' + notes if notes else ''}")
    if more:
        lines.append(f"... {more} more remaining")
    rows, more = _cap(result.unchecked)
    lines += [f"Unchecked {row.site.source:#x}: {row.reason}" for row in rows]
    if more:
        lines.append(f"... {more} more unchecked")
    return "\n".join(lines) + "\n"
