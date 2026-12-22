"""Plugin registration (commands, settings), the background tasks and the scripting functions.

Every command does its reading in a cancellable background task, one per
view at a time (a refused command creates no task).  Specify Switch Idiom
finds the jump on the command's thread, reads the stored idiom, Binary
Ninja's bound and a suggested shape in a background task, asks for the idiom
on the main thread, and solves it in a second background task.  The
confirmation before an apply is asked on the main thread; every apply is one
undo step.
"""

from __future__ import annotations

import functools
import json
import threading
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import binaryninja as bn

from . import bn_adapter as adapter
from .core.errors import AnalysisCancelled, ParseError
from .core.idiom import FORM_FIELDS, check_idiom, fields_from_idiom, idiom_from_fields, parse_idiom
from .core.model import MAX_ENTRIES, Idiom, Solution, Triage
from .core.report import markdown_report, md_escape, plaintext_report, preview_markdown, preview_plaintext, \
    preview_summary
from .core.report import triage as build_triage

__all__ = ["MENU", "SETTINGS_GROUP", "IdiomFormTask", "Options", "RepairResult", "RepairTask", "ReportTask",
           "SolveResult", "SpecifyTask", "register", "repair", "solve", "triage"]

MENU = "Jump Table Solver"
SETTINGS_GROUP = "jumptable_solver"
#: Built-in settings the report points at (read only, never changed).
LOOKUP_SETTING = "analysis.limits.maxLookupTableSize"
DEFAULT_LOOKUP_LIMIT = 4095

_REGISTERED = False
_RUNNING: Set[object] = set()
_RUNNING_LOCK = threading.Lock()
_UI_ONLY = ["SettingsProjectScope", "SettingsResourceScope"]

SETTINGS: Tuple[Tuple[str, dict], ...] = (
    ("maxEntries", {
        "title": "Maximum entries per table",
        "type": "number",
        "default": 4096,
        "minValue": 1,
        "maxValue": MAX_ENTRIES,
        "description": "Largest table (entry count) an idiom or a repair may describe, 1 to 65536.",
    }),
    ("typeTables", {
        "title": "Type tables",
        "type": "boolean",
        "default": True,
        "description": "Define each solved table (and value table) as a typed, named array.",
    }),
    ("caseComments", {
        "title": "Comment case targets",
        "type": "boolean",
        "default": True,
        "description": "Comment every case target with its case values (lines start with [jumptable-solver]).",
    }),
    ("tagSites", {
        "title": "Tag solved jumps",
        "type": "boolean",
        "default": True,
        "description": "Add a 'Jump Table Solver' tag with the idiom to each solved jump.",
    }),
    ("allowPartial", {
        "title": "Apply valid targets only",
        "type": "boolean",
        "default": False,
        "description": ("Apply the targets that pass validation even when others fail; off refuses the whole "
                        "idiom when any target fails or any entry cannot be read."),
    }),
    ("confirmApply", {
        "title": "Preview before applying",
        "type": "boolean",
        "default": True,
        "description": "Show the preview and ask before changing the view (only with a UI).",
        "ignore": _UI_ONLY,
    }),
    ("showReport", {
        "title": "Show report",
        "type": "boolean",
        "default": True,
        "description": "Show a Markdown report after a command.",
        "ignore": _UI_ONLY,
    }),
)
_DEFAULTS = {name: props["default"] for name, props in SETTINGS}


def _key(name: str) -> str:
    return f"{SETTINGS_GROUP}.{name}"


def _register_settings() -> None:
    settings = bn.Settings()
    settings.register_group(SETTINGS_GROUP, MENU)
    for name, props in SETTINGS:
        if settings.register_setting(_key(name), json.dumps(props)) is False and not settings.contains(_key(name)):
            adapter.log("warn", f"setting {_key(name)} could not be registered; its default is used")


@dataclass(frozen=True)
class Options:
    max_entries: int = 4096
    type_tables: bool = True
    case_comments: bool = True
    tag_sites: bool = True
    allow_partial: bool = False
    confirm_apply: bool = True
    show_report: bool = True

    @classmethod
    def from_settings(cls, bv=None) -> "Options":
        settings = bn.Settings()

        def read(name: str) -> Any:
            default = _DEFAULTS[name]
            try:
                if not settings.contains(_key(name)):
                    return default
                if isinstance(default, bool):
                    return bool(settings.get_bool(_key(name), bv))
                return int(settings.get_integer(_key(name), bv))
            except Exception:  # API differences: fall back to the default
                return default

        entries = read("maxEntries")
        return cls(max_entries=min(max(int(entries), 1), MAX_ENTRIES), type_tables=read("typeTables"),
                   case_comments=read("caseComments"), tag_sites=read("tagSites"),
                   allow_partial=read("allowPartial"), confirm_apply=read("confirmApply"),
                   show_report=read("showReport"))

    def apply_options(self) -> adapter.ApplyOptions:
        return adapter.ApplyOptions(self.type_tables, self.case_comments, self.tag_sites)


def lookup_limit(bv=None) -> int:
    """Binary Ninja's own ``analysis.limits.maxLookupTableSize`` (only read, for the report's hints)."""
    try:
        settings = bn.Settings()
        if settings.contains(LOOKUP_SETTING):
            return int(settings.get_integer(LOOKUP_SETTING, bv))
    except Exception:
        pass
    return DEFAULT_LOOKUP_LIMIT


def _file_name(bv) -> str:
    raw = str(getattr(getattr(bv, "file", None), "filename", "") or "view")
    return raw.replace("\\", "/").rsplit("/", 1)[-1] or "view"


def _title(bv) -> str:
    return f"{MENU}: {_file_name(bv)}"


def _notify(text: str, *, level: str = "info") -> None:
    adapter.log(level, text)
    if adapter.ui_enabled():
        adapter.show_message(MENU, text, error=level == "error", warning=level == "warn")


def _view_key(bv) -> object:
    session = getattr(getattr(bv, "file", None), "session_id", None)
    return ("session", session) if isinstance(session, int) else ("object", id(bv))


def _release(key: object) -> None:
    with _RUNNING_LOCK:
        _RUNNING.discard(key)


def _start(task: "_Task", key: object) -> "_Task":
    """Start ``task`` holding the per-view guard ``key``; if it cannot start, release the guard and finish the task
    (a background task is listed in the status bar from its creation until it finishes)."""
    task.guard = key
    try:
        task.start()
    except Exception:
        task.guard = None
        _release(key)
        try:
            task.finish()
        except Exception:  # finishing is best effort; the start failure is what gets reported
            pass
        raise
    return task


def _launch(bv, factory: Callable[[], "_Task"]) -> Optional["_Task"]:
    """Create and start the task ``factory`` makes, unless another task of this plugin is running on ``bv``.

    The guard is checked before the task exists, so a refused command
    leaves nothing in the status bar.
    """
    key = _view_key(bv)
    with _RUNNING_LOCK:
        busy = key in _RUNNING
        if not busy:
            _RUNNING.add(key)
    if busy:
        _notify(f"{MENU} is already running on {_file_name(bv)}. Wait for it to finish (or cancel it in the status "
                "bar) and try again.", level="warn")
        return None
    try:
        task = factory()
    except Exception:
        _release(key)
        raise
    return _start(task, key)


def _applied_markdown(rows: List[Tuple[str, str]]) -> str:
    lines = ["", "## Changes to the view", "", "| Change | Count |", "|---|---|"]
    lines += [f"| {md_escape(name)} | {md_escape(value)} |" for name, value in rows]
    return "\n".join(lines) + "\n"


def _applied_plain(rows: List[Tuple[str, str]]) -> str:
    return "".join(f"{name}: {value}\n" for name, value in rows)


# --------------------------------------------------------------------------- background tasks


class _Task(bn.BackgroundTaskThread):
    """A cancellable background task that reports failures and releases the per-view guard."""

    def __init__(self, bv, label: str, options: Optional[Options] = None) -> None:
        super().__init__(f"{MENU}: {label}", True)
        self.bv = bv
        self.options = options or Options.from_settings(bv)
        self.guard: Optional[object] = None
        self.handed_over = False
        self.completed = False
        self.summary: Optional[adapter.ApplySummary] = None

    def _progress(self, text: str) -> None:
        self.progress = f"{MENU}: {text}"

    def _cancelled(self) -> bool:
        return bool(self.cancelled)

    def run(self) -> None:
        try:
            self._run()
        except AnalysisCancelled:
            adapter.log("warn", "cancelled; nothing was changed")
        except Exception:
            adapter.log("error", f"{type(self).__name__} failed:\n{traceback.format_exc()}")
            if adapter.ui_enabled():
                adapter.show_message(MENU, "The command failed; the details are in the log.", error=True)
        finally:
            if self.guard is not None and not self.handed_over:
                _release(self.guard)

    def _run(self) -> None:  # pragma: no cover - overridden
        raise NotImplementedError

    def _confirm(self, title: str, markdown: str, plaintext: str, question: str) -> bool:
        """Preview and ask on the main thread (only with a UI and confirmApply); headless runs apply directly."""
        if not (self.options.confirm_apply and adapter.ui_enabled()):
            return True
        adapter.show_report(self.bv, title, markdown, plaintext)
        answers: List[Any] = []

        def ask() -> None:
            answers.append(bn.show_message_box(MENU, question, bn.MessageBoxButtonSet.YesNoButtonSet,
                                               bn.MessageBoxIcon.QuestionIcon))

        bn.execute_on_main_thread_and_wait(ask)
        return bool(answers) and answers[0] == bn.MessageBoxButtonResult.YesButton

    def _cancelled_while_asking(self, what: str) -> bool:
        """Whether Cancel was pressed in the status bar while the question was open (then nothing is applied)."""
        if not self.cancelled:
            return False
        _notify(f"{what} not applied: the command was cancelled while the question was open; nothing was changed.",
                level="warn")
        return True


class SpecifyTask(_Task):
    """Decode, validate, preview and apply one idiom at one jump."""

    def __init__(self, bv, ctx: adapter.SiteContext, idiom: Idiom, options: Optional[Options] = None) -> None:
        super().__init__(bv, "solving the jump table", options)
        self.ctx = ctx
        self.idiom = idiom
        self.solution: Optional[Solution] = None

    def _run(self) -> None:
        ctx = self.ctx
        self._progress(f"decoding the table of the jump at {ctx.site.source:#x}")
        solution = adapter.solve(self.bv, ctx, self.idiom, max_entries=self.options.max_entries,
                                 allow_partial=self.options.allow_partial, cancelled=self._cancelled)
        self.solution = solution
        current = adapter.code_addresses(ctx, adapter.current_raw(ctx))
        desired = adapter.code_addresses(ctx, adapter.desired_raw(ctx, solution.apply_targets))
        title = f"{MENU}: jump at {ctx.site.source:#x}"
        markdown = preview_markdown(title, solution, current=current, desired=desired)
        plaintext = preview_plaintext(title, solution, current=current, desired=desired)
        if solution.blocked:
            if self.options.show_report:
                adapter.show_report(self.bv, title, markdown, plaintext)
            _notify(f"Nothing was changed: {solution.blocked}", level="warn")
            self.completed = True
            return
        if not self._confirm(title, markdown, plaintext, preview_summary(solution, current, desired)):
            adapter.log("info", f"the idiom for {ctx.site.source:#x} was not applied")
            self.completed = True
            return
        if self._cancelled_while_asking(f"The idiom for the jump at {ctx.site.source:#x} was"):
            return
        self.summary = adapter.apply_items(self.bv, [adapter.item_from_solution(ctx, solution)],
                                           self.options.apply_options(), progress=self._progress,
                                           cancelled=self._cancelled)
        if self.summary.cancelled:
            return
        rows = self.summary.rows()
        if self.options.show_report:
            adapter.show_report(self.bv, title, markdown + _applied_markdown(rows), plaintext + _applied_plain(rows))
        adapter.log("info", f"{ctx.site.source:#x}: {len(desired)} targets applied "
                            f"({self.summary.unchanged} jumps already up to date)")
        self.completed = True


class ScanTask(_Task):
    """Scan the view; :class:`RepairTask` and :class:`ReportTask` decide what to do with the result."""

    unresolved = True

    def __init__(self, bv, label: str, options: Optional[Options] = None) -> None:
        super().__init__(bv, label, options)
        self.triage: Optional[Triage] = None
        self.scan: Optional[adapter.Scan] = None

    def _scan(self) -> Triage:
        limit = lookup_limit(self.bv)
        self.scan = adapter.scan(self.bv, max_entries=self.options.max_entries, lookup_limit=limit,
                                 unresolved=self.unresolved, allow_partial=self.options.allow_partial,
                                 progress=self._progress, cancelled=self._cancelled)
        self.triage = build_triage(self.scan.solved, [f for f, _ctx in self.scan.findings], self.scan.remaining,
                                   lookup_limit=limit, ignored_state=self.scan.ignored,
                                   sites_truncated=self.scan.truncated)
        return self.triage

    def _report(self, result: Triage, applied: List[Tuple[str, str]] = (), force: bool = False) -> None:
        if not (force or self.options.show_report):
            return
        title = _title(self.bv)
        name = _file_name(self.bv)
        adapter.show_report(self.bv, title, markdown_report(title, name, result, applied),
                            plaintext_report(title, name, result, applied))


class ReportTask(ScanTask):
    """Triage every jump without changing the view."""

    def __init__(self, bv, options: Optional[Options] = None) -> None:
        super().__init__(bv, "checking jump tables", options)

    def _run(self) -> None:
        result = self._scan()
        self._report(result, force=True)
        adapter.log("info", f"{_file_name(self.bv)}: {len(result.solved)} solved, {len(result.repairable)} "
                            f"repairable, {len(result.rejected)} rejected, {len(result.remaining)} remaining")
        self.completed = True


class RepairTask(ScanTask):
    """Extend every table Binary Ninja cut short, after one preview and confirmation (one undo step)."""

    unresolved = False

    def __init__(self, bv, options: Optional[Options] = None) -> None:
        super().__init__(bv, "repairing jump tables", options)

    def _run(self) -> None:
        result = self._scan()
        assert self.scan is not None
        repairable = [(f, ctx) for f, ctx in self.scan.findings if f.status == "repairable"]
        if not repairable:
            _notify(f"No jump table of {_file_name(self.bv)} was found cut short; nothing was changed.")
            self._report(result)
            self.completed = True
            return
        title = _title(self.bv)
        name = _file_name(self.bv)
        new = sum(len(f.extra_targets) for f, _ctx in repairable)
        question = (f"Extend {len(repairable)} jump tables with {new} new targets? The repair is experimental: "
                    "check the new targets listed in the report. Binary Ninja's own targets are kept, and the changes "
                    "are one undo step (automatic data variables removed inside the tables stay removed).")
        if not self._confirm(title, markdown_report(title, name, result), plaintext_report(title, name, result),
                             question):
            adapter.log("info", "the repairs were not applied")
            self.completed = True
            return
        if self._cancelled_while_asking("The repairs were"):
            return
        items = []
        for finding, ctx in repairable:
            self._progress(f"reading the table of {ctx.site.source:#x}")
            items.append(adapter.item_from_finding(self.bv, ctx, finding, self._cancelled))
        self.summary = adapter.apply_items(self.bv, items, self.options.apply_options(), progress=self._progress,
                                           cancelled=self._cancelled)
        if self.summary.cancelled:
            return
        self._report(result, self.summary.rows())
        adapter.log("info", f"{_file_name(self.bv)}: {self.summary.jumps} jump tables extended")
        self.completed = True


# --------------------------------------------------------------------------- commands


def _safe(action: Callable) -> Callable:
    @functools.wraps(action)
    def wrapper(*args):
        try:
            return action(*args)
        except Exception as exc:
            adapter.log("error", f"{action.__name__} failed: {exc}\n{traceback.format_exc()}")
            if adapter.ui_enabled():
                adapter.show_message(MENU, str(exc), error=True)
            return None
    return wrapper


def _safe_check(check: Callable) -> Callable:
    @functools.wraps(check)
    def wrapper(*args) -> bool:
        try:
            return bool(check(*args))
        except Exception:
            return False
    return wrapper


#: The dialog's optional text field: a one-line idiom text (as the report suggests) used instead of the fields.
TEXT_PROMPT = "Idiom text (overrides the fields when not empty)"
_TEXT_KEY = "_text"
#: How often the dialog is shown again after an answer that is not a valid idiom.
MAX_FORM_ATTEMPTS = 16


def _form(bv, ctx: adapter.SiteContext, values: Dict[str, Any], note: str,
          text: str = "") -> Tuple[list, Dict[str, Any]]:
    fields: list = [bn.LabelField(f"Jump at {ctx.site.source:#x} ({ctx.info.name}). {note}")]
    by_key: Dict[str, Any] = {}
    text_item = bn.TextLineField(TEXT_PROMPT, text)
    fields.append(text_item)
    by_key[_TEXT_KEY] = text_item
    for spec in FORM_FIELDS:
        default = values[spec.key]
        if spec.kind == "address":
            item = bn.AddressField(spec.prompt, bv, ctx.site.source, int(default))
        elif spec.kind == "integer":
            item = bn.IntegerField(spec.prompt, int(default))
        elif spec.kind == "choice":
            item = bn.ChoiceField(spec.prompt, list(spec.choices), int(default))
        else:
            item = bn.CheckboxField(spec.prompt, bool(default))
        fields.append(item)
        by_key[spec.key] = item
    return fields, by_key


class IdiomFormTask(_Task):
    """Read what pre-fills the Specify Switch Idiom dialog in the background (the stored idiom, Binary Ninja's
    bound and a suggested shape), then ask for the idiom on the main thread and start the :class:`SpecifyTask`
    that solves it; the per-view guard passes from one task to the next."""

    def __init__(self, bv, ref: adapter.SiteRef, options: Optional[Options] = None) -> None:
        super().__init__(bv, "reading the jump", options)
        self.ref = ref
        self.ctx: Optional[adapter.SiteContext] = None
        self.specify: Optional[SpecifyTask] = None

    def _run(self) -> None:
        self._progress(f"reading the jump at {self.ref.source:#x}")
        state = adapter.load_state(self.bv, cancelled=self._cancelled)
        ctx = adapter.prepare(self.bv, self.ref, state=state, cancelled=self._cancelled)
        self.ctx = ctx
        idiom, defaults, note = adapter.form_defaults(self.bv, ctx, self.options.max_entries,
                                                      cancelled=self._cancelled)
        if self.cancelled:
            raise AnalysisCancelled("cancelled before the dialog")
        self.completed = True
        self.finish()  # leave the status bar before the dialog
        step = functools.partial(self._ask, self.guard, ctx, idiom, defaults, note)
        self.handed_over = True  # from here the dialog step owns the guard
        if adapter.ui_enabled():
            try:
                bn.execute_on_main_thread(step)
            except Exception:
                self.handed_over = False  # the step will not run: run() releases the guard
                raise
        else:
            step()

    def _ask(self, guard: object, ctx: adapter.SiteContext, idiom: Optional[Idiom], defaults: Dict[str, Any],
             note: str) -> None:
        """The dialog (main thread with a UI); starts the SpecifyTask, which takes over ``guard``."""
        try:
            chosen = _ask_idiom(self.bv, ctx, idiom, defaults, note, self.options)
            if chosen is not None:
                task = SpecifyTask(self.bv, ctx, chosen, self.options)
                self.specify = task
                _start(task, guard)
                guard = None
        except Exception as exc:
            adapter.log("error", f"Specify Switch Idiom failed: {exc}\n{traceback.format_exc()}")
            if adapter.ui_enabled():
                adapter.show_message(MENU, str(exc), error=True)
        finally:
            if guard is not None:
                _release(guard)


def _idiom_from_answers(ctx: adapter.SiteContext, answers: Dict[str, Any], text: str, options: Options) -> Idiom:
    """The idiom of one dialog answer: the idiom text when it is not empty, else the fields (raises ParseError)."""
    if text.strip():
        return check_idiom(parse_idiom(text, source=ctx.site.source, arch=ctx.info), ctx.info, options.max_entries)
    return idiom_from_fields(answers, ctx.info, options.max_entries)


def _ask_idiom(bv, ctx: adapter.SiteContext, idiom: Optional[Idiom], defaults: Dict[str, Any], note: str,
               options: Options) -> Optional[Idiom]:
    """Show the dialog and return the idiom it describes (``None``: cancelled).

    An answer that is not a valid idiom is reported and the dialog is shown
    again, filled with that answer, at most :data:`MAX_FORM_ATTEMPTS` times.
    """
    values = fields_from_idiom(idiom, defaults)
    text = ""
    shown = note
    for _attempt in range(MAX_FORM_ATTEMPTS):
        fields, by_key = _form(bv, ctx, values, shown, text)
        if not bn.get_form_input(fields, f"{MENU}: jump at {ctx.site.source:#x}"):
            return None
        raw_text = getattr(by_key.pop(_TEXT_KEY), "result", None)
        text = raw_text if isinstance(raw_text, str) else ""
        answers = {key: getattr(item, "result", None) for key, item in by_key.items()}
        values = {key: values[key] if answers.get(key) is None else answers[key] for key in values}
        try:
            return _idiom_from_answers(ctx, answers, text, options)
        except ParseError as exc:
            problem = f"The switch idiom is not valid ({exc.field or 'idiom'}): {exc.message}"
            _notify(f"{problem}; nothing was changed. Correct it in the dialog, or cancel it.", level="error")
            shown = f"{note} {problem}."
    return None


def specify_idiom(bv, address) -> Optional[SpecifyTask]:
    """Command: describe the table of the jump at (or in the block of) ``address`` and apply its targets.

    Returns the :class:`SpecifyTask` when it has started by the time this
    returns (always when tasks run synchronously), else ``None``.
    """
    if bv is None or address is None:
        raise ValueError("Specify Switch Idiom needs a view and an address")
    address = int(address)
    ref = adapter.find_site(bv, address)
    if ref is None:
        _notify(f"No indirect jump was found at {address:#x} or in its basic block; nothing was changed. Place the "
                "cursor on the jump (or in its block) inside a function.", level="warn")
        return None
    options = Options.from_settings(bv)
    form = _launch(bv, lambda: IdiomFormTask(bv, ref, options))
    return form.specify if isinstance(form, IdiomFormTask) else None


def repair_command(bv) -> Optional[RepairTask]:
    """Command: extend the tables Binary Ninja cut short at an intruding data variable."""
    return _launch(bv, lambda: RepairTask(bv))  # type: ignore[return-value]


def report_command(bv) -> Optional[ReportTask]:
    """Command: list solved, repairable, rejected and remaining jumps without changing the view."""
    return _launch(bv, lambda: ReportTask(bv))  # type: ignore[return-value]


def _has_view(bv) -> bool:
    return bv is not None


def _has_address(bv, address) -> bool:
    return bv is not None and address is not None


COMMANDS = (
    ("register_for_address", "Specify Switch Idiom...",
     "Describe the jump table of this indirect jump as a switch idiom and apply its targets", specify_idiom,
     _has_address),
    ("register", "Repair Truncated Tables...",
     "Extend the jump tables Binary Ninja cut short at a data variable inside them", repair_command, _has_view),
    ("register", "Show Report (No Changes)",
     "List solved, repairable, rejected and remaining jump tables without changing the view", report_command,
     _has_view),
)


def register() -> None:
    """Register settings and commands once; later calls do nothing."""
    global _REGISTERED
    if _REGISTERED:
        return
    _REGISTERED = True
    try:
        _register_settings()
    except Exception as exc:  # the commands work with the defaults; do not lose them over a settings problem
        adapter.log("warn", f"the settings could not be registered ({exc}); their defaults are used")
    for method, name, description, action, check in COMMANDS:
        getattr(bn.PluginCommand, method)(f"{MENU}\\{name}", description, _safe(action), _safe_check(check))


# --------------------------------------------------------------------------- scripting (synchronous, for the console)


@dataclass
class SolveResult:
    """What :func:`solve` did: the decoded solution, whether it was applied, and the preview."""

    solution: Solution
    applied: bool
    summary: Optional[adapter.ApplySummary]
    markdown: str

    @property
    def targets(self) -> Tuple[int, ...]:
        return self.solution.apply_targets


@dataclass
class RepairResult:
    triage: Triage
    applied: bool
    summary: Optional[adapter.ApplySummary] = None
    repaired: List[int] = field(default_factory=list)


def solve(bv, address: int, idiom_text: str, apply: bool = True) -> SolveResult:
    """Decode ``idiom_text`` at the jump at (or in the block of) ``address`` and, with ``apply``, apply it.

    Synchronous (no preview, no prompt); raises ``ValueError`` when there is
    no jump there and ``ParseError`` (a ``ValueError``) for an invalid idiom.
    A blocked solution (a target failed validation) is returned unapplied.
    """
    ref = adapter.find_site(bv, int(address))
    if ref is None:
        raise ValueError(f"no indirect jump at {int(address):#x} or in its basic block")
    options = Options.from_settings(bv)
    ctx = adapter.prepare(bv, ref, state=adapter.load_state(bv))
    idiom = parse_idiom(idiom_text, source=ctx.site.source, arch=ctx.info)
    solution = adapter.solve(bv, ctx, idiom, max_entries=options.max_entries, allow_partial=options.allow_partial)
    current = adapter.code_addresses(ctx, adapter.current_raw(ctx))
    desired = adapter.code_addresses(ctx, adapter.desired_raw(ctx, solution.apply_targets))
    markdown = preview_markdown(f"{MENU}: jump at {ctx.site.source:#x}", solution, current=current, desired=desired)
    summary = None
    if apply and not solution.blocked:
        summary = adapter.apply_items(bv, [adapter.item_from_solution(ctx, solution)], options.apply_options())
    return SolveResult(solution, summary is not None and not summary.cancelled, summary, markdown)


def triage(bv) -> Triage:
    """Scan the view and return the triage the Show Report command shows (synchronous, no changes)."""
    options = Options.from_settings(bv)
    limit = lookup_limit(bv)
    scanned = adapter.scan(bv, max_entries=options.max_entries, lookup_limit=limit,
                           allow_partial=options.allow_partial)
    return build_triage(scanned.solved, [f for f, _ctx in scanned.findings], scanned.remaining, lookup_limit=limit,
                        ignored_state=scanned.ignored, sites_truncated=scanned.truncated)


def repair(bv, apply: bool = True) -> RepairResult:
    """Find the tables Binary Ninja cut short and, with ``apply``, extend them all in one undo step."""
    options = Options.from_settings(bv)
    limit = lookup_limit(bv)
    scanned = adapter.scan(bv, max_entries=options.max_entries, lookup_limit=limit, unresolved=False,
                           allow_partial=options.allow_partial)
    result = build_triage(scanned.solved, [f for f, _ctx in scanned.findings], scanned.remaining, lookup_limit=limit,
                          ignored_state=scanned.ignored, sites_truncated=scanned.truncated)
    repairable = [(f, ctx) for f, ctx in scanned.findings if f.status == "repairable"]
    if not apply or not repairable:
        return RepairResult(result, False)
    items = [adapter.item_from_finding(bv, ctx, f) for f, ctx in repairable]
    summary = adapter.apply_items(bv, items, options.apply_options())
    return RepairResult(result, not summary.cancelled, summary, [f.site.source for f, _ctx in repairable])
