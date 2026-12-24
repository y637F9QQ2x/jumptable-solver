from __future__ import annotations

import binaryninja as bn
import pytest

from jumptable_solver import plugin
from jumptable_solver.core.errors import ParseError
from jumptable_solver.core.idiom import fields_from_idiom, parse_idiom

from tables import FIXTURES, fixture_view, pic_view, tbb_view

PIC_IDIOM = "table=0x402000 count=8 size=4 signed kind=relative base=table shift=0 first=0 default=0x401400"


@pytest.fixture(autouse=True)
def _settings():
    plugin._register_settings()
    plugin._RUNNING.clear()
    yield
    plugin._RUNNING.clear()


def set_setting(name, value):
    if isinstance(value, bool):
        bn.Settings().set_bool(plugin._key(name), value)
    else:
        bn.Settings().set_integer(plugin._key(name), value)


def form_answer(**changes):
    """A get_form_input answer: prompt -> value for the fields named by their FORM_FIELDS key."""
    prompts = {spec.key: spec.prompt for spec in plugin.FORM_FIELDS}
    return {prompts[key]: value for key, value in changes.items()}


# --------------------------------------------------------------------------- settings


def test_options_from_settings_and_fallbacks(monkeypatch):
    assert plugin.Options.from_settings() == plugin.Options()
    set_setting("maxEntries", 100)
    set_setting("allowPartial", True)
    set_setting("tagSites", False)
    options = plugin.Options.from_settings()
    assert options.max_entries == 100 and options.allow_partial and not options.tag_sites
    assert options.apply_options() == plugin.adapter.ApplyOptions(True, True, False)
    set_setting("maxEntries", 10 ** 9)
    assert plugin.Options.from_settings().max_entries == 65536
    set_setting("maxEntries", -5)
    assert plugin.Options.from_settings().max_entries == 1
    bn.Settings.reset()
    assert plugin.Options.from_settings() == plugin.Options()
    plugin._register_settings()
    monkeypatch.setattr(bn.Settings, "get_bool", lambda self, key, resource=None: 1 / 0)
    monkeypatch.setattr(bn.Settings, "get_integer", lambda self, key, resource=None: 1 / 0)
    assert plugin.Options.from_settings() == plugin.Options()


def test_settings_schema():
    keys = bn.Settings().keys()
    assert keys == sorted(f"jumptable_solver.{name}" for name, _props in plugin.SETTINGS)
    schema = dict(plugin.SETTINGS)
    assert schema["maxEntries"]["minValue"] == 1 and schema["maxEntries"]["maxValue"] == 65536
    assert schema["confirmApply"]["ignore"] == ["SettingsProjectScope", "SettingsResourceScope"]
    assert bn.Settings._groups["jumptable_solver"] == "Jump Table Solver"


def test_settings_registration_failure_is_logged(monkeypatch):
    bn.Settings.reset()
    monkeypatch.setattr(bn.Settings, "register_setting", lambda self, key, properties: False)
    plugin._register_settings()
    assert sum("could not be registered" in t for _l, t, _g in bn.LOG) == len(plugin.SETTINGS)


def test_register_survives_a_settings_failure(monkeypatch):
    monkeypatch.setattr(plugin, "_REGISTERED", False)
    monkeypatch.setattr(plugin, "_register_settings", lambda: 1 / 0)
    plugin.register()
    assert len(bn.PluginCommand.registered) == len(plugin.COMMANDS)
    assert any("defaults are used" in t for _l, t, _g in bn.LOG)


def test_lookup_limit_reads_the_built_in_setting(monkeypatch):
    assert plugin.lookup_limit() == 4095
    bn.Settings().register_group("analysis", "Analysis")
    bn.Settings().register_setting("analysis.limits.maxLookupTableSize",
                                   '{"title": "Max Lookup Table Size", "type": "number", "default": 9000, '
                                   '"description": "x"}')
    assert plugin.lookup_limit() == 9000
    monkeypatch.setattr(bn.Settings, "get_integer", lambda self, key, resource=None: 1 / 0)
    assert plugin.lookup_limit() == 4095


# --------------------------------------------------------------------------- Specify Switch Idiom...


def test_specify_prefills_the_suggestion_and_applies_headless():
    fixture = pic_view()
    bn.queue_response("get_form_input", form_answer(default=0x401400))
    task = plugin.specify_idiom(fixture.view, 0x401044)
    assert task.completed and task.summary.jumps == 1 and task.solution.blocked is None
    (_function, (title, fields)) = bn.PROMPTS[0]
    assert title == "Jump Table Solver: jump at 0x401050"
    label = fields[0]
    assert "Jump at 0x401050 (x86_64)" in label.text and "guess" in label.text
    by_prompt = {f.prompt: f for f in fields[1:]}
    assert by_prompt["Table address"].default == 0x402000 and by_prompt["Entry count"].default == 8
    assert by_prompt["Signed entries"].default is True and by_prompt["Table address"].view is fixture.view
    assert [b.dest_addr for b in fixture.function.branches[("x86_64", 0x401050)]][-1] == 0x401400
    _view, report_title, markdown, _plain = bn.REPORTS[-1]
    assert report_title == "Jump Table Solver: jump at 0x401050" and "## Changes to the view" in markdown
    assert bn.MESSAGES == []  # headless: no confirmation


def test_specify_asks_on_the_main_thread_with_a_ui():
    bn.STATE["ui"] = True
    fixture = pic_view()
    bn.queue_response("get_form_input", form_answer())
    bn.queue_response("show_message_box", bn.MessageBoxButtonResult.NoButton)
    task = plugin.specify_idiom(fixture.view, 0x401050)
    assert task.completed and task.summary is None and fixture.function.branches == {}
    assert bn.STATE["main_thread_calls"] == 1 and bn.MESSAGES[0][2] == bn.MessageBoxButtonSet.YesNoButtonSet
    assert bn.MESSAGES[0][1].startswith("Apply 8 targets to the jump at 0x401050")
    assert "## Cases" in bn.REPORTS[0][2]  # the preview was shown first
    bn.queue_response("get_form_input", form_answer())
    bn.queue_response("show_message_box", bn.MessageBoxButtonResult.YesButton)
    task = plugin.specify_idiom(fixture.view, 0x401050)
    assert task.summary.jumps == 1 and fixture.function.branches


def test_specify_without_confirmation_or_report():
    bn.STATE["ui"] = True
    set_setting("confirmApply", False)
    set_setting("showReport", False)
    fixture = pic_view()
    bn.queue_response("get_form_input", form_answer())
    task = plugin.specify_idiom(fixture.view, 0x401050)
    assert task.summary.jumps == 1 and bn.MESSAGES == [] and bn.REPORTS == []


def test_specify_cancelled_form_changes_nothing():
    fixture = pic_view()
    assert plugin.specify_idiom(fixture.view, 0x401050) is None
    assert fixture.function.branches == {} and fixture.view.mutations == []


def test_specify_refuses_an_invalid_idiom():
    bn.STATE["ui"] = True
    fixture = pic_view()
    bn.queue_response("get_form_input", form_answer(count=0))
    assert plugin.specify_idiom(fixture.view, 0x401050) is None
    assert "The switch idiom is not valid (count)" in bn.MESSAGES[-1][1]
    set_setting("maxEntries", 4)
    bn.queue_response("get_form_input", form_answer())
    assert plugin.specify_idiom(fixture.view, 0x401050) is None
    assert "limit of 4 entries" in bn.MESSAGES[-1][1]


def test_specify_reports_a_blocked_idiom():
    fixture = pic_view()
    bn.queue_response("get_form_input", form_answer(signed=False))
    task = plugin.specify_idiom(fixture.view, 0x401050)
    assert task.completed and task.summary is None and task.solution.blocked
    assert fixture.function.branches == {} and "**Not applied:**" in bn.REPORTS[-1][2]
    assert any("Nothing was changed" in t for _l, t, _g in bn.LOG)
    set_setting("showReport", False)
    bn.REPORTS.clear()
    bn.queue_response("get_form_input", form_answer(signed=False))
    plugin.specify_idiom(fixture.view, 0x401050)
    assert bn.REPORTS == []


def test_specify_with_allow_partial_applies_the_valid_targets():
    set_setting("allowPartial", True)
    fixture = pic_view()
    bn.queue_response("get_form_input", form_answer(default=0x500000))  # unmapped default
    task = plugin.specify_idiom(fixture.view, 0x401050)
    assert task.summary.jumps == 1 and 0x500000 not in [b.dest_addr for b in
                                                        fixture.function.branches[("x86_64", 0x401050)]]


def test_specify_on_a_tbb_jump_uses_the_stored_idiom_next_time():
    fixture = tbb_view()
    choices = {spec.key: spec.choices for spec in plugin.FORM_FIELDS}
    bn.queue_response("get_form_input", form_answer(table=0x8104, count=5, size=choices["size"].index("1"),
                                                    signed=False, kind=1, base=2, shift=1))
    task = plugin.specify_idiom(fixture.view, 0x80F4)
    assert task.summary.jumps == 1
    branches = fixture.function.branches[("thumb2", 0x8100)]
    assert [b.dest_addr for b in branches] == [0x810A, 0x8110, 0x8120, 0x8130]
    bn.queue_response("get_form_input", None)
    plugin.specify_idiom(fixture.view, 0x8100)
    label = bn.PROMPTS[-1][1][1][0]
    assert "applied to this jump earlier" in label.text


def test_specify_needs_a_jump():
    fixture = pic_view()
    assert plugin.specify_idiom(fixture.view, 0x402000) is None
    assert any("No indirect jump was found at 0x402000" in t for _l, t, _g in bn.LOG)
    with pytest.raises(ValueError):
        plugin.specify_idiom(None, 0x10)


def test_cancelling_the_specify_task_changes_nothing(monkeypatch):
    fixture = pic_view()
    bn.queue_response("get_form_input", form_answer())
    monkeypatch.setattr(plugin.SpecifyTask, "_cancelled", lambda self: True)
    task = plugin.specify_idiom(fixture.view, 0x401050)
    assert not task.completed and fixture.function.branches == {}
    assert any("cancelled" in t for _l, t, _g in bn.LOG)


def test_cancelling_during_apply_returns_quietly(monkeypatch):
    fixture = pic_view()
    bn.queue_response("get_form_input", form_answer())
    calls = []

    def cancelled(self):
        calls.append(1)
        return len(calls) > 3

    monkeypatch.setattr(plugin.SpecifyTask, "_cancelled", cancelled)
    task = plugin.specify_idiom(fixture.view, 0x401050)
    assert task.summary.cancelled and not task.completed and fixture.function.branches == {}


# --------------------------------------------------------------------------- Repair / Show Report


def test_repair_extends_the_8672_table():
    fixture = pic_view(resolved=True, known=5, intruder=True, count=12)
    task = plugin.repair_command(fixture.view)
    assert task.completed and task.summary.jumps == 1 and task.summary.intruders_removed == 1
    targets = [b.dest_addr for b in fixture.function.branches[("x86_64", 0x401050)]]
    assert len(targets) == 12
    _view, title, markdown, _plain = bn.REPORTS[-1]
    assert title == "Jump Table Solver: pic.bin" and "| Jumps written | 1 |" in markdown
    assert "| Repairable (cut short) | 1 |" in markdown


def test_repair_asks_first_with_a_ui():
    bn.STATE["ui"] = True
    fixture = pic_view(resolved=True, known=5, intruder=True, count=12)
    bn.queue_response("show_message_box", bn.MessageBoxButtonResult.NoButton)
    task = plugin.repair_command(fixture.view)
    assert task.completed and task.summary is None and fixture.view.data_vars
    assert bn.MESSAGES[-1][1].startswith("Extend 1 jump tables with 7 new targets?")


def test_repair_with_nothing_to_do():
    fixture = pic_view(resolved=True, count=8)
    task = plugin.repair_command(fixture.view)
    assert task.completed and task.summary is None
    assert any("was found cut short; nothing was changed" in t for _l, t, _g in bn.LOG)
    assert "| Complete | 1 |" in bn.REPORTS[-1][2]
    set_setting("showReport", False)
    bn.REPORTS.clear()
    plugin.repair_command(fixture.view)
    assert bn.REPORTS == []


def test_cancelling_the_repair_while_applying(monkeypatch):
    fixture = pic_view(resolved=True, known=5, intruder=True, count=12)
    calls = []

    def cancelled(self):
        calls.append(1)
        return len(calls) > 5

    monkeypatch.setattr(plugin.RepairTask, "_cancelled", cancelled)
    task = plugin.repair_command(fixture.view)
    assert not task.completed and fixture.view.get_data_var_at(0x402014) is not None


def test_show_report_changes_nothing_and_always_reports():
    set_setting("showReport", False)
    fixture = pic_view()
    task = plugin.report_command(fixture.view)
    assert task.completed and fixture.view.mutations == []
    markdown = bn.REPORTS[-1][2]
    assert "| Remaining unresolved | 1 |" in markdown and "count=8 size=4 signed" in markdown
    assert any("0 solved, 0 repairable, 0 rejected, 1 remaining" in t for _l, t, _g in bn.LOG)


def test_one_task_per_view():
    fixture = pic_view()
    plugin._RUNNING.add(plugin._view_key(fixture.view))
    assert plugin.report_command(fixture.view) is None
    assert any("already running" in t for _l, t, _g in bn.LOG)
    plugin._RUNNING.clear()
    assert plugin.report_command(fixture.view).completed and plugin._RUNNING == set()
    assert plugin._view_key(object())[0] == "object"


def test_a_task_that_cannot_start_releases_the_guard(monkeypatch):
    fixture = pic_view()
    monkeypatch.setattr(plugin.ReportTask, "start", lambda self: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        plugin.report_command(fixture.view)
    assert plugin._RUNNING == set()


def test_a_failing_task_is_logged_and_shown(monkeypatch):
    bn.STATE["ui"] = True
    fixture = pic_view()
    monkeypatch.setattr(plugin.adapter, "scan", lambda *a, **k: 1 / 0)
    task = plugin.report_command(fixture.view)
    assert not task.completed and any("ReportTask failed" in t for _l, t, _g in bn.LOG)
    assert bn.MESSAGES[-1][1] == "The command failed; the details are in the log." and plugin._RUNNING == set()


def test_the_wrappers():
    bn.STATE["ui"] = True

    def boom(bv):
        raise RuntimeError("kaput")

    assert plugin._safe(boom)(None) is None and bn.MESSAGES[-1][1] == "kaput"
    assert plugin._safe_check(boom)(None) is False
    assert plugin._safe_check(lambda bv: 1)(None) is True


def test_file_names_in_titles():
    view = bn.BinaryView(b"", filename="C:\\dir\\a.exe")
    assert plugin._file_name(view) == "a.exe" and plugin._title(view) == "Jump Table Solver: a.exe"
    assert plugin._file_name(object()) == "view"


# --------------------------------------------------------------------------- scripting


def test_scripting_solve():
    fixture = pic_view()
    preview = plugin.solve(fixture.view, 0x401050, PIC_IDIOM, apply=False)
    assert not preview.applied and preview.summary is None and len(preview.targets) == 9
    assert "## Cases" in preview.markdown and fixture.function.branches == {}
    result = plugin.solve(fixture.view, 0x401050, PIC_IDIOM)
    assert result.applied and result.summary.jumps == 1
    blocked = plugin.solve(fixture.view, 0x401050, PIC_IDIOM.replace("signed", "unsigned"))
    assert not blocked.applied and blocked.solution.blocked
    with pytest.raises(ParseError):
        plugin.solve(fixture.view, 0x401050, "table=0x402000")
    with pytest.raises(ValueError, match="no indirect jump"):
        plugin.solve(fixture.view, 0x402000, PIC_IDIOM)
    tbb = tbb_view()
    assert plugin.solve(tbb.view, 0x8100, "tbb count=5").applied


def test_scripting_triage_and_repair():
    fixture = pic_view(resolved=True, known=5, intruder=True, count=12)
    result = plugin.triage(fixture.view)
    assert len(result.repairable) == 1 and result.lookup_limit == 4095
    dry = plugin.repair(fixture.view, apply=False)
    assert not dry.applied and len(dry.triage.repairable) == 1 and fixture.view.get_data_var_at(0x402014)
    done = plugin.repair(fixture.view)
    assert done.applied and done.repaired == [0x401050] and done.summary.jumps == 1
    nothing = plugin.repair(fixture.view)
    assert not nothing.applied and nothing.triage.repairable == ()
    assert [row.verdict for row in plugin.triage(fixture.view).solved] == ["ok"]


def test_solved_jumps_are_checked_with_the_apply_valid_targets_only_setting():
    set_setting("allowPartial", True)
    fixture = pic_view()
    result = plugin.solve(fixture.view, 0x401050, PIC_IDIOM.replace("0x401400", "0x500000"))  # unmapped default
    assert result.applied and 0x500000 not in result.targets and len(result.targets) == 8
    assert [row.verdict for row in plugin.triage(fixture.view).solved] == ["ok"]
    assert [row.verdict for row in plugin.repair(fixture.view, apply=False).triage.solved] == ["ok"]
    task = plugin.report_command(fixture.view)
    assert [row.verdict for row in task.triage.solved] == ["ok"]
    assert "| `0x401050` | manual | 8 | ok |" in bn.REPORTS[-1][2]
    set_setting("allowPartial", False)
    (row,) = plugin.triage(fixture.view).solved
    assert row.verdict == "invalid" and "Apply valid targets only" in row.note


def test_stored_idioms_parse_back():
    fixture = pic_view()
    plugin.solve(fixture.view, 0x401050, PIC_IDIOM)
    (entry,) = plugin.adapter.load_state(fixture.view).values()
    assert entry.idiom == parse_idiom(PIC_IDIOM)


# --------------------------------------------------------------------------- tasks, cancellation and every table shape


@pytest.mark.parametrize("make", FIXTURES, ids=lambda f: f.__name__)
def test_every_table_shape_through_the_specify_command(make):
    fixture = make()
    built = fixture_view(fixture)
    values = fields_from_idiom(fixture.idiom)
    bn.queue_response("get_form_input", {spec.prompt: values[spec.key] for spec in plugin.FORM_FIELDS})
    task = plugin.specify_idiom(built.view, built.source)
    assert task is not None and task.completed and task.solution.blocked is None, task.solution.blocked
    assert [(c.value, c.target) for c in task.solution.resolution.cases] == list(fixture.expected)
    branches = built.function.branches[(built.arch.name, built.source)]
    assert {(b.dest_arch.name, b.dest_addr) for b in branches} == built.extra["expected"]
    assert task.summary.jumps == 1 and plugin._RUNNING == set() and bn.unfinished_tasks() == []


def test_the_dialog_is_shown_on_the_main_thread_after_the_reading_task():
    bn.STATE["ui"] = True
    set_setting("confirmApply", False)
    fixture = pic_view()
    bn.queue_response("get_form_input", form_answer())
    task = plugin.specify_idiom(fixture.view, 0x401050)
    assert task.summary.jumps == 1 and bn.STATE["main_thread_posts"] == 1
    reading, solving = bn.TASKS
    assert reading.finished and solving.finished and isinstance(reading, plugin.IdiomFormTask)
    assert reading.ctx is not None and reading.specify is task and plugin._RUNNING == set()


def test_a_refused_command_creates_no_task():
    fixture = pic_view()
    plugin._RUNNING.add(plugin._view_key(fixture.view))
    assert plugin.report_command(fixture.view) is None and plugin.repair_command(fixture.view) is None
    assert plugin.specify_idiom(fixture.view, 0x401050) is None
    assert bn.TASKS == [] and bn.PROMPTS == []


def test_a_task_that_cannot_start_is_finished(monkeypatch):
    fixture = pic_view()
    monkeypatch.setattr(plugin.RepairTask, "start", lambda self: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        plugin.repair_command(fixture.view)
    (task,) = bn.TASKS
    assert task.finished and bn.unfinished_tasks() == [] and plugin._RUNNING == set()
    monkeypatch.setattr(plugin.RepairTask, "finish", lambda self: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        plugin.repair_command(fixture.view)  # a failing finish does not hide the start failure
    assert plugin._RUNNING == set()
    monkeypatch.setattr(plugin, "ReportTask", lambda bv: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        plugin.report_command(fixture.view)
    assert plugin._RUNNING == set()


def test_cancel_pressed_while_the_question_is_open_applies_nothing(monkeypatch):
    bn.STATE["ui"] = True
    fixture = pic_view()
    bn.queue_response("get_form_input", form_answer())

    def answer_yes_after_cancel(title, text, buttons=None, icon=None):
        for task in bn.TASKS:
            task.cancel()  # Cancel in the status bar while the question is open
        return bn.MessageBoxButtonResult.YesButton

    monkeypatch.setattr(bn, "show_message_box", answer_yes_after_cancel)
    task = plugin.specify_idiom(fixture.view, 0x401050)
    assert task.summary is None and not task.completed and fixture.function.branches == {}
    assert any("not applied: the command was cancelled while the question was open" in t for _l, t, _g in bn.LOG)
    repair = pic_view(resolved=True, known=5, intruder=True, count=12)
    bn.LOG.clear()
    task = plugin.repair_command(repair.view)
    assert task.summary is None and repair.view.get_data_var_at(0x402014) is not None
    assert any("repairs were not applied" in t for _l, t, _g in bn.LOG)


def test_cancelling_while_the_dialog_is_prepared(monkeypatch):
    fixture = pic_view()
    monkeypatch.setattr(plugin.IdiomFormTask, "_cancelled", lambda self: True)
    assert plugin.specify_idiom(fixture.view, 0x401050) is None
    assert bn.PROMPTS == [] and plugin._RUNNING == set() and bn.unfinished_tasks() == []
    assert any("cancelled" in t for _l, t, _g in bn.LOG)
    monkeypatch.setattr(plugin.IdiomFormTask, "_cancelled", lambda self: False)
    monkeypatch.setattr(plugin.adapter, "form_defaults", lambda bv, ctx, entries, cancelled=None: (None, {}, ""))
    bn.TASKS.clear()

    def cancel_now(*args):
        bn.TASKS[0].cancel()  # pressed after the last poll, before the dialog
        return {}

    monkeypatch.setattr(plugin.adapter, "load_state", lambda bv, cancelled=None: cancel_now())
    assert plugin.specify_idiom(fixture.view, 0x401050) is None and bn.PROMPTS == []


def test_a_failing_dialog_step_releases_the_view(monkeypatch):
    bn.STATE["ui"] = True
    fixture = pic_view()
    monkeypatch.setattr(plugin, "_ask_idiom", lambda *args: 1 / 0)
    assert plugin.specify_idiom(fixture.view, 0x401050) is None
    assert plugin._RUNNING == set() and any("Specify Switch Idiom failed" in t for _l, t, _g in bn.LOG)
    assert bn.MESSAGES[-1][3] == bn.MessageBoxIcon.ErrorIcon
    monkeypatch.setattr(bn, "execute_on_main_thread", lambda func: 1 / 0)
    assert plugin.specify_idiom(fixture.view, 0x401050) is None and plugin._RUNNING == set()
    assert any("IdiomFormTask failed" in t for _l, t, _g in bn.LOG)


# --------------------------------------------------------------------------- dialog: idiom text and re-asking


def _form_prompts():
    return [args for function, args in bn.PROMPTS if function == "get_form_input"]


def test_an_invalid_answer_reopens_the_dialog_with_that_answer():
    bn.STATE["ui"] = True
    set_setting("confirmApply", False)
    fixture = pic_view()
    bn.queue_response("get_form_input", form_answer(count=0, default=0x401400))
    bn.queue_response("get_form_input", form_answer(count=8))
    task = plugin.specify_idiom(fixture.view, 0x401050)
    assert task is not None and task.completed and task.summary.jumps == 1
    assert "The switch idiom is not valid (count)" in bn.MESSAGES[0][1] and "Correct it in the dialog" in \
        bn.MESSAGES[0][1]
    first, second = _form_prompts()
    assert "not valid" not in first[1][0].text and "The switch idiom is not valid (count)" in second[1][0].text
    by_prompt = {f.prompt: f for f in second[1][1:]}
    assert by_prompt["Entry count"].default == 0 and by_prompt["Default target (0: none)"].default == 0x401400
    assert by_prompt[plugin.TEXT_PROMPT].default == ""
    assert 0x401400 in [b.dest_addr for b in fixture.function.branches[("x86_64", 0x401050)]]


def test_the_dialog_is_reopened_a_bounded_number_of_times():
    fixture = pic_view()
    for _ in range(plugin.MAX_FORM_ATTEMPTS + 3):
        bn.queue_response("get_form_input", form_answer(count=0))
    assert plugin.specify_idiom(fixture.view, 0x401050) is None
    assert len(_form_prompts()) == plugin.MAX_FORM_ATTEMPTS
    assert fixture.function.branches == {} and fixture.view.mutations == []
    assert plugin._RUNNING == set()


def test_the_idiom_text_field_overrides_the_fields():
    fixture = pic_view()
    text = "table=0x402000 count=8 size=4 signed kind=relative base=table default=0x401400"
    bn.queue_response("get_form_input", {plugin.TEXT_PROMPT: "  " + text + "  ", **form_answer(count=0)})
    task = plugin.specify_idiom(fixture.view, 0x401050)
    assert task.completed and task.summary.jumps == 1
    assert task.idiom == parse_idiom(text, source=0x401050)
    (_title, fields) = _form_prompts()[0]
    text_field = fields[1]
    assert isinstance(text_field, bn.TextLineField) and text_field.prompt == plugin.TEXT_PROMPT


def test_an_invalid_idiom_text_reopens_the_dialog_with_the_text():
    fixture = pic_view()
    bn.queue_response("get_form_input", {plugin.TEXT_PROMPT: "table=0x402000 count=0"})
    assert plugin.specify_idiom(fixture.view, 0x401050) is None  # the second dialog is cancelled
    assert any("The switch idiom is not valid (count)" in t for _l, t, _g in bn.LOG)
    first, second = _form_prompts()
    assert {f.prompt: f for f in second[1][1:]}[plugin.TEXT_PROMPT].default == "table=0x402000 count=0"
    set_setting("maxEntries", 4)
    bn.queue_response("get_form_input", {plugin.TEXT_PROMPT: PIC_IDIOM})
    assert plugin.specify_idiom(fixture.view, 0x401050) is None
    assert any("limit of 4 entries" in t for _l, t, _g in bn.LOG)
    assert fixture.function.branches == {}


def test_a_non_string_text_answer_counts_as_empty():
    fixture = pic_view()
    bn.queue_response("get_form_input", {plugin.TEXT_PROMPT: None})
    task = plugin.specify_idiom(fixture.view, 0x401050)
    assert task.completed and task.summary.jumps == 1  # the pre-filled suggestion was used


def test_a_scan_cut_at_the_site_cap_is_reported(monkeypatch):
    monkeypatch.setattr(plugin.adapter, "MAX_SITES", 1)
    fixture = pic_view(resolved=True, known=5, intruder=True, count=12)
    other = fixture.view.add_fake_function(0x401800, 0x401900)
    other.unresolved.append((fixture.arch, 0x401850))
    other.add_auto_branches(0x401860, [0x401880])  # a resolved jump past the cap, so Repair (resolved only) is cut too
    assert plugin.triage(fixture.view).sites_truncated is True
    assert plugin.repair(fixture.view, apply=False).triage.sites_truncated is True
    task = plugin.report_command(fixture.view)
    assert task.completed and task.triage.sites_truncated is True
    markdown = bn.REPORTS[-1][2]
    assert "| Repairable (cut short) (at least) | 1 |" in markdown and "the scan stopped after" in markdown
    monkeypatch.setattr(plugin.adapter, "MAX_SITES", 100000)
    assert plugin.triage(fixture.view).sites_truncated is False
