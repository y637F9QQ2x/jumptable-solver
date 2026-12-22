"""Keep the fake Binary Ninja API honest: compare it, and the plugin's calls, with the real Python API sources.

The real sources are only parsed (``ast``), never imported, so no Binary Ninja
core or license is needed.  The module is skipped when no installation is
found; set ``BN_PYTHON_API`` to the directory that contains ``binaryninja/``
to check a specific installation.
"""

from __future__ import annotations

import ast
import functools
import inspect
import os
from pathlib import Path

import binaryninja as fake
import pytest

PACKAGE = Path(__file__).resolve().parent.parent / "jumptable_solver"
SOURCES = (PACKAGE / "bn_adapter.py", PACKAGE / "plugin.py")


def _candidates():
    if os.environ.get("BN_PYTHON_API"):
        yield Path(os.environ["BN_PYTHON_API"])
    local = os.environ.get("LOCALAPPDATA")
    if local:
        yield Path(local) / "Programs" / "Vector35" / "BinaryNinja" / "python"
    for env in ("ProgramFiles", "ProgramFiles(x86)"):
        if os.environ.get(env):
            yield Path(os.environ[env]) / "Vector35" / "BinaryNinja" / "python"
    yield Path("/Applications/Binary Ninja.app/Contents/Resources/python")
    yield Path.home() / "binaryninja" / "python"
    yield Path("/opt/binaryninja/python")


API = next((p / "binaryninja" for p in _candidates() if (p / "binaryninja" / "binaryview.py").is_file()), None)
pytestmark = pytest.mark.skipif(API is None, reason="no Binary Ninja Python API sources found")

MODULE_FUNCTIONS = {
    "log.py": ["log_debug", "log_info", "log_warn", "log_error"],
    "interaction.py": ["show_message_box", "show_markdown_report", "get_form_input"],
    "mainthread.py": ["execute_on_main_thread_and_wait", "execute_on_main_thread"],
    "__init__.py": ["core_ui_enabled"],
}
CLASS_METHODS = {
    ("plugin.py", "PluginCommand"): ["register", "register_for_address"],
    ("settings.py", "Settings"): ["__init__", "register_group", "register_setting", "contains", "get_bool",
                                  "get_integer", "set_bool", "set_integer"],
    ("plugin.py", "BackgroundTask"): ["__init__", "finish", "cancel"],
    ("plugin.py", "BackgroundTaskThread"): ["__init__", "run", "start", "join"],
    ("binaryview.py", "BinaryView"): ["read", "get_functions_containing", "get_function_at", "get_data_var_at",
                                      "get_next_data_var_start_after", "define_user_data_var", "undefine_data_var",
                                      "get_data_refs_from", "is_offset_executable", "is_offset_writable_semantics",
                                      "is_offset_readable", "create_tag_type", "get_tag_type", "begin_undo_actions",
                                      "commit_undo_actions", "revert_undo_actions", "undoable_transaction",
                                      "store_metadata", "query_metadata", "update_analysis", "show_markdown_report",
                                      "get_symbol_at", "define_user_symbol", "define_auto_symbol", "get_comment_at",
                                      "set_comment_at", "get_segment_at", "get_basic_blocks_at", "get_functions_at",
                                      "get_code_refs", "is_offset_code_semantics", "get_instruction_length"],
    ("function.py", "Function"): ["set_user_indirect_branches", "get_indirect_branches_at", "add_tag",
                                  "remove_user_address_tags_of_type", "get_comment_at", "set_comment_at",
                                  "get_llil_at", "get_low_level_il_at", "get_low_level_ils_at", "get_basic_block_at"],
    ("basicblock.py", "BasicBlock"): ["get_instruction_containing_address"],
    ("architecture.py", "Architecture"): ["get_associated_arch_by_address"],
    ("mediumlevelil.py", "MediumLevelILFunction"): ["get_ssa_var_definition"],
    ("types.py", "Symbol"): ["__init__"],
    ("types.py", "Type"): ["array", "int", "pointer", "void"],
    ("interaction.py", "LabelField"): ["__init__"],
    ("interaction.py", "IntegerField"): ["__init__"],
    ("interaction.py", "AddressField"): ["__init__"],
    ("interaction.py", "ChoiceField"): ["__init__"],
    ("interaction.py", "CheckboxField"): ["__init__"],
    ("interaction.py", "TextLineField"): ["__init__"],
}
STATIC_METHODS = {
    ("variable.py", "PossibleValueSet"): ["undetermined", "constant", "constant_ptr", "signed_range_value",
                                          "unsigned_range_value", "in_set_of_values"],
}
CLASS_ATTRIBUTES = {
    ("binaryview.py", "BinaryView"): ["start", "end", "arch", "file", "segments", "functions", "address_size",
                                      "endianness", "session_data"],
    ("binaryview.py", "Segment"): ["start", "end", "readable", "writable", "executable"],
    ("binaryview.py", "TagType"): ["name", "icon"],
    ("function.py", "Function"): ["start", "arch", "view", "lowest_address", "highest_address", "indirect_branches",
                                  "unresolved_indirect_branches", "has_unresolved_indirect_branches", "auto",
                                  "needs_update"],
    ("basicblock.py", "BasicBlock"): ["start", "end", "arch", "function", "immediate_dominator"],
    ("filemetadata.py", "FileMetadata"): ["filename", "session_id"],
    ("binaryview.py", "CoreDataVariable"): ["type", "address", "auto_discovered"],
    ("types.py", "CoreSymbol"): ["name", "raw_name", "address", "auto"],
    ("types.py", "ArrayType"): ["count", "element_type"],
    ("types.py", "IntegerType"): ["signed"],
    ("plugin.py", "BackgroundTask"): ["progress", "cancelled"],
    ("variable.py", "PossibleValueSet"): ["type", "value", "ranges", "values"],
    ("mediumlevelil.py", "MediumLevelILInstruction"): ["ssa_form", "non_ssa_form", "possible_values", "operation",
                                                       "size", "function"],
    ("mediumlevelil.py", "MediumLevelILLoadSsa"): ["src"],
    ("mediumlevelil.py", "MediumLevelILVarSsa"): ["src"],
    ("mediumlevelil.py", "MediumLevelILSetVarSsa"): ["src", "dest"],
    ("mediumlevelil.py", "MediumLevelILJump"): ["dest"],
    ("mediumlevelil.py", "MediumLevelILJumpTo"): ["dest"],
    ("lowlevelil.py", "LowLevelILInstruction"): ["mlil", "operation"],
    ("architecture.py", "Architecture"): ["name", "address_size", "endianness", "instr_alignment"],
    ("variable.py", "CoreVariable"): ["identifier"],
}
ENUMS = ["Endianness", "MessageBoxButtonResult", "MessageBoxButtonSet", "MessageBoxIcon", "SegmentFlag",
         "SymbolType", "SettingsScope", "RegisterValueType", "LowLevelILOperation", "MediumLevelILOperation"]
DATACLASS_FIELDS = {
    ("variable.py", "IndirectBranchInfo"): ["source_arch", "source_addr", "dest_arch", "dest_addr", "auto_defined"],
    ("variable.py", "ValueRange"): ["start", "end", "step"],
    ("mediumlevelil.py", "SSAVariable"): ["var", "version"],
    ("binaryview.py", "ReferenceSource"): ["function", "arch", "address"],
}


@functools.lru_cache(maxsize=None)
def _tree(name):
    return ast.parse((API / name).read_text(encoding="utf-8"))


def _real_params(node):
    args = node.args
    names = [a.arg for a in args.posonlyargs + args.args]
    if names and names[0] in ("self", "cls"):
        names = names[1:]
    return names + [a.arg for a in args.kwonlyargs]


def _fake_params(func):
    params = list(inspect.signature(func).parameters.values())
    return [p.name for p in params if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]


def _class(tree, name):
    return next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)


def _members(cls_node):
    defined = {n.name for n in cls_node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    annotated = {n.target.id for n in cls_node.body if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)}
    assigned = {t.id for n in cls_node.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
    return defined | annotated | assigned


@pytest.mark.parametrize("module, name", [(m, n) for m, names in MODULE_FUNCTIONS.items() for n in names])
def test_module_functions(module, name):
    real = next(n for n in _tree(module).body if isinstance(n, ast.FunctionDef) and n.name == name)
    assert _fake_params(getattr(fake, name)) == _real_params(real)


@pytest.mark.parametrize("module, cls, name", [(m, c, n) for (m, c), names in CLASS_METHODS.items() for n in names])
def test_class_methods(module, cls, name):
    real = next(n for n in _class(_tree(module), cls).body if isinstance(n, ast.FunctionDef) and n.name == name)
    method = inspect.getattr_static(getattr(fake, cls), name)
    if isinstance(method, (classmethod, staticmethod)):
        method = method.__func__
    params = _fake_params(method)
    if params and params[0] in ("self", "cls"):
        params = params[1:]
    real_params = [p for p in _real_params(real) if p != "handle"]
    assert params[:len(real_params)] == real_params


@pytest.mark.parametrize("module, cls, name", [(m, c, n) for (m, c), names in STATIC_METHODS.items() for n in names])
def test_static_constructors(module, cls, name):
    real = next(n for n in _class(_tree(module), cls).body if isinstance(n, ast.FunctionDef) and n.name == name)
    method = inspect.getattr_static(getattr(fake, cls), name)
    assert isinstance(method, staticmethod) and _fake_params(method.__func__) == _real_params(real)


@pytest.mark.parametrize("module, cls, name",
                         [(m, c, n) for (m, c), names in CLASS_ATTRIBUTES.items() for n in names])
def test_attributes_used_by_the_plugin_exist(module, cls, name):
    real = _class(_tree(module), cls)
    found = _members(real)
    for base in real.bases:  # one level of in-module inheritance (MLIL mixins, Type subclasses)
        if isinstance(base, ast.Name):
            try:
                found |= _members(_class(_tree(module), base.id))
            except StopIteration:
                pass
    assert name in found, f"{cls}.{name} is not defined by the real API"


@pytest.mark.parametrize("module, cls", sorted(DATACLASS_FIELDS))
def test_dataclass_fields(module, cls):
    real = _class(_tree(module), cls)
    fields = [n.target.id for n in real.body if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)]
    assert fields == DATACLASS_FIELDS[(module, cls)]
    assert list(inspect.signature(getattr(fake, cls)).parameters) == fields


@pytest.mark.parametrize("name", ENUMS)
def test_enum_values(name):
    real = _class(_tree("enums.py"), name)
    values = {t.targets[0].id: ast.literal_eval(t.value) for t in real.body
              if isinstance(t, ast.Assign) and isinstance(t.targets[0], ast.Name)}
    assert {m.name: int(m.value) for m in getattr(fake, name)}.items() <= values.items()


def _star_exports(module):
    tree = _tree(f"{module}.py")
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "__all__" for t in node.targets):
            return set(ast.literal_eval(node.value))
    return {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and not n.name.startswith("_")}


def _exported_names():
    names = set()
    for node in _tree("__init__.py").body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.ImportFrom) and node.level == 1 and (API / f"{node.module}.py").is_file():
            if any(alias.name == "*" for alias in node.names):
                names |= _star_exports(node.module)
            else:
                names.update(alias.asname or alias.name for alias in node.names)
    return names


def test_every_binaryninja_name_the_plugin_uses_is_exported():
    used = set()
    for source in SOURCES:
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "bn":
                used.add(node.attr)
    assert used >= {"PluginCommand", "Settings", "BackgroundTaskThread", "Symbol", "SymbolType", "Type", "log_info",
                    "AddressField", "get_form_input", "execute_on_main_thread_and_wait", "RegisterValueType"}
    assert used <= _exported_names(), used - _exported_names()
    assert used <= set(dir(fake))


def _called_on(name):
    """Methods called as ``<name>.<method>(...)``, ``self.<name>.<method>(...)`` or through ``getattr(<name>, "...")``."""
    called = set()
    for source in SOURCES:
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                owner = node.func.value
                if (isinstance(owner, ast.Name) and owner.id == name) or \
                        (isinstance(owner, ast.Attribute) and owner.attr == name):
                    called.add(node.func.attr)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr" and \
                    len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and \
                    ((isinstance(node.args[0], ast.Name) and node.args[0].id == name) or
                     (isinstance(node.args[0], ast.Attribute) and node.args[0].attr == name)):
                called.add(node.args[1].value)
    return called


def test_bv_methods_the_plugin_calls_exist_in_the_real_api():
    """Every ``bv.<member>`` the plugin uses (directly or through ``getattr``) is a real BinaryView member."""
    real = _members(_class(_tree("binaryview.py"), "BinaryView"))
    called = _called_on("bv")
    assert called and called <= real, called - real


def test_function_methods_the_plugin_calls_exist_in_the_real_api():
    real = _members(_class(_tree("function.py"), "Function"))
    called = _called_on("function") | _called_on("func")
    assert {"set_user_indirect_branches", "add_tag", "get_llil_at", "get_basic_block_at",
            "get_indirect_branches_at"} <= called
    assert {"get_low_level_ils_at", "get_basic_blocks_at", "get_functions_at", "get_code_refs",
            "is_offset_code_semantics", "get_instruction_length"} <= called | _called_on("bv")
    assert called <= real, called - real


def test_plugin_call_sites_fit_the_real_signatures():
    """Positional and keyword arguments of ``bn.<function>(...)`` calls fit the real parameter lists."""
    targets = {
        "log_debug": ("log.py", None, "log_debug"), "log_info": ("log.py", None, "log_info"),
        "log_warn": ("log.py", None, "log_warn"), "log_error": ("log.py", None, "log_error"),
        "show_message_box": ("interaction.py", None, "show_message_box"),
        "show_markdown_report": ("interaction.py", None, "show_markdown_report"),
        "get_form_input": ("interaction.py", None, "get_form_input"),
        "execute_on_main_thread_and_wait": ("mainthread.py", None, "execute_on_main_thread_and_wait"),
        "execute_on_main_thread": ("mainthread.py", None, "execute_on_main_thread"),
        "LabelField": ("interaction.py", "LabelField", "__init__"),
        "AddressField": ("interaction.py", "AddressField", "__init__"),
        "IntegerField": ("interaction.py", "IntegerField", "__init__"),
        "ChoiceField": ("interaction.py", "ChoiceField", "__init__"),
        "CheckboxField": ("interaction.py", "CheckboxField", "__init__"),
        "TextLineField": ("interaction.py", "TextLineField", "__init__"),
        "Symbol": ("types.py", "Symbol", "__init__"),
        "Settings": ("settings.py", "Settings", "__init__"),
    }
    seen = set()
    for source in SOURCES:
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and
                    isinstance(node.func.value, ast.Name) and node.func.value.id == "bn"):
                continue
            name = node.func.attr
            if name not in targets:
                continue
            seen.add(name)
            module, cls, function = targets[name]
            body = _class(_tree(module), cls).body if cls else _tree(module).body
            real = next(n for n in body if isinstance(n, ast.FunctionDef) and n.name == function)
            params = [p for p in _real_params(real) if p != "handle"]
            assert len(node.args) <= len(params), (name, params)
            assert all(k.arg in params for k in node.keywords), (name, params)
    assert {"show_message_box", "get_form_input", "AddressField", "Symbol", "execute_on_main_thread_and_wait",
            "execute_on_main_thread"} <= seen


def test_type_constructors_the_adapter_calls():
    real = _class(_tree("types.py"), "Type")
    methods = {n.name: n for n in real.body if isinstance(n, ast.FunctionDef)}
    assert _real_params(methods["array"]) == ["type", "count"]
    assert _real_params(methods["int"])[:2] == ["width", "sign"]
    assert _real_params(methods["pointer"])[:2] == ["arch", "type"]
    assert _real_params(methods["void"]) == []
    adapter = (PACKAGE / "bn_adapter.py").read_text(encoding="utf-8")
    assert "bn.Type.pointer(item.ctx.ref.arch, bn.Type.void())" in adapter and "bn.Type.array(element, count)" in adapter


def test_set_user_indirect_branches_takes_the_full_list_and_the_source_arch():
    real = _class(_tree("function.py"), "Function")
    method = next(n for n in real.body if isinstance(n, ast.FunctionDef) and n.name == "set_user_indirect_branches")
    assert _real_params(method) == ["source", "branches", "source_arch"]
    add_tag = next(n for n in real.body if isinstance(n, ast.FunctionDef) and n.name == "add_tag")
    assert _real_params(add_tag) == ["tag_type", "data", "addr", "auto", "arch"]
