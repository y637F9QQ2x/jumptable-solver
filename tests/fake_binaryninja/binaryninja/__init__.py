"""Offline stand-in for the parts of the Binary Ninja Python API used by this plugin (tests only).

Signatures follow the real API (checked against Binary Ninja 6.0's Python
sources by ``tests/test_api_conformance.py`` when an installation is present)
so that wrong argument lists fail here as they would in the product.
Module-level lists record what the plugin did; ``reset()`` clears every piece
of shared state between tests.

Functions model indirect branches (resolved, user-defined and unresolved),
basic blocks, LLIL and SSA MLIL with value sets, comments and tags; the view
models segments, data variables, symbols, metadata, tag types, code
references and undo.  As in Binary Ninja: user indirect branches become
visible (and leave the unresolved list) only when the analysis is updated;
a user data variable replaces the data variables it overlaps; undo covers
user actions only (user symbols, user data variables, comments, user
branches and tags), not the removal of automatically discovered data
variables, metadata or tag types; a background task is listed from its
creation until it finishes.
"""

from __future__ import annotations

import enum
import json
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

FAKE = True

# --------------------------------------------------------------------------- enums (names and values of the public API)


class Endianness(enum.IntEnum):
    LittleEndian = 0
    BigEndian = 1


class SegmentFlag(enum.IntFlag):
    SegmentExecutable = 1
    SegmentWritable = 2
    SegmentReadable = 4
    SegmentContainsData = 8
    SegmentContainsCode = 16
    SegmentDenyWrite = 32
    SegmentDenyExecute = 64


class SettingsScope(enum.IntFlag):
    SettingsInvalidScope = 0
    SettingsAutoScope = 1
    SettingsDefaultScope = 2
    SettingsUserScope = 4
    SettingsProjectScope = 8
    SettingsResourceScope = 16


class SymbolType(enum.IntEnum):
    FunctionSymbol = 0
    ImportAddressSymbol = 1
    ImportedFunctionSymbol = 2
    DataSymbol = 3
    ImportedDataSymbol = 4
    ExternalSymbol = 5
    LibraryFunctionSymbol = 6
    SymbolicFunctionSymbol = 7
    LocalLabelSymbol = 8


class SymbolBinding(enum.IntEnum):
    NoBinding = 0
    LocalBinding = 1
    GlobalBinding = 2
    WeakBinding = 3


class MessageBoxButtonSet(enum.IntEnum):
    OKButtonSet = 0
    YesNoButtonSet = 1
    YesNoCancelButtonSet = 2


class MessageBoxIcon(enum.IntEnum):
    InformationIcon = 0
    QuestionIcon = 1
    WarningIcon = 2
    ErrorIcon = 3


class MessageBoxButtonResult(enum.IntEnum):
    NoButton = 0
    YesButton = 1
    OKButton = 2
    CancelButton = 3


class MetadataStoreFlag(enum.IntFlag):
    MetadataStoreEphemeral = 0
    MetadataStorePersistent = 1
    MetadataStoreMarksAnalysisChanged = 2


class RegisterValueType(enum.IntEnum):
    UndeterminedValue = 0
    EntryValue = 1
    ConstantValue = 2
    ConstantPointerValue = 3
    ExternalPointerValue = 4
    StackFrameOffset = 5
    ReturnAddressValue = 6
    ImportedAddressValue = 7
    ResultPointerValue = 8
    ParameterPointerValue = 9
    SignedRangeValue = 10
    UnsignedRangeValue = 11
    LookupTableValue = 12
    InSetOfValues = 13
    NotInSetOfValues = 14


class LowLevelILOperation(enum.IntEnum):
    LLIL_NOP = 0
    LLIL_SET_REG = 1
    LLIL_LOAD = 8
    LLIL_JUMP = 54
    LLIL_JUMP_TO = 55


class MediumLevelILOperation(enum.IntEnum):
    MLIL_NOP = 0
    MLIL_SET_VAR = 1
    MLIL_LOAD = 6
    MLIL_VAR = 10
    MLIL_CONST = 17
    MLIL_CONST_PTR = 19
    MLIL_ADD = 23
    MLIL_SUB = 25
    MLIL_AND = 27
    MLIL_LSL = 30
    MLIL_MUL = 37
    MLIL_SX = 50
    MLIL_ZX = 51
    MLIL_JUMP = 53
    MLIL_JUMP_TO = 54
    MLIL_SET_VAR_SSA = 114
    MLIL_VAR_SSA = 119
    MLIL_LOAD_SSA = 139
    MLIL_VAR_PHI = 146


# --------------------------------------------------------------------------- shared recorder state

LOG: List[tuple] = []  # (level, text, logger)
MESSAGES: List[tuple] = []  # (title, text, buttons, icon)
REPORTS: List[tuple] = []  # (view or None, title, contents, plaintext)
PROMPTS: List[tuple] = []  # (function name, args)
RESPONSES: Dict[str, List[Any]] = {}
STATE: Dict[str, Any] = {"ui": False, "main_thread_calls": 0, "main_thread_posts": 0}
ARCH_QUERIES: List[tuple] = []  # (architecture name, address) of get_associated_arch_by_address
TASKS: List["BackgroundTask"] = []  # every background task created, in order


def queue_response(function: str, value: Any) -> None:
    """Script the next answer of an interaction function (FIFO per function)."""
    RESPONSES.setdefault(function, []).append(value)


def _answer(function: str, args: tuple, default: Any = None) -> Any:
    PROMPTS.append((function, args))
    queue = RESPONSES.get(function)
    return queue.pop(0) if queue else default


def reset() -> None:
    LOG.clear()
    MESSAGES.clear()
    REPORTS.clear()
    PROMPTS.clear()
    RESPONSES.clear()
    ARCH_QUERIES.clear()
    TASKS.clear()
    STATE["ui"] = False
    STATE["main_thread_calls"] = 0
    STATE["main_thread_posts"] = 0
    PluginCommand.reset()
    Settings.reset()


# --------------------------------------------------------------------------- logging


def _logger(level: str) -> Callable[..., None]:
    def write(text: Any, logger: str = "") -> None:
        LOG.append((level, str(text), logger))
    write.__name__ = f"log_{level}"
    return write


log_debug = _logger("debug")
log_info = _logger("info")
log_warn = _logger("warn")
log_error = _logger("error")
log_alert = _logger("alert")


# --------------------------------------------------------------------------- plugin commands


class PluginCommand:
    registered: List[Dict[str, Any]] = []

    @classmethod
    def reset(cls) -> None:
        cls.registered = []

    @classmethod
    def _add(cls, kind: str, name: str, description: str, action: Callable, is_valid: Optional[Callable]) -> None:
        if not isinstance(name, str) or not isinstance(description, str) or not callable(action):
            raise TypeError("PluginCommand registration needs (str, str, callable[, callable])")
        if is_valid is not None and not callable(is_valid):
            raise TypeError("is_valid must be callable")
        cls.registered.append({"kind": kind, "name": name, "description": description, "action": action,
                               "is_valid": is_valid})

    @classmethod
    def register(cls, name: str, description: str, action: Callable, is_valid: Optional[Callable] = None) -> None:
        cls._add("view", name, description, action, is_valid)

    @classmethod
    def register_for_address(cls, name: str, description: str, action: Callable,
                             is_valid: Optional[Callable] = None) -> None:
        cls._add("address", name, description, action, is_valid)

    @classmethod
    def register_for_function(cls, name: str, description: str, action: Callable,
                              is_valid: Optional[Callable] = None) -> None:
        cls._add("function", name, description, action, is_valid)

    @classmethod
    def find(cls, name: str) -> Dict[str, Any]:
        matches = [c for c in cls.registered if c["name"] == name]
        if len(matches) != 1:
            raise KeyError(f"{len(matches)} commands named {name!r}")
        return matches[0]


# --------------------------------------------------------------------------- settings


class Settings:
    """Dict-backed settings; values are stored per (key, resource id)."""

    _groups: Dict[str, str] = {}
    _schema: Dict[str, Dict[str, Any]] = {}
    _values: Dict[tuple, Any] = {}

    def __init__(self, instance_id: str = "default", handle: Any = None) -> None:
        self.instance_id = instance_id

    @classmethod
    def reset(cls) -> None:
        cls._groups = {}
        cls._schema = {}
        cls._values = {}

    def register_group(self, group: str, title: str) -> bool:
        self._groups[group] = title
        return True

    def register_setting(self, key: str, properties: str) -> bool:
        props = json.loads(properties)
        group = key.split(".", 1)[0]
        if group not in self._groups or "." not in key:
            return False
        for required in ("title", "type", "description"):
            if required not in props:
                raise ValueError(f"setting {key} lacks {required!r}")
        if props["type"] not in ("array", "boolean", "number", "string", "object"):
            raise ValueError(f"setting {key} has an invalid type")
        if props["type"] == "number" and not isinstance(props.get("default"), (int, float)):
            raise ValueError(f"number setting {key} needs a numeric default")
        self._schema[key] = props
        return True

    def contains(self, key: str) -> bool:
        return key in self._schema

    def keys(self) -> List[str]:
        return sorted(self._schema)

    @staticmethod
    def _resource_id(resource: Any) -> Any:
        return None if resource is None else id(resource)

    def _get(self, key: str, resource: Any, expected: str) -> Any:
        props = self._schema[key]
        if props["type"] != expected:
            raise TypeError(f"{key} is a {props['type']} setting, not {expected}")
        for scope in (self._resource_id(resource), None):
            if (key, scope) in self._values:
                return self._values[(key, scope)]
        return props.get("default")

    def _set(self, key: str, value: Any, resource: Any, expected: str) -> bool:
        if self._schema.get(key, {}).get("type") != expected:
            raise TypeError(f"{key} is not a {expected} setting")
        self._values[(key, self._resource_id(resource))] = value
        return True

    def get_bool(self, key: str, resource: Any = None) -> bool:
        return bool(self._get(key, resource, "boolean"))

    def get_integer(self, key: str, resource: Any = None) -> int:
        return int(self._get(key, resource, "number"))

    def set_bool(self, key: str, value: bool, resource: Any = None,
                 scope: SettingsScope = SettingsScope.SettingsAutoScope) -> bool:
        return self._set(key, bool(value), resource, "boolean")

    def set_integer(self, key: str, value: int, resource: Any = None,
                    scope: SettingsScope = SettingsScope.SettingsAutoScope) -> bool:
        return self._set(key, int(value), resource, "number")


# --------------------------------------------------------------------------- background tasks and the main thread


class BackgroundTask:
    """Like Binary Ninja's, the task is listed as running from its creation (BNBeginBackgroundTask) until
    ``finish()``; ``TASKS`` records every task created."""

    def __init__(self, initial_progress_text: str = "", can_cancel: bool = False, handle: Any = None) -> None:
        self.progress = initial_progress_text
        self.can_cancel = can_cancel
        self.cancelled = False
        self.finished = False
        self.progress_history: List[str] = [initial_progress_text]
        TASKS.append(self)

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "progress" and "progress_history" in self.__dict__:
            self.__dict__["progress_history"].append(value)
        object.__setattr__(self, name, value)

    def finish(self) -> None:
        self.finished = True

    def cancel(self) -> None:
        self.cancelled = True


class BackgroundTaskThread(BackgroundTask):
    """``start()`` runs ``run()`` synchronously so tests can inspect the outcome right away."""

    def __init__(self, initial_progress_text: str = "", can_cancel: bool = False) -> None:
        super().__init__(initial_progress_text, can_cancel)
        self.started = False

    def run(self) -> None:
        pass

    def start(self) -> None:
        if self.started:
            raise RuntimeError("Can not call run more than once per thread")
        self.started = True
        try:
            self.run()
        finally:
            self.finish()

    def join(self, timeout: Optional[float] = None) -> None:
        return None


def unfinished_tasks() -> List[BackgroundTask]:
    """Test helper: the tasks still listed as running."""
    return [task for task in TASKS if not task.finished]


def execute_on_main_thread_and_wait(func: Callable[[], Any]) -> None:
    STATE["main_thread_calls"] += 1
    func()


def execute_on_main_thread(func: Callable[[], Any]) -> None:
    """Runs ``func`` right away (counted in ``STATE["main_thread_posts"]``); Binary Ninja queues it."""
    STATE["main_thread_posts"] += 1
    func()


# --------------------------------------------------------------------------- interaction


def core_ui_enabled() -> bool:
    return bool(STATE["ui"])


def show_message_box(title: str, text: str, buttons: MessageBoxButtonSet = MessageBoxButtonSet.OKButtonSet,
                     icon: MessageBoxIcon = MessageBoxIcon.InformationIcon) -> MessageBoxButtonResult:
    MESSAGES.append((title, text, buttons, icon))
    ok = buttons == MessageBoxButtonSet.OKButtonSet
    default = MessageBoxButtonResult.OKButton if ok else MessageBoxButtonResult.YesButton
    return _answer("show_message_box", (title, text), default)


def show_markdown_report(title: str, contents: str, plaintext: str = "") -> None:
    REPORTS.append((None, title, contents, plaintext))


class LabelField:
    def __init__(self, text: str) -> None:
        self.text = text


def _signed64(value: Any) -> Any:
    """What a ctypes c_longlong makes of ``value`` (it wraps silently)."""
    return ((value + (1 << 63)) % (1 << 64)) - (1 << 63) if isinstance(value, int) else value


def _unsigned64(value: Any) -> Any:
    """What a ctypes c_ulonglong makes of ``value`` (it wraps silently)."""
    return value % (1 << 64) if isinstance(value, int) else value


class IntegerField:
    """Binary Ninja keeps the default and the result in a c_longlong: values wrap to the signed 64-bit range."""

    def __init__(self, prompt: str, default: Optional[int] = None) -> None:
        self.prompt = prompt
        self.default = _signed64(default)
        self.result: Optional[int] = None

    def _store(self, value: Any) -> None:
        self.result = _signed64(value)


class AddressField:
    """Binary Ninja keeps the default and the result in a c_ulonglong: values wrap to the unsigned 64-bit range."""

    def __init__(self, prompt: str, view: Optional["BinaryView"] = None, current_address: int = 0,
                 default: Optional[int] = None) -> None:
        self.prompt = prompt
        self.view = view
        self.current_address = current_address
        self.default = _unsigned64(default)
        self.result: Optional[int] = None

    def _store(self, value: Any) -> None:
        self.result = _unsigned64(value)


class ChoiceField:
    def __init__(self, prompt: str, choices: List[str], default: Optional[int] = None) -> None:
        if not isinstance(choices, list) or not all(isinstance(c, str) for c in choices):
            raise TypeError("choices must be a list of strings")
        self.prompt = prompt
        self.choices = choices
        self.default = default
        self.result: Optional[int] = None


class CheckboxField:
    def __init__(self, prompt: str, default: Optional[bool]) -> None:
        self.prompt = prompt
        self.default = default
        self.result: Optional[bool] = None


class TextLineField:
    """Binary Ninja stores the answer as a string (``stringResult``)."""

    def __init__(self, prompt: str, default: Optional[str] = None) -> None:
        self.prompt = prompt
        self.default = default
        self.result: Optional[str] = None


def get_form_input(fields: List[Any], title: str) -> bool:
    """A queued response of ``False``/``None`` (or none) cancels; a dict (prompt -> value) overrides the defaults."""
    for item in fields:
        if not isinstance(item, (str, type(None), LabelField, IntegerField, AddressField, ChoiceField,
                                 CheckboxField, TextLineField)):
            raise TypeError(f"unsupported form field {item!r}")
    answer = _answer("get_form_input", (title, list(fields)), None)
    if answer is None or answer is False:
        return False
    for item in fields:
        if isinstance(item, (str, type(None), LabelField)):
            continue
        value = answer[item.prompt] if item.prompt in answer else item.default
        store = getattr(item, "_store", None)
        if store is not None:
            store(value)
        else:
            item.result = value
    return True


# --------------------------------------------------------------------------- core objects


class Architecture:
    def __init__(self, name: str = "x86_64", address_size: int = 8,
                 endianness: Endianness = Endianness.LittleEndian, instr_alignment: int = 1) -> None:
        self.name = name
        self.address_size = address_size
        self.endianness = endianness
        self.instr_alignment = instr_alignment
        self.thumb: Optional["Architecture"] = None  # test setup: the architecture odd addresses switch to

    def get_associated_arch_by_address(self, addr: int) -> Tuple["Architecture", int]:
        """As Binary Ninja's ARMv7: an odd address is Thumb-2 code at the address with bit 0 cleared."""
        ARCH_QUERIES.append((self.name, addr))
        if addr & 1 and self.thumb is None and self.name in ("armv7", "armv7eb"):
            self.thumb = Architecture("thumb2" + self.name[5:], self.address_size, self.endianness, 2)
        if addr & 1 and self.thumb is not None:
            return self.thumb, addr & ~1
        if addr & 1 and self.name.startswith("thumb"):
            return self, addr & ~1
        return self, addr

    def __repr__(self) -> str:
        return f"<arch: {self.name}>"


class Platform:
    def __init__(self, name: str, arch: Optional[Architecture] = None) -> None:
        self.name = name
        self.arch = arch


class Type:
    """``kind`` is ``int``, ``pointer``, ``void`` or ``array``."""

    def __init__(self, kind: str, width: int, text: str, *, signed: bool = False, element: Optional["Type"] = None,
                 count: int = 0) -> None:
        self.kind = kind
        self.width = width
        self.text = text
        self.signed = signed
        self.element_type = element
        self.count = count if kind == "array" else None

    @staticmethod
    def int(width: int, sign: bool = True, alternate_name: str = "") -> "Type":
        if width not in (1, 2, 4, 8, 16):
            raise ValueError("unsupported integer width")
        return Type("int", width, alternate_name or f"{'' if sign else 'u'}int{8 * width}_t", signed=bool(sign))

    @staticmethod
    def void() -> "Type":
        return Type("void", 0, "void")

    @staticmethod
    def pointer(arch: Architecture, type: "Type", const: bool = False, volatile: bool = False,
                ref_type: Any = None, width: Optional[int] = None) -> "Type":
        if not isinstance(arch, Architecture) or not isinstance(type, Type):
            raise TypeError("Type.pointer needs an Architecture and a Type")
        return Type("pointer", width or arch.address_size, f"{type.text}*", element=type)

    @staticmethod
    def array(type: "Type", count: int) -> "Type":
        if not isinstance(type, Type) or not isinstance(count, int) or count < 0:
            raise TypeError("Type.array needs a Type and a count")
        return Type("array", type.width * count, f"{type.text}[{count:#x}]", element=type, count=count)

    def __str__(self) -> str:
        return self.text

    def __repr__(self) -> str:
        return f"<type: {self.text}>"


class CoreSymbol:
    def __init__(self, sym_type: SymbolType, addr: int, short_name: str, full_name: Optional[str] = None,
                 raw_name: Optional[str] = None, binding: Optional[SymbolBinding] = None, namespace: Any = None,
                 ordinal: int = 0, auto: bool = False) -> None:
        self.type = SymbolType(sym_type)
        self.address = addr
        self.short_name = short_name
        self.full_name = full_name if full_name is not None else short_name
        self.raw_name = raw_name if raw_name is not None else self.full_name
        self.binding = binding if binding is not None else SymbolBinding.NoBinding
        self.namespace = namespace
        self.ordinal = ordinal
        self.auto = auto

    @property
    def name(self) -> str:
        return self.raw_name


class Symbol(CoreSymbol):
    def __init__(self, sym_type, addr, short_name, full_name=None, raw_name=None, binding=None, namespace=None,
                 ordinal=0):
        if not isinstance(short_name, str):
            raise TypeError("symbol names are strings")
        super().__init__(sym_type, addr, short_name, full_name, raw_name, binding, namespace, ordinal, auto=False)


def auto_symbol(sym_type: SymbolType, addr: int, name: str) -> CoreSymbol:
    """Test helper: a symbol as analysis or a loader would create it."""
    return CoreSymbol(sym_type, addr, name, auto=True)


class Segment:
    def __init__(self, start: int, length: int,
                 flags: int = SegmentFlag.SegmentReadable | SegmentFlag.SegmentExecutable) -> None:
        self._start = start
        self._length = length
        self.flags = int(flags)

    @property
    def start(self) -> int:
        return self._start

    @property
    def end(self) -> int:
        return self._start + self._length

    @property
    def executable(self) -> bool:
        return bool(self.flags & SegmentFlag.SegmentExecutable)

    @property
    def readable(self) -> bool:
        return bool(self.flags & SegmentFlag.SegmentReadable)

    @property
    def writable(self) -> bool:
        return bool(self.flags & SegmentFlag.SegmentWritable)


class FileMetadata:
    _next_session = [1]

    def __init__(self, filename: str = "") -> None:
        self.filename = filename
        self._session_id = FileMetadata._next_session[0]
        FileMetadata._next_session[0] += 1

    @property
    def session_id(self) -> int:
        return self._session_id


class DataVariable:
    def __init__(self, address: int, type_obj: Type, auto_discovered: bool = False) -> None:
        self.address = address
        self.type = type_obj
        self.auto_discovered = auto_discovered


class TagType:
    def __init__(self, name: str, icon: str) -> None:
        self.name = name
        self.icon = icon


@dataclass(frozen=True)
class ValueRange:
    start: int
    end: int
    step: int


class PossibleValueSet:
    def __init__(self, type: RegisterValueType = RegisterValueType.UndeterminedValue, value: int = 0,
                 ranges: Sequence[ValueRange] = (), values: Iterable[int] = ()) -> None:
        self._type = type
        self._value = value
        self._ranges = list(ranges)
        self._values = set(values)

    @property
    def type(self) -> RegisterValueType:
        return self._type

    @property
    def value(self) -> int:
        return self._value

    @property
    def ranges(self) -> List[ValueRange]:
        return list(self._ranges)

    @property
    def values(self) -> set:
        return set(self._values)

    @staticmethod
    def undetermined() -> "PossibleValueSet":
        return PossibleValueSet()

    @staticmethod
    def constant(value: int) -> "PossibleValueSet":
        return PossibleValueSet(RegisterValueType.ConstantValue, value)

    @staticmethod
    def constant_ptr(value: int) -> "PossibleValueSet":
        return PossibleValueSet(RegisterValueType.ConstantPointerValue, value)

    @staticmethod
    def signed_range_value(ranges: List[ValueRange]) -> "PossibleValueSet":
        return PossibleValueSet(RegisterValueType.SignedRangeValue, ranges=ranges)

    @staticmethod
    def unsigned_range_value(ranges: List[ValueRange]) -> "PossibleValueSet":
        return PossibleValueSet(RegisterValueType.UnsignedRangeValue, ranges=ranges)

    @staticmethod
    def in_set_of_values(values: Iterable[int]) -> "PossibleValueSet":
        return PossibleValueSet(RegisterValueType.InSetOfValues, values=values)


@dataclass(frozen=True)
class SSAVariable:
    var: Any
    version: int


class MediumLevelILInstruction:
    """One SSA MLIL expression: ``operation``, ``size``, ``possible_values`` and its operands as attributes.

    ``possible_values`` set to an exception instance raises it when read (test setup).
    """

    def __init__(self, operation: MediumLevelILOperation, size: int = 0,
                 function: Optional["MediumLevelILFunction"] = None,
                 possible_values: Any = None, **operands: Any) -> None:
        self.operation = operation
        self.size = size
        self.function = function
        self._possible = possible_values if possible_values is not None else PossibleValueSet.undetermined()
        for name, value in operands.items():
            setattr(self, name, value)

    @property
    def possible_values(self) -> PossibleValueSet:
        if isinstance(self._possible, Exception):
            raise self._possible
        return self._possible

    @property
    def ssa_form(self) -> "MediumLevelILInstruction":
        return self

    @property
    def non_ssa_form(self) -> "MediumLevelILInstruction":
        return self

    def __repr__(self) -> str:
        return f"<mlil {self.operation.name}>"


class MediumLevelILFunction:
    def __init__(self) -> None:
        self.definitions: Dict[Tuple[Any, int], MediumLevelILInstruction] = {}

    def define(self, var: SSAVariable, instruction: MediumLevelILInstruction) -> None:
        """Test setup: ``instruction`` (a SET_VAR_SSA or VAR_PHI) defines ``var``."""
        self.definitions[(var.var, var.version)] = instruction

    def get_ssa_var_definition(self, ssa_var: SSAVariable) -> Optional[MediumLevelILInstruction]:
        return self.definitions.get((ssa_var.var, ssa_var.version))


class LowLevelILInstruction:
    def __init__(self, operation: LowLevelILOperation, address: int,
                 mlil: Optional[MediumLevelILInstruction] = None) -> None:
        self.operation = operation
        self.address = address
        self.mlil = mlil


@dataclass(frozen=True)
class IndirectBranchInfo:
    source_arch: Architecture
    source_addr: int
    dest_arch: Architecture
    dest_addr: int
    auto_defined: bool


class BasicBlock:
    def __init__(self, function: "Function", start: int, end: int, arch: Architecture,
                 instructions: Optional[Sequence[int]] = None) -> None:
        self._function = function
        self._start = start
        self._end = end
        self._arch = arch
        self.instructions = sorted(instructions) if instructions is not None else None  # test setup: starts

    @property
    def function(self) -> "Function":
        return self._function

    @property
    def arch(self) -> Architecture:
        return self._arch

    @property
    def start(self) -> int:
        return self._start

    @property
    def end(self) -> int:
        return self._end

    @property
    def immediate_dominator(self) -> Optional["BasicBlock"]:
        return None

    def get_instruction_containing_address(self, addr: int) -> Tuple[bool, int]:
        """``(found, start)``; without listed instruction starts every address starts one."""
        if not self._start <= addr < self._end:
            return False, 0
        if self.instructions is None:
            return True, addr
        starts = [a for a in self.instructions if a <= addr]
        return (True, starts[-1]) if starts else (False, 0)


class Function:
    def __init__(self, view: "BinaryView", start: int, platform: Optional[Platform] = None, *,
                 end: Optional[int] = None, arch: Optional[Architecture] = None, auto: bool = True) -> None:
        self._view = view
        self._start = start
        self._end = end if end is not None else start + 1
        self._arch = arch
        self._platform = platform
        self._auto = auto
        self.comments: Dict[int, str] = {}
        self.blocks: List[BasicBlock] = []
        # test setup: address -> an LLIL instruction, or a list of them (one native instruction may lift to several)
        self.llil: Dict[int, Any] = {}
        self.branches: Dict[Tuple[str, int], List[IndirectBranchInfo]] = {}
        self.pending: Dict[Tuple[str, int], Tuple[Architecture, int, List[IndirectBranchInfo]]] = {}
        self.unresolved: List[Tuple[Architecture, int]] = []
        self.tags: List[tuple] = []  # (tag type name, data, address, auto, arch name)
        self.fail: Dict[str, Exception] = {}  # test setup: method name -> exception it raises

    def _maybe_fail(self, name: str) -> None:
        if name in self.fail:
            raise self.fail[name]

    # -- state snapshots for revert (user actions only)
    def _snapshot(self) -> tuple:
        return dict(self.comments), dict(self.pending), list(self.tags)

    def _restore(self, snap: tuple) -> None:
        comments, pending, tags = snap
        self.comments, self.pending, self.tags = dict(comments), dict(pending), list(tags)

    def _update(self) -> None:
        """The analysis update: queued user branches become the branches, and their jumps are resolved."""
        for key, (arch, source, branches) in self.pending.items():
            self.branches[key] = list(branches)
            self.unresolved = [u for u in self.unresolved if not (u[0].name == arch.name and u[1] == source)]
        self.pending = {}

    @property
    def view(self) -> "BinaryView":
        return self._view

    @property
    def start(self) -> int:
        return self._start

    @property
    def arch(self) -> Architecture:
        return self._arch if self._arch is not None else self._view.arch

    @property
    def platform(self) -> Optional[Platform]:
        return self._platform

    @property
    def auto(self) -> bool:
        return self._auto

    @property
    def needs_update(self) -> bool:
        return bool(self.pending)

    @property
    def lowest_address(self) -> int:
        return self._start

    @property
    def highest_address(self) -> int:
        return self._end - 1

    def contains(self, addr: int) -> bool:
        return self._start <= addr < self._end

    # -- test setup
    def add_block(self, start: int, end: int, arch: Optional[Architecture] = None) -> BasicBlock:
        block = BasicBlock(self, start, end, arch or self.arch)
        self.blocks.append(block)
        return block

    def add_auto_branches(self, source: int, targets: Iterable[int], arch: Optional[Architecture] = None,
                          dest_arch: Optional[Architecture] = None) -> None:
        source_arch = arch or self.arch
        self.branches[(source_arch.name, source)] = [
            IndirectBranchInfo(source_arch, source, dest_arch or source_arch, t, True) for t in targets]

    # -- the API
    def get_basic_block_at(self, addr: int, arch: Optional[Architecture] = None) -> Optional[BasicBlock]:
        """The block of architecture ``arch`` (default: the function's) at ``addr``, as in Binary Ninja."""
        self._maybe_fail("get_basic_block_at")
        name = (arch or self.arch).name
        return next((b for b in self.blocks if b.start <= addr < b.end and b.arch.name == name), None)

    def get_low_level_il_at(self, addr: int, arch: Optional[Architecture] = None) -> Optional[LowLevelILInstruction]:
        """The first LLIL instruction at ``addr`` (as Binary Ninja's ``get_instruction_start``)."""
        found = self._llil_list(addr)
        return found[0] if found else None

    def get_low_level_ils_at(self, addr: int, arch: Optional[Architecture] = None) -> List[LowLevelILInstruction]:
        """Every LLIL instruction at ``addr``."""
        return self._llil_list(addr)

    def _llil_list(self, addr: int) -> List[LowLevelILInstruction]:
        self._maybe_fail("get_llil_at")  # test setup: fail["get_llil_at"] makes every LLIL lookup fail
        found = self.llil.get(addr)
        if found is None:
            return []
        return list(found) if isinstance(found, (list, tuple)) else [found]

    def get_llil_at(self, addr: int, arch: Optional[Architecture] = None) -> Optional[LowLevelILInstruction]:
        return self.get_low_level_il_at(addr, arch)

    @property
    def indirect_branches(self) -> List[IndirectBranchInfo]:
        self._maybe_fail("indirect_branches")
        return [b for key in sorted(self.branches, key=lambda k: (k[1], k[0])) for b in self.branches[key]]

    @property
    def unresolved_indirect_branches(self) -> List[Tuple[Architecture, int]]:
        self._maybe_fail("unresolved_indirect_branches")
        return list(self.unresolved)

    @property
    def has_unresolved_indirect_branches(self) -> bool:
        return bool(self.unresolved)

    def get_indirect_branches_at(self, addr: int, arch: Optional[Architecture] = None) -> List[IndirectBranchInfo]:
        self._maybe_fail("get_indirect_branches_at")
        return list(self.branches.get(((arch or self.arch).name, addr), []))

    def set_user_indirect_branches(self, source: int, branches: List[Tuple[Architecture, int]],
                                   source_arch: Optional[Architecture] = None) -> None:
        self._maybe_fail("set_user_indirect_branches")
        arch = source_arch if source_arch is not None else self.arch
        if not isinstance(branches, list) or not all(
                isinstance(b, tuple) and len(b) == 2 and isinstance(b[0], Architecture) and isinstance(b[1], int)
                for b in branches):
            raise TypeError("branches must be a list of (Architecture, int) tuples")
        self.pending[(arch.name, source)] = (arch, source,
                                             [IndirectBranchInfo(arch, source, a, t, False) for a, t in branches])
        self._view.mutations.append(("branches", self._start, source))

    def add_tag(self, tag_type: str, data: str, addr: Optional[int] = None, auto: bool = False,
                arch: Optional[Architecture] = None) -> None:
        self._maybe_fail("add_tag")
        found = self._view.get_tag_type(tag_type)
        if found is None:
            return
        self.tags.append((found.name, data, addr, auto, (arch or self.arch).name))
        self._view.mutations.append(("tag", addr))

    def remove_user_address_tags_of_type(self, addr: int, tag_type: str, arch=None):
        """Removes every user address tag of the type named ``tag_type`` at ``addr`` (nothing without that type)."""
        self._maybe_fail("remove_user_address_tags_of_type")
        found = self._view.get_tag_type(tag_type)
        if found is None:
            return
        name = (arch or self.arch).name
        kept = [t for t in self.tags if not (t[0] == found.name and t[2] == addr and not t[3] and t[4] == name)]
        if len(kept) != len(self.tags):
            self.tags = kept
            self._view.mutations.append(("untag", addr))

    def get_comment_at(self, addr: int) -> str:
        return self.comments.get(addr, "")

    def set_comment_at(self, addr: int, comment: str) -> None:
        self._maybe_fail("set_comment_at")
        self._view.mutations.append(("function_comment", addr))
        self.comments[addr] = comment

    def __repr__(self) -> str:
        return f"<func: {self._start:#x}>"


_METADATA_TYPES = (str, bytes, int, float, bool, list, tuple, dict)


def _check_metadata(value: Any, depth: int = 0) -> None:
    if depth > 64:
        raise ValueError("metadata nests too deeply")
    if value is None or not isinstance(value, _METADATA_TYPES):
        raise ValueError(f"{type(value).__name__} cannot be stored as metadata")
    if isinstance(value, (list, tuple)):
        for item in value:
            _check_metadata(item, depth + 1)
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError("metadata dictionary keys must be strings")
            _check_metadata(item, depth + 1)


class BinaryView:
    """Bytearray-backed view with the subset of ``BinaryView`` used by the plugin."""

    def __init__(self, data: bytes = b"", *, start: int = 0, arch: Optional[Architecture] = None,
                 platform: Optional[Platform] = None, segments: Optional[Sequence[Segment]] = None,
                 filename: str = "sample.bin") -> None:
        self._data = bytearray(data)
        self._start = start
        self.arch = arch if arch is not None else Architecture()
        self.platform = platform
        self.file = FileMetadata(filename)
        self._segments = list(segments) if segments is not None else [Segment(start, len(data))]
        self.comments: Dict[int, str] = {}
        self._functions: Dict[int, Function] = {}
        self._user_symbols: Dict[int, CoreSymbol] = {}
        self._auto_symbols: Dict[int, CoreSymbol] = {}
        self._metadata: Dict[str, Any] = {}
        self.data_vars: Dict[int, DataVariable] = {}
        self.blacklisted: set = set()
        self.code_refs: Dict[int, List["ReferenceSource"]] = {}  # test setup: address -> code references to it
        self.data_sections: List[Tuple[int, int]] = []  # test setup: (start, end) without code semantics
        self.undecodable: set = set()  # test setup: addresses that do not decode as an instruction
        self.tag_types: Dict[str, TagType] = {}
        self.undo_groups = 0
        self.undo_begun = 0
        self.mutations: List[tuple] = []
        self.reads: List[tuple] = []
        self.reverted = 0
        self.analysis_updates = 0
        self.fail: Dict[str, Exception] = {}  # test setup: method name -> exception it raises
        self._snapshots: List[tuple] = []
        self._session: Dict[str, Any] = {}
        self.use_transaction = True  # test setup: False hides undoable_transaction

    def _maybe_fail(self, name: str) -> None:
        if name in self.fail:
            raise self.fail[name]

    def __getattribute__(self, name: str) -> Any:
        if name == "undoable_transaction" and not object.__getattribute__(self, "use_transaction"):
            raise AttributeError(name)
        return object.__getattribute__(self, name)

    # -- state snapshots for revert: user actions only (auto data variables, metadata, tag types are not undone)
    def _snapshot(self) -> tuple:
        users = {a: v for a, v in self.data_vars.items() if not v.auto_discovered}
        return (dict(self._user_symbols), dict(self.comments), users,
                {a: f._snapshot() for a, f in self._functions.items()})

    def _restore(self, snap: tuple) -> None:
        self._user_symbols, self.comments, users, functions = snap
        autos = {a: v for a, v in self.data_vars.items() if v.auto_discovered and a not in users}
        self.data_vars = dict(sorted({**autos, **users}.items()))
        for addr, state in functions.items():
            if addr in self._functions:
                self._functions[addr]._restore(state)
        self.reverted += 1

    @property
    def session_data(self) -> Dict[str, Any]:
        return self._session

    # -- geometry / bytes
    @property
    def start(self) -> int:
        return self._start

    @property
    def end(self) -> int:
        return self._start + len(self._data)

    def __len__(self) -> int:
        return len(self._data)

    @property
    def address_size(self) -> int:
        return self.arch.address_size

    @property
    def endianness(self) -> Endianness:
        return self.arch.endianness

    def read(self, addr: int, length: int) -> bytes:
        self._maybe_fail("read")
        self.reads.append((addr, length))
        lo = max(addr, self._start) - self._start
        hi = min(addr + length, self.end) - self._start
        return bytes(self._data[lo:hi]) if hi > lo and addr >= self._start else b""

    @property
    def segments(self) -> List[Segment]:
        return list(self._segments)

    def get_segment_at(self, addr: int) -> Optional[Segment]:
        return next((s for s in self._segments if s.start <= addr < s.end), None)

    def is_offset_readable(self, addr: int) -> bool:
        segment = self.get_segment_at(addr)
        return segment is not None and segment.readable

    def is_offset_executable(self, addr: int) -> bool:
        segment = self.get_segment_at(addr)
        return segment is not None and segment.executable

    def is_offset_writable_semantics(self, addr: int) -> bool:
        segment = self.get_segment_at(addr)
        return segment is not None and segment.writable

    def is_offset_code_semantics(self, addr: int) -> bool:
        """Code semantics: an executable segment outside the ``data_sections`` set up by a test."""
        if any(start <= addr < end for start, end in self.data_sections):
            return False
        return self.is_offset_executable(addr)

    def get_instruction_length(self, addr: int, arch: Optional[Architecture] = None) -> int:
        """1 in an executable segment (0 elsewhere and at the ``undecodable`` addresses a test set up)."""
        if addr in self.undecodable or not self.is_offset_executable(addr):
            return 0
        return 1

    # -- functions
    @property
    def functions(self) -> List[Function]:
        self._maybe_fail("functions")
        return [self._functions[a] for a in sorted(self._functions)]

    def add_fake_function(self, start: int, end: Optional[int] = None, arch: Optional[Architecture] = None,
                          auto: bool = True) -> Function:
        """Test helper (not part of the real API): a function found by analysis, covering ``start`` to ``end``."""
        func = Function(self, start, self.platform, end=end, arch=arch, auto=auto)
        self._functions[start] = func
        return func

    def get_function_at(self, addr: int, plat: Optional[Platform] = None) -> Optional[Function]:
        return self._functions.get(addr)

    def get_functions_at(self, addr: int) -> List[Function]:
        return [f for f in self.functions if f.start == addr]

    def get_basic_blocks_at(self, addr: int) -> List[BasicBlock]:
        return [b for f in self.functions for b in f.blocks if b.start <= addr < b.end]

    def get_functions_containing(self, addr: int, plat: Optional[Platform] = None) -> List[Function]:
        self._maybe_fail("get_functions_containing")
        return [f for f in self.functions if f.contains(addr)]

    # -- symbols
    def define_user_symbol(self, sym: CoreSymbol) -> None:
        self._maybe_fail("define_user_symbol")
        if not isinstance(sym, CoreSymbol):
            raise TypeError("define_user_symbol needs a Symbol")
        self._user_symbols[sym.address] = sym
        self.mutations.append(("symbol", sym.address))

    def define_auto_symbol(self, sym: CoreSymbol) -> None:
        sym.auto = True
        self._auto_symbols[sym.address] = sym

    def get_symbol_at(self, addr: int, namespace: Any = None) -> Optional[CoreSymbol]:
        return self._user_symbols.get(addr) or self._auto_symbols.get(addr)

    # -- data variables
    def define_user_data_var(self, addr: int, var_type: Any, name: Any = None) -> Optional[DataVariable]:
        """Defines the variable; every other data variable it overlaps (auto or user) is removed."""
        self._maybe_fail("define_user_data_var")
        if not isinstance(var_type, Type):
            raise TypeError("define_user_data_var needs a Type")
        end = addr + max(1, var_type.width)
        for other in [a for a, v in self.data_vars.items() if a != addr and a < end and
                      addr < a + max(1, v.type.width)]:
            del self.data_vars[other]
        self.data_vars[addr] = DataVariable(addr, var_type, False)
        self.mutations.append(("data_var", addr))
        return self.data_vars[addr]

    def define_auto_data_var(self, addr: int, var_type: Type) -> DataVariable:
        """Test helper: a data variable as analysis would create it."""
        self.data_vars[addr] = DataVariable(addr, var_type, True)
        return self.data_vars[addr]

    def undefine_data_var(self, addr: int, blacklist: bool = True) -> None:
        self._maybe_fail("undefine_data_var")
        variable = self.data_vars.get(addr)
        if variable is not None and variable.auto_discovered:
            del self.data_vars[addr]
            self.mutations.append(("undefine", addr))
            if blacklist:
                self.blacklisted.add(addr)

    def get_data_var_at(self, addr: int) -> Optional[DataVariable]:
        self._maybe_fail("get_data_var_at")
        return self.data_vars.get(addr)

    def get_next_data_var_start_after(self, addr: int) -> int:
        self._maybe_fail("get_next_data_var_start_after")
        later = [a for a in self.data_vars if a > addr]
        return min(later) if later else self.end

    def get_data_refs_from(self, addr: int, length: Optional[int] = None) -> Iterator[int]:
        return iter(())

    def get_code_refs(self, addr: int, length: Optional[int] = None,
                      max_items: Optional[int] = None) -> Iterator["ReferenceSource"]:
        self._maybe_fail("get_code_refs")
        found = list(self.code_refs.get(addr, []))
        return iter(found if max_items is None else found[:max_items])

    # -- tags
    def create_tag_type(self, name: str, icon: str) -> TagType:
        self._maybe_fail("create_tag_type")
        self.tag_types[name] = TagType(name, icon)
        self.mutations.append(("tag_type", name))
        return self.tag_types[name]

    def get_tag_type(self, name: str) -> Optional[TagType]:
        return self.tag_types.get(name)

    # -- metadata
    def store_metadata(self, key: str, md: Any,
                       flags: Any = MetadataStoreFlag.MetadataStorePersistent
                       | MetadataStoreFlag.MetadataStoreMarksAnalysisChanged,
                       isAuto: Optional[bool] = None) -> None:
        self._maybe_fail("store_metadata")
        _check_metadata(md)
        self._metadata[key] = json.loads(json.dumps(md))
        self.mutations.append(("metadata", key))

    def query_metadata(self, key: str) -> Any:
        if key not in self._metadata:
            raise KeyError(key)
        return self._metadata[key]

    def put_metadata(self, key: str, value: Any) -> None:
        """Test helper: store anything, as another plugin or an older build could have."""
        self._metadata[key] = value

    # -- comments
    def get_comment_at(self, addr: int) -> str:
        return self.comments.get(addr, "")

    def set_comment_at(self, addr: int, comment: str) -> None:
        self._maybe_fail("set_comment_at")
        self.mutations.append(("comment", addr))
        self.comments[addr] = comment

    # -- undo (an exception inside a transaction reverts it, as in Binary Ninja)
    @contextmanager
    def undoable_transaction(self):
        self.undo_begun += 1
        snap = self._snapshot()
        try:
            yield
        except Exception:
            self._restore(snap)
            raise
        self.undo_groups += 1

    def begin_undo_actions(self, anonymous_allowed: bool = True) -> str:
        self.undo_begun += 1
        self._snapshots.append(self._snapshot())
        return f"undo-{self.undo_begun}"

    def commit_undo_actions(self, id: Optional[str] = None) -> None:
        self.undo_groups += 1
        if self._snapshots:
            self._snapshots.pop()

    def revert_undo_actions(self, id: Optional[str] = None) -> None:
        if self._snapshots:
            self._restore(self._snapshots.pop())

    def update_analysis(self) -> None:
        """Runs the update right away (Binary Ninja starts it in the background): queued user branches apply."""
        self.analysis_updates += 1
        for function in self._functions.values():
            function._update()

    # -- reports
    def show_markdown_report(self, title: str, contents: str, plaintext: str = "") -> None:
        REPORTS.append((self, title, contents, plaintext))


@dataclass(frozen=True)
class ReferenceSource:
    function: Optional[Function]
    arch: Optional[Architecture]
    address: int


FakeBinaryView = BinaryView
