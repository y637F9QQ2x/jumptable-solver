"""The switch idiom: its one-line text form, its checks and the dialog fields that describe it.

The canonical text form is a list of ``key=value`` tokens and flags, for example::

    table=0x401000 count=32 size=4 signed kind=relative base=table shift=0 first=0 default=0x401200

Keys: ``table`` ``count`` ``size`` (1, 2, 4, 8) ``kind`` (absolute, relative,
slot) ``base`` (table, pc or an address) ``shift`` ``stride`` ``offset``
``first`` ``default`` ``values`` ``vsize`` ``vcount``.  Flags: ``signed``
``unsigned`` ``sub`` and the presets ``tbb`` and ``tbh`` (Thumb-2 table
branches: 1- or 2-byte unsigned offsets, shifted by 1, from the PC; the
table defaults to the jump address plus the PC offset).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Any, Dict, Mapping, Optional, Tuple

from .errors import LimitError, ParseError
from .model import (BASE_MODES, ENTRY_SIZES, KINDS, MAX_CASE, MAX_ENTRIES, MAX_IDIOM_TEXT, MAX_IDIOM_TOKENS,
                    MAX_SHIFT, MAX_STRIDE, MAX_TABLE_BYTES, MIN_CASE, U64, VALUE_SIZES, ArchInfo, Idiom)

__all__ = ["FORM_FIELDS", "FieldSpec", "check_idiom", "fields_from_idiom", "format_idiom", "idiom_from_fields",
           "parse_idiom", "rebase_idiom", "table_extent", "value_extent"]

_NUMBER = re.compile(r"(?:0x[0-9a-f]{1,16}|[0-9]{1,20})\Z")
_KEYS = ("table", "count", "size", "kind", "base", "shift", "stride", "offset", "first", "default", "values", "vsize",
         "vcount")
_FLAGS = ("signed", "unsigned", "sub", "tbb", "tbh")


def _show(text: str) -> str:
    """A short, printable excerpt of user text for an error message."""
    cut = text[:24]
    return "".join(c if " " <= c <= "~" else "?" for c in cut) + ("..." if len(text) > 24 else "")


def _number(key: str, text: str, *, negative: bool = False) -> int:
    lowered = text.lower()
    sign = 1
    if negative and lowered.startswith("-"):
        sign = -1
        lowered = lowered[1:]
    if not _NUMBER.match(lowered):
        raise ParseError(f"{key}= needs a decimal or 0x hexadecimal number, not '{_show(text)}'", field=key)
    value = int(lowered[2:], 16) if lowered.startswith("0x") else int(lowered, 10)
    if value > U64:
        raise LimitError(f"{key}= does not fit in 64 bits", field=key)
    return sign * value


def parse_idiom(text: str, *, source: Optional[int] = None, arch: Optional[ArchInfo] = None) -> Idiom:
    """Parse the one-line text form of an idiom (see the module documentation) and check it.

    ``source`` (the jump's address) and ``arch`` are only needed by the
    ``tbb``/``tbh`` presets without ``table=`` and by the architecture
    checks of :func:`check_idiom`.  Raises :class:`~.errors.ParseError`
    (or :class:`~.errors.LimitError`) naming the field at fault.
    """
    if not isinstance(text, str):
        raise TypeError("the idiom text must be a string")
    if len(text) > MAX_IDIOM_TEXT:
        raise LimitError(f"the idiom text is longer than {MAX_IDIOM_TEXT} characters")
    tokens = text.replace(",", " ").split()
    if not tokens:
        raise ParseError("the idiom is empty; give at least table= and count=")
    if len(tokens) > MAX_IDIOM_TOKENS:
        raise LimitError(f"the idiom has more than {MAX_IDIOM_TOKENS} words")
    values: Dict[str, str] = {}
    flags = set()
    for token in tokens:
        key, sep, value = token.partition("=")
        key = key.lower()
        if sep:
            if key not in _KEYS:
                raise ParseError(f"unknown key '{_show(key)}='", field=key[:16])
            if key in values:
                raise ParseError(f"{key}= is given twice", field=key)
            if not value:
                raise ParseError(f"{key}= needs a value", field=key)
            values[key] = value
        else:
            if key not in _FLAGS:
                raise ParseError(f"unknown word '{_show(key)}'")
            if key in flags:
                raise ParseError(f"'{key}' is given twice", field=key)
            flags.add(key)
    if {"signed", "unsigned"} <= flags:
        raise ParseError("'signed' and 'unsigned' contradict each other", field="signed")
    if {"tbb", "tbh"} <= flags:
        raise ParseError("'tbb' and 'tbh' contradict each other", field="kind")
    fields: Dict[str, Any] = {}
    preset = "tbb" if "tbb" in flags else "tbh" if "tbh" in flags else None
    if preset is not None:
        fields.update(entry_size=1 if preset == "tbb" else 2, signed=False, shift=1, kind="relative", base_mode="pc")
        if "table" not in values:
            if source is None or arch is None or arch.pc_bias is None:
                raise ParseError(f"'{preset}' needs table= when the jump address or its PC offset is unknown",
                                 field="table")
            fields["table"] = (source + arch.pc_bias) & arch.mask
    if "table" in values:
        fields["table"] = _number("table", values["table"])
    elif preset is None:
        raise ParseError("table= is required", field="table")
    if "count" not in values:
        raise ParseError("count= is required", field="count")
    fields["count"] = _number("count", values["count"])
    if "size" in values:
        fields["entry_size"] = _number("size", values["size"])
    if "signed" in flags:
        fields["signed"] = True
    elif "unsigned" in flags:
        fields["signed"] = False
    if "kind" in values:
        kind = values["kind"].lower()
        if kind not in KINDS:
            raise ParseError(f"kind= is absolute, relative or slot, not '{_show(values['kind'])}'", field="kind")
        fields["kind"] = kind
    if "base" in values:
        base = values["base"].lower()
        if base in ("table", "pc"):
            fields["base_mode"] = base
            fields["base"] = 0
        else:
            fields["base_mode"] = "explicit"
            fields["base"] = _number("base", values["base"])
    if "shift" in values:
        fields["shift"] = _number("shift", values["shift"])
    if "sub" in flags:
        fields["subtract"] = True
    if "stride" in values:
        fields["stride"] = _number("stride", values["stride"])
    if "offset" in values:
        fields["field_offset"] = _number("offset", values["offset"])
    if "first" in values:
        fields["first_case"] = _number("first", values["first"], negative=True)
    if "default" in values:
        fields["default"] = _number("default", values["default"])
    if "values" in values:
        fields["value_table"] = _number("values", values["values"])
    if "vsize" in values:
        fields["value_size"] = _number("vsize", values["vsize"])
    if "vcount" in values:
        fields["value_count"] = _number("vcount", values["vcount"])
    idiom = Idiom(**fields)
    check_idiom(idiom, arch)
    return idiom


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def check_idiom(idiom: Idiom, arch: Optional[ArchInfo] = None, max_entries: int = MAX_ENTRIES) -> Idiom:
    """Check every field of ``idiom``; returns it unchanged or raises a field-specific ParseError/LimitError."""
    if not isinstance(idiom, Idiom):
        raise TypeError("check_idiom needs an Idiom")
    if not _is_int(max_entries) or max_entries < 1:
        raise ValueError("max_entries must be a positive integer")
    limit = min(max_entries, MAX_ENTRIES)
    mask = arch.mask if arch is not None else U64
    bits = arch.bits if arch is not None else 64

    def address(name: str, value: Any, field: str) -> None:
        if not _is_int(value) or not 0 <= value <= mask:
            raise ParseError(f"the {name} does not fit the {bits}-bit address space", field=field)

    def small(name: str, value: Any, low: int, high: int, field: str) -> None:
        if not _is_int(value) or not low <= value <= high:
            raise ParseError(f"{name} must be {low} to {high}", field=field)

    address("table address", idiom.table, "table")
    if not _is_int(idiom.count) or idiom.count < 1:
        raise ParseError("count must be at least 1", field="count")
    if idiom.count > limit:
        raise LimitError(f"count {idiom.count} is more than the limit of {limit} entries", field="count")
    if idiom.entry_size not in ENTRY_SIZES or not _is_int(idiom.entry_size):
        raise ParseError("size must be 1, 2, 4 or 8", field="size")
    if not isinstance(idiom.signed, bool) or not isinstance(idiom.subtract, bool):
        raise ParseError("signed and sub are flags", field="signed")
    if idiom.kind not in KINDS:
        raise ParseError("kind must be absolute, relative or slot", field="kind")
    if idiom.base_mode not in BASE_MODES:
        raise ParseError("base must be table, pc or an address", field="base")
    small("shift", idiom.shift, 0, MAX_SHIFT, "shift")
    small("stride", idiom.stride, 0, MAX_STRIDE, "stride")
    small("offset", idiom.field_offset, 0, MAX_STRIDE - 1, "offset")
    if idiom.field_offset and not idiom.stride:
        raise ParseError("offset= needs stride= (the size of one element)", field="offset")
    if idiom.kind == "slot":
        if not idiom.stride:
            raise ParseError("kind=slot needs stride= (the size of one instruction slot)", field="stride")
    elif idiom.stride and idiom.stride < idiom.field_offset + idiom.entry_size:
        raise ParseError("stride= must be at least offset= plus size=", field="stride")
    if idiom.kind != "relative":
        if idiom.base_mode != "table" or idiom.base:
            raise ParseError("base= applies to kind=relative only", field="base")
        if idiom.subtract:
            raise ParseError("sub applies to kind=relative only", field="sub")
    if idiom.base_mode == "explicit":
        address("base address", idiom.base, "base")
    elif idiom.base:
        raise ParseError("a base address needs base=<address>", field="base")
    if idiom.base_mode == "pc" and arch is not None and arch.pc_bias is None:
        raise ParseError(f"base=pc needs an architecture with a known PC offset (ARM or Thumb), not {arch.name}",
                         field="base")
    if not _is_int(idiom.first_case) or not MIN_CASE <= idiom.first_case <= MAX_CASE:
        raise ParseError("first must fit in a signed 64-bit integer", field="first")
    if idiom.default is not None:
        address("default target", idiom.default, "default")
    if idiom.value_table is None:
        if idiom.value_count != 0 or idiom.value_size != 1:
            raise ParseError("vsize= and vcount= need values= (the value table address)", field="values")
    else:
        address("value table address", idiom.value_table, "values")
        if idiom.value_size not in VALUE_SIZES or not _is_int(idiom.value_size):
            raise ParseError("vsize must be 1, 2 or 4", field="vsize")
        if not _is_int(idiom.value_count) or idiom.value_count < 1:
            raise ParseError("vcount must be at least 1", field="vcount")
        if idiom.value_count > MAX_ENTRIES:
            raise LimitError(f"vcount is more than {MAX_ENTRIES}", field="vcount")
        if idiom.value_table + idiom.value_count * idiom.value_size - 1 > mask:
            raise ParseError("the value table runs past the end of the address space", field="values")
    if idiom.first_case + max(idiom.count, idiom.value_count) - 1 > MAX_CASE:
        raise ParseError("the last case value (first plus the number of cases, minus 1) must fit in a signed 64-bit "
                         "integer", field="first")
    if idiom.kind == "slot":
        length = idiom.count * idiom.stride
    else:
        length = (idiom.count - 1) * idiom.element_stride + idiom.field_offset + idiom.entry_size
    if length > MAX_TABLE_BYTES:
        raise LimitError(f"the table spans {length} bytes, more than {MAX_TABLE_BYTES}", field="count")
    if idiom.table + length - 1 > mask:
        raise ParseError("the table runs past the end of the address space", field="table")
    return idiom


def format_idiom(idiom: Idiom) -> str:
    """The canonical one-line text of ``idiom``; ``parse_idiom(format_idiom(i)) == i``."""
    if idiom.base_mode == "explicit":
        base = f"base={idiom.base:#x}"
    else:
        base = f"base={idiom.base_mode}"
    parts = [f"table={idiom.table:#x}", f"count={idiom.count}", f"size={idiom.entry_size}",
             "signed" if idiom.signed else "unsigned", f"kind={idiom.kind}", base, f"shift={idiom.shift}"]
    if idiom.subtract:
        parts.append("sub")
    if idiom.stride:
        parts.append(f"stride={idiom.stride}")
    if idiom.field_offset:
        parts.append(f"offset={idiom.field_offset}")
    parts.append(f"first={idiom.first_case}")
    if idiom.default is not None:
        parts.append(f"default={idiom.default:#x}")
    if idiom.value_table is not None:
        parts += [f"values={idiom.value_table:#x}", f"vsize={idiom.value_size}", f"vcount={idiom.value_count}"]
    return " ".join(parts)


def rebase_idiom(idiom: Idiom, delta: int, mask: int = U64) -> Idiom:
    """``idiom`` with every address moved by ``delta`` (the view was rebased)."""
    if not delta:
        return idiom
    return replace(idiom, table=(idiom.table + delta) & mask,
                   base=(idiom.base + delta) & mask if idiom.base_mode == "explicit" else idiom.base,
                   default=None if idiom.default is None else (idiom.default + delta) & mask,
                   value_table=None if idiom.value_table is None else (idiom.value_table + delta) & mask)


def table_extent(idiom: Idiom) -> Optional[Tuple[int, int]]:
    """``(start, length)`` of the bytes the table entries are read from (``None`` for instruction slots)."""
    if idiom.kind == "slot":
        return None
    return idiom.table, (idiom.count - 1) * idiom.element_stride + idiom.field_offset + idiom.entry_size


def value_extent(idiom: Idiom) -> Optional[Tuple[int, int]]:
    """``(start, length)`` of the value table, if the idiom has one."""
    if idiom.value_table is None:
        return None
    return idiom.value_table, idiom.value_count * idiom.value_size


# --------------------------------------------------------------------------- dialog fields


@dataclass(frozen=True, slots=True)
class FieldSpec:
    """One field of the Specify Switch Idiom dialog: ``kind`` is address, integer, choice or checkbox."""

    key: str
    prompt: str
    kind: str
    choices: Tuple[str, ...] = ()


_SIZE_CHOICES = ("1", "2", "4", "8")
_VALUE_SIZE_CHOICES = ("1", "2", "4")
FORM_FIELDS = (
    FieldSpec("table", "Table address", "address"),
    FieldSpec("count", "Entry count", "integer"),
    FieldSpec("size", "Entry size in bytes", "choice", _SIZE_CHOICES),
    FieldSpec("signed", "Signed entries", "checkbox"),
    FieldSpec("kind", "Entry kind", "choice", ("absolute target address", "offset from a base",
                                               "element is an instruction")),
    FieldSpec("base", "Base of the offsets", "choice", ("table address", "explicit base address",
                                                        "jump address plus the PC offset")),
    FieldSpec("explicit_base", "Explicit base address", "address"),
    FieldSpec("shift", "Shift entries left by (bits)", "integer"),
    FieldSpec("subtract", "Subtract entries from the base", "checkbox"),
    FieldSpec("stride", "Element stride in bytes (0: the entry size)", "integer"),
    FieldSpec("offset", "Entry offset inside an element", "integer"),
    FieldSpec("first", "First case value", "integer"),
    FieldSpec("default", "Default target (0: none)", "address"),
    FieldSpec("values", "Value table address (0: none)", "address"),
    FieldSpec("vsize", "Value table entry size in bytes", "choice", _VALUE_SIZE_CHOICES),
    FieldSpec("vcount", "Value table entry count", "integer"),
)


def fields_from_idiom(idiom: Optional[Idiom], defaults: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """The value of every :data:`FORM_FIELDS` key for ``idiom`` (choices as indexes).

    Without an idiom, ``defaults`` (field key to value) fill in what is known.
    """
    values: Dict[str, Any] = {"table": 0, "count": 1, "size": _SIZE_CHOICES.index("4"), "signed": False, "kind": 0,
                              "base": 0, "explicit_base": 0, "shift": 0, "subtract": False, "stride": 0, "offset": 0,
                              "first": 0, "default": 0, "values": 0, "vsize": 0, "vcount": 0}
    if idiom is not None:
        values.update(table=idiom.table, count=idiom.count, size=_SIZE_CHOICES.index(str(idiom.entry_size)),
                      signed=idiom.signed, kind=KINDS.index(idiom.kind), base=BASE_MODES.index(idiom.base_mode),
                      explicit_base=idiom.base, shift=idiom.shift, subtract=idiom.subtract, stride=idiom.stride,
                      offset=idiom.field_offset, first=idiom.first_case,
                      default=idiom.default if idiom.default is not None else 0,
                      values=idiom.value_table if idiom.value_table is not None else 0,
                      vsize=_VALUE_SIZE_CHOICES.index(str(idiom.value_size)), vcount=idiom.value_count)
    elif defaults:
        for key, value in defaults.items():
            if key in values:
                values[key] = value
    return values


def _field(values: Mapping[str, Any], key: str, kind: str) -> Any:
    value = values.get(key)
    if kind == "checkbox":
        if not isinstance(value, (bool, int)):
            raise ParseError(f"the field {key} has no answer", field=key)
        return bool(value)
    if not _is_int(value):
        raise ParseError(f"the field {key} needs a number", field=key)
    return value


def idiom_from_fields(values: Mapping[str, Any], arch: Optional[ArchInfo] = None,
                      max_entries: int = MAX_ENTRIES) -> Idiom:
    """The idiom the dialog answers in ``values`` describe (see :data:`FORM_FIELDS`), checked.

    Fields that do not apply to the chosen kind (the base and subtraction of
    an absolute table, for example) are ignored rather than refused.
    """
    got = {spec.key: _field(values, spec.key, spec.kind) for spec in FORM_FIELDS}

    def choice(key: str, options: Tuple[str, ...]) -> str:
        index = got[key]
        if not 0 <= index < len(options):
            raise ParseError(f"the field {key} has no valid choice", field=key)
        return options[index]

    kind = choice("kind", KINDS)
    base_mode = choice("base", BASE_MODES)
    for key in ("count", "shift", "stride", "offset"):
        if got[key] < 0:
            raise ParseError(f"{key} cannot be negative", field=key)
    relative = kind == "relative"
    values_address = got["values"] or None
    idiom = Idiom(
        table=got["table"], count=got["count"], entry_size=int(choice("size", _SIZE_CHOICES)), signed=got["signed"],
        kind=kind, base_mode=base_mode if relative else "table",
        base=got["explicit_base"] if relative and base_mode == "explicit" else 0,
        shift=got["shift"], subtract=got["subtract"] and relative, stride=got["stride"], field_offset=got["offset"],
        first_case=got["first"], default=got["default"] or None, value_table=values_address,
        value_size=int(choice("vsize", _VALUE_SIZE_CHOICES)) if values_address is not None else 1,
        value_count=got["vcount"] if values_address is not None else 0)
    return check_idiom(idiom, arch, max_entries)
