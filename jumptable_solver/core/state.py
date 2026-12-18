"""The per-view record of applied idioms, stored as a versioned JSON string in the view's metadata.

Format::

    {"format": "jumptable-solver-state", "version": 1, "start": <view start when written>,
     "sites": {"<arch>@<offset from the view start>": {"idiom": "<idiom text>", "origin": "manual" | "repair",
                                                      "targets": [<applied raw targets>],
                                                      "auto": [<Binary Ninja's own targets kept>]}}}

Site keys are offsets from the view start, and addresses inside an entry are
moved by the difference between the stored start and the current one, so the
record survives a rebase.  The text never exceeds 8 MiB: when it would, the
informational ``targets`` lists are left out (stored empty), and when even
that is too much, :func:`encode_state` refuses.  The writer keeps every cap of
the reader, so a text :func:`encode_state` returns always decodes: a
``targets`` list longer than the reader takes is stored empty, and an entry
the reader would refuse (such as an ``auto`` list over that length) makes
:func:`encode_state` refuse rather than write a state that loses every site.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from .errors import LimitError, ParseError, poll
from .idiom import check_idiom, format_idiom, parse_idiom, rebase_idiom
from .model import CANCEL_POLL, MAX_ENTRIES, MAX_SITES, MAX_STATE_TEXT, ORIGINS, U64, Idiom

__all__ = ["FORMAT", "STATE_KEY", "VERSION", "StateEntry", "decode_state", "encode_state", "site_key"]

STATE_KEY = "jumptable_solver.state"
FORMAT = "jumptable-solver-state"
VERSION = 1
_MAX_ARCH_NAME = 64
_OFFSET = re.compile(r"0x[0-9a-f]{1,16}\Z")
#: Longest JSON integer literal accepted (a 64-bit value has at most 20 digits and a sign).
_MAX_DIGITS = 21
_SEPARATORS = (",", ":")


@dataclass(frozen=True, slots=True)
class StateEntry:
    """One applied idiom: ``offset`` is the jump's offset from the view start, addresses are absolute."""

    arch: str
    offset: int
    idiom: Idiom
    origin: str
    targets: Tuple[int, ...] = ()
    auto: Tuple[int, ...] = ()


def site_key(arch: str, offset: int) -> str:
    return f"{arch}@{offset:#x}"


def _address(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= U64


def _check_entry(entry: Any) -> None:
    """Raise unless :func:`decode_state` reads ``entry`` back (LimitError for a kept-target list over its cap)."""
    if not isinstance(entry, StateEntry):
        raise TypeError("only StateEntry objects can be stored")
    if not isinstance(entry.arch, str) or not 1 <= len(entry.arch) <= _MAX_ARCH_NAME:
        raise ParseError("a site to store has an invalid architecture name")
    if not _address(entry.offset):
        raise ParseError("a site to store has an invalid offset")
    if entry.origin not in ORIGINS:
        raise ParseError("a site to store has an unknown origin")
    check_idiom(entry.idiom)
    if len(entry.auto) > MAX_ENTRIES + 1:
        raise LimitError(f"a site to store keeps more than {MAX_ENTRIES + 1} of Binary Ninja's targets")
    if not all(_address(value) for value in entry.auto):
        raise ParseError("a site to store has an invalid kept target")


def _site(entry: StateEntry, with_targets: bool) -> Dict[str, Any]:
    """The stored form of one site; the informational ``targets`` list is left empty when it is not wanted or the
    reader would refuse it (longer than it takes, or with a value that is not an address)."""
    targets = entry.targets
    keep = with_targets and len(targets) <= MAX_ENTRIES + 1 and all(_address(value) for value in targets)
    return {"idiom": format_idiom(entry.idiom), "origin": entry.origin, "targets": list(targets) if keep else [],
            "auto": list(entry.auto)}


def _pieces(sites: Dict[str, StateEntry], with_targets: bool, budget: int) -> Optional[List[str]]:
    """The text of each site (``"key":{...}``) in key order, each dumped on its own; ``None`` as soon as they
    (with a separator each) pass ``budget`` characters."""
    pieces: List[str] = []
    total = 0
    for key in sorted(sites):
        piece = json.dumps(key) + ":" + json.dumps(_site(sites[key], with_targets), sort_keys=True,
                                                   separators=_SEPARATORS)
        total += len(piece) + 1
        if total > budget:
            return None
        pieces.append(piece)
    return pieces


def encode_state(entries: Iterable[StateEntry], start: int, *, limit: int = MAX_STATE_TEXT) -> str:
    """The JSON text of ``entries`` for a view that starts at ``start``, at most ``limit`` characters (and never
    more than :data:`~.model.MAX_STATE_TEXT`); :func:`decode_state` reads every text it returns.

    Over the limit the applied ``targets`` lists are stored empty (they are
    only informational); when the text is still too long, LimitError is
    raised and nothing should be stored.  An entry the reader would refuse
    raises ParseError (LimitError for more kept targets than it takes).
    Each site is dumped on its own and the work stops as soon as the sites
    pass the limit, so no single call builds more than about one site's
    text beyond it; the result is the same text as one ``json.dumps`` of
    the whole state with sorted keys and compact separators.
    """
    if not _address(start):
        raise ValueError("start must be an address")
    listed = list(entries)
    if len(listed) > MAX_SITES:
        raise LimitError(f"more than {MAX_SITES} sites cannot be stored")
    limit = min(limit, MAX_STATE_TEXT)
    sites: Dict[str, StateEntry] = {}
    for entry in listed:
        _check_entry(entry)
        sites[site_key(entry.arch, entry.offset)] = entry
    frame = json.dumps({"format": FORMAT, "version": VERSION, "start": start, "sites": {}}, sort_keys=True,
                       separators=_SEPARATORS)
    head, _sites, tail = frame.partition('"sites":{}')
    for with_targets in (True, False):
        pieces = _pieces(sites, with_targets, limit - len(frame) + 1)
        if pieces is not None:
            text = head + '"sites":{' + ",".join(pieces) + "}" + tail
            if len(text) <= limit:
                return text
    raise LimitError(f"the state would be larger than {limit} characters")


def _int(value: Any, what: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value <= U64:
        raise ParseError(f"the stored state has an invalid {what}")
    return value


def _addresses(value: Any, what: str, delta: int) -> Tuple[int, ...]:
    if not isinstance(value, list) or len(value) > MAX_ENTRIES + 1:
        raise ParseError(f"the stored state has an invalid {what} list")
    return tuple((_int(item, what) + delta) & U64 for item in value)


def _parse_int(text: str) -> int:
    if len(text) > _MAX_DIGITS:
        raise ParseError("the stored state has a number that is too long")
    return int(text)


def _no_constant(text: str) -> Any:
    raise ParseError(f"the stored state has the non-number {text[:16]}")


def decode_state(text: Any, *, start: int = 0,
                 should_cancel: Optional[Callable[[], bool]] = None) -> Tuple[StateEntry, ...]:
    """The entries stored in ``text`` with their addresses moved to a view that now starts at ``start``.

    Anything but a well-formed state of this format and version raises
    :class:`~.errors.ParseError` (callers treat that as an empty state and
    log a warning): wrong types, unknown origins, idioms that do not parse
    or that no longer fit the address space once moved, integer literals
    longer than 21 characters, more than :data:`~.model.MAX_SITES` sites,
    text over 8 MiB, or JSON that is malformed or nested too deeply.
    ``should_cancel`` is asked every :data:`~.model.CANCEL_POLL` sites.
    """
    if not isinstance(text, str):
        raise ParseError("the stored state is not a JSON string")
    if len(text) > MAX_STATE_TEXT:
        raise LimitError(f"the stored state is larger than {MAX_STATE_TEXT} characters")
    try:
        data = json.loads(text, parse_int=_parse_int, parse_constant=_no_constant)
    except (ValueError, RecursionError) as exc:
        raise ParseError(f"the stored state is not valid JSON ({type(exc).__name__})") from None
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise ParseError("the stored state has another format")
    version = data.get("version")
    if not isinstance(version, int) or isinstance(version, bool) or not 1 <= version <= VERSION:
        raise ParseError("the stored state has an unsupported version")
    stored_start = _int(data.get("start"), "view start")
    if not isinstance(start, int) or isinstance(start, bool) or not 0 <= start <= U64:
        raise ValueError("start must be an address")
    delta = start - stored_start
    sites = data.get("sites")
    if not isinstance(sites, dict):
        raise ParseError("the stored state has no site table")
    if len(sites) > MAX_SITES:
        raise LimitError(f"the stored state has more than {MAX_SITES} sites")
    entries: List[StateEntry] = []
    for index, (key, value) in enumerate(sites.items()):
        if index % CANCEL_POLL == 0:
            poll(should_cancel, "cancelled while reading the stored state")
        arch, sep, offset_text = key.rpartition("@")
        if not sep or not arch or len(arch) > _MAX_ARCH_NAME or not _OFFSET.match(offset_text):
            raise ParseError("the stored state has an invalid site key")
        offset = int(offset_text[2:], 16)
        if not isinstance(value, dict):
            raise ParseError("the stored state has an invalid site entry")
        idiom_text = value.get("idiom")
        if not isinstance(idiom_text, str):
            raise ParseError("the stored state has a site without an idiom")
        try:
            idiom = parse_idiom(idiom_text)
        except ParseError as exc:
            raise ParseError(f"the stored state has an invalid idiom ({exc.message})") from None
        origin = value.get("origin")
        if origin not in ORIGINS:
            raise ParseError("the stored state has an unknown origin")
        moved = rebase_idiom(idiom, delta)
        try:
            check_idiom(moved)
        except ParseError as exc:
            raise ParseError(f"the stored state has an idiom that does not fit after the rebase ({exc.message})") \
                from None
        entries.append(StateEntry(arch, offset, moved, origin,
                                  _addresses(value.get("targets", []), "target", delta),
                                  _addresses(value.get("auto", []), "kept target", delta)))
    return tuple(entries)
