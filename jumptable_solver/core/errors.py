"""Exception types raised by the core, and the cancellation poll of long loops."""

from __future__ import annotations

from typing import Callable, Optional

__all__ = ["AnalysisCancelled", "LimitError", "ParseError", "poll"]


class ParseError(ValueError):
    """Malformed, implausible or unreadable input.

    This is the only exception the core raises for bad *data* (an idiom
    text, a stored state, table bytes, an expression tree); malformed input
    never surfaces as ``IndexError``, ``struct.error``, ``RecursionError`` or
    ``MemoryError``.  ``offset`` is the address the problem was detected at,
    if known; ``field`` names the idiom field at fault, if any.
    """

    def __init__(self, message: str, offset: Optional[int] = None, field: Optional[str] = None) -> None:
        self.message = message
        self.offset = offset
        self.field = field
        super().__init__(message if offset is None else f"{message} (at {offset:#x})")


class LimitError(ParseError):
    """A hard cap on a count, size or nesting depth was exceeded."""


class AnalysisCancelled(Exception):
    """Raised by long-running work when the caller asked it to stop."""


def poll(should_cancel: Optional[Callable[[], bool]], message: str = "cancelled") -> None:
    """Raise :class:`AnalysisCancelled` when ``should_cancel`` (if any) says so."""
    if should_cancel is not None and should_cancel():
        raise AnalysisCancelled(message)
