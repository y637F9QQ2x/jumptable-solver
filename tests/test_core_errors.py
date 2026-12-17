from __future__ import annotations

import pytest

from jumptable_solver.core.errors import AnalysisCancelled, LimitError, ParseError, poll


def test_parse_errors_carry_their_message_offset_and_field():
    error = ParseError("x", 16, "count")
    assert str(error) == "x (at 0x10)" and error.message == "x" and error.offset == 16 and error.field == "count"
    bare = ParseError("no offset")
    assert str(bare) == "no offset" and bare.offset is None and bare.field is None


def test_the_error_hierarchy():
    assert issubclass(ParseError, ValueError) and issubclass(LimitError, ParseError)
    assert isinstance(LimitError("cap", 1), ParseError)
    assert not issubclass(AnalysisCancelled, ParseError)
    with pytest.raises(ParseError):
        raise LimitError("too many", 3)


def test_poll_raises_only_when_asked():
    poll(None)
    poll(lambda: False)
    with pytest.raises(AnalysisCancelled, match="stop now"):
        poll(lambda: True, "stop now")
