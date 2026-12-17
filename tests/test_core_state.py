from __future__ import annotations

import json

import pytest

from jumptable_solver.core.errors import LimitError, ParseError
from jumptable_solver.core.idiom import parse_idiom
from jumptable_solver.core.model import MAX_SITES
from jumptable_solver.core.state import FORMAT, STATE_KEY, VERSION, StateEntry, decode_state, encode_state, site_key

IDIOM = parse_idiom("table=0x402000 count=3 size=4 signed kind=relative base=table default=0x401400")


def entry(**fields) -> StateEntry:
    base = dict(arch="x86_64", offset=0x1050, idiom=IDIOM, origin="manual", targets=(0x401100, 0x401120),
                auto=(0x401100,))
    base.update(fields)
    return StateEntry(**base)


def test_round_trip():
    text = encode_state([entry(), entry(arch="thumb2", offset=0x10, origin="repair", targets=(), auto=())], 0x400000)
    data = json.loads(text)
    assert data["format"] == FORMAT and data["version"] == VERSION and data["start"] == 0x400000
    assert set(data["sites"]) == {"x86_64@0x1050", "thumb2@0x10"} and STATE_KEY == "jumptable_solver.state"
    decoded = decode_state(text, start=0x400000)
    assert set(decoded) == {entry(), entry(arch="thumb2", offset=0x10, origin="repair", targets=(), auto=())}
    assert site_key("armv7", 255) == "armv7@0xff"


def test_addresses_follow_a_rebase():
    text = encode_state([entry()], 0x400000)
    (moved,) = decode_state(text, start=0x10400000)
    assert moved.offset == 0x1050 and moved.idiom.table == 0x10402000 and moved.idiom.default == 0x10401400
    assert moved.targets == (0x10401100, 0x10401120) and moved.auto == (0x10401100,)


def test_missing_target_lists_are_empty():
    data = json.loads(encode_state([entry()], 0))
    del data["sites"]["x86_64@0x1050"]["targets"]
    del data["sites"]["x86_64@0x1050"]["auto"]
    (decoded,) = decode_state(json.dumps(data))
    assert decoded.targets == () and decoded.auto == ()


def _broken(change) -> str:
    data = json.loads(encode_state([entry()], 0x1000))
    change(data)
    return json.dumps(data)


@pytest.mark.parametrize("change, message", [
    (lambda d: d.update(format="other"), "another format"),
    (lambda d: d.update(version=2), "unsupported version"),
    (lambda d: d.update(version=True), "unsupported version"),
    (lambda d: d.update(start=-1), "view start"),
    (lambda d: d.update(start="0"), "view start"),
    (lambda d: d.update(sites=[]), "no site table"),
    (lambda d: d["sites"].update({"nokey": d["sites"]["x86_64@0x1050"]}), "site key"),
    (lambda d: d["sites"].update({"@0x10": {}}), "site key"),
    (lambda d: d["sites"].update({"x" * 65 + "@0x10": {}}), "site key"),
    (lambda d: d["sites"].update({"arm@0x1_0": {}}), "site key"),
    (lambda d: d["sites"].update({"arm@10": {}}), "site key"),
    (lambda d: d["sites"].update({"arm@0x10": []}), "site entry"),
    (lambda d: d["sites"].update({"arm@0x10": {"origin": "manual"}}), "without an idiom"),
    (lambda d: d["sites"].update({"arm@0x10": {"idiom": "count=1", "origin": "manual"}}), "invalid idiom"),
    (lambda d: d["sites"]["x86_64@0x1050"].update(origin="magic"), "unknown origin"),
    (lambda d: d["sites"]["x86_64@0x1050"].update(origin=["manual"]), "unknown origin"),
    (lambda d: d["sites"]["x86_64@0x1050"].update(targets="0x10"), "target list"),
    (lambda d: d["sites"]["x86_64@0x1050"].update(targets=[True]), "invalid target"),
    (lambda d: d["sites"]["x86_64@0x1050"].update(targets=[1 << 64]), "invalid target"),
    (lambda d: d["sites"]["x86_64@0x1050"].update(auto=[-5]), "invalid kept target"),
    (lambda d: d["sites"]["x86_64@0x1050"].update(targets=list(range(65538))), "target list"),
])
def test_malformed_states_are_refused(change, message):
    with pytest.raises(ParseError, match=message):
        decode_state(_broken(change), start=0x1000)


def test_not_json_wrong_types_and_limits():
    for text in ("", "{", "[]", "null", "\ud800", '{"format": "jumptable-solver-state"'):
        with pytest.raises(ParseError):
            decode_state(text)
    with pytest.raises(ParseError, match="not a JSON string"):
        decode_state(b"{}")
    with pytest.raises(ParseError, match="valid JSON"):
        decode_state("[" * 100000 + "]" * 100000)
    with pytest.raises(LimitError):
        decode_state(" " * (8 * 1024 * 1024 + 1))
    many = {"format": FORMAT, "version": 1, "start": 0, "sites": {f"x@{i:#x}": {} for i in range(MAX_SITES + 1)}}
    with pytest.raises(LimitError):
        decode_state(json.dumps(many))
    with pytest.raises(ValueError):
        decode_state(encode_state([], 0), start=-1)
    with pytest.raises(ParseError):
        decode_state('{"format": "jumptable-solver-state", "version": 1, "start": ' + "9" * 5000 + "}")


def test_a_rebase_that_breaks_an_idiom_refuses_the_state():
    wraps = entry(idiom=parse_idiom("table=0x800 count=1000 size=8"))
    text = encode_state([wraps], 0x1000)
    with pytest.raises(ParseError, match="after the rebase"):
        decode_state(text, start=0)
    assert decode_state(text, start=0x1000)[0].idiom.table == 0x800


def test_numbers_and_constants_json_allows_are_refused_quickly():
    data = json.loads(encode_state([entry()], 0))
    text = json.dumps(data).replace('"start": 0', '"start": ' + "1" * 300000)
    with pytest.raises(ParseError, match="valid JSON"):
        decode_state(text)
    for constant in ("NaN", "Infinity", "-Infinity"):
        with pytest.raises(ParseError, match="valid JSON"):
            decode_state(json.dumps(data).replace('"start": 0', '"start": ' + constant))
    assert len(decode_state(json.dumps(data).replace('"start": 0', '"start": 18446744073709551615'))) == 1


def test_decoding_polls_for_cancellation():
    from jumptable_solver.core.errors import AnalysisCancelled

    text = encode_state([entry(offset=i) for i in range(300)], 0)
    calls = []
    assert len(decode_state(text, should_cancel=lambda: bool(calls.append(1)))) == 300 and len(calls) == 2
    with pytest.raises(AnalysisCancelled):
        decode_state(text, should_cancel=lambda: True)


def test_the_state_written_stays_under_the_limit():
    big = [entry(offset=i, targets=tuple(range(0x401000, 0x401000 + 1000)), auto=(0x401000,)) for i in range(3)]
    full = encode_state(big, 0)
    assert len(json.loads(full)["sites"]["x86_64@0x0"]["targets"]) == 1000
    compact = encode_state(big, 0, limit=len(full) - 1)
    assert len(compact) < len(full) and all(e.targets == () and e.auto == (0x401000,)
                                            for e in decode_state(compact))
    with pytest.raises(LimitError):
        encode_state(big, 0, limit=100)
    with pytest.raises(LimitError):
        encode_state([entry(offset=i) for i in range(MAX_SITES + 1)], 0)
    # At the real limit: 15 sites with 65537 targets each would be about 9 MB; the targets are left out.
    huge = [entry(offset=i, targets=tuple(range(0x10000000, 0x10000000 + 65537))) for i in range(15)]
    text = encode_state(huge, 0)
    assert len(text) <= 8 * 1024 * 1024 and len(decode_state(text)) == 15
