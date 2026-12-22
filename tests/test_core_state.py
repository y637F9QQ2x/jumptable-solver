from __future__ import annotations

import dataclasses
import json

import pytest

from jumptable_solver.core import state
from jumptable_solver.core.errors import LimitError, ParseError
from jumptable_solver.core.idiom import format_idiom, parse_idiom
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


def _one_shot(entries, start, with_targets=True) -> str:
    """The text one json.dumps of the whole state gives (what encode_state wrote before it dumped site by site)."""
    sites = {site_key(e.arch, e.offset): {"idiom": format_idiom(e.idiom), "origin": e.origin,
                                          "targets": list(e.targets) if with_targets else [], "auto": list(e.auto)}
             for e in entries}
    return json.dumps({"format": FORMAT, "version": VERSION, "start": start, "sites": sites}, sort_keys=True,
                      separators=(",", ":"))


def test_the_text_is_the_same_as_one_dump_of_the_whole_state():
    states = [
        [],
        [entry()],
        [entry(offset=0x20), entry(arch="thumb2", offset=0x10, origin="repair", targets=(), auto=()),
         entry(arch="\u00e9arm\u2603", offset=0xFFFFFFFFFFFFFFFF), entry(arch="a@b", offset=0)],
        [entry(offset=i, targets=tuple(range(i)), auto=(i,)) for i in range(40, 0, -1)],
        [entry(offset=1), entry(offset=1, origin="repair")],  # the same site twice: the last one is stored
    ]
    for entries in states:
        for start in (0, 0x400000, (1 << 64) - 1):
            text = encode_state(entries, start)
            assert text == _one_shot(entries, start)
            assert set(decode_state(text, start=start)) == set({site_key(e.arch, e.offset): e for e in entries}.values())
    big = [entry(offset=i, targets=tuple(range(0x401000, 0x401000 + 500))) for i in range(10)]
    compact = encode_state(big, 0, limit=len(_one_shot(big, 0)) - 1)
    assert compact == _one_shot(big, 0, with_targets=False)


def test_every_stored_text_decodes_even_with_target_lists_over_the_readers_cap():
    over = tuple(range(0x500000, 0x500000 + 65538))  # one more than the reader takes
    entries = [entry(offset=0x10, targets=over, auto=(1, 2)), entry(offset=0x20, targets=(0x401000,), auto=())]
    text = encode_state(entries, 0x400000)
    first, second = sorted(decode_state(text, start=0x400000), key=lambda e: e.offset)
    assert (first.offset, first.targets, first.auto) == (0x10, (), (1, 2))
    assert (second.offset, second.targets) == (0x20, (0x401000,))
    exact = encode_state([entry(targets=over[:65537])], 0)
    assert len(decode_state(exact)[0].targets) == 65537  # at the cap: kept
    odd = encode_state([entry(targets=(0x401000, -1)), entry(offset=1, targets=(True,))], 0)
    assert [e.targets for e in decode_state(odd)] == [(), ()]  # values the reader refuses: the list is left out


def test_entries_the_reader_would_refuse_are_not_stored(monkeypatch):
    with pytest.raises(LimitError, match="65537"):
        encode_state([entry(auto=tuple(range(65538)))], 0)
    assert len(decode_state(encode_state([entry(auto=tuple(range(65537)))], 0))[0].auto) == 65537
    for bad in (entry(arch=""), entry(arch="x" * 65), entry(arch=None), entry(offset=-1), entry(offset=1 << 64),
                entry(origin="magic"), entry(auto=(-1,)), entry(auto=(1 << 64,)), entry(auto=(False,)),
                entry(idiom=dataclasses.replace(IDIOM, count=0))):
        with pytest.raises(ParseError):
            encode_state([entry(offset=5), bad], 0)
    assert len(encode_state([entry(arch="x" * 64)], 0)) > 0
    with pytest.raises(TypeError):
        encode_state(["not an entry"], 0)
    for start in (-1, 1 << 64, "0", True):
        with pytest.raises(ValueError):
            encode_state([entry()], start)
    # A limit over what the reader takes is capped at it: the reader's own limit, made small here.
    compact = _one_shot([entry()], 0, with_targets=False)
    monkeypatch.setattr(state, "MAX_STATE_TEXT", len(compact))
    assert encode_state([entry()], 0, limit=1 << 30) == compact


def test_the_targets_are_dropped_without_dumping_the_whole_state(monkeypatch):
    # Fifty sites whose target lists make the full state about 5 times the limit: the text without them is stored,
    # and the targets are dumped one site at a time, only until they pass the limit.
    big = [entry(offset=i, targets=tuple(range(0x10000000 + i, 0x10000000 + i + 400))) for i in range(50)]
    full = _one_shot(big, 0)
    limit = len(full) // 5
    piece = max(len(json.dumps(e.targets)) for e in big) + 200  # one site's text, with room for its other fields
    dumps = []
    real = json.dumps

    def recording(obj, *args, **kwargs):
        text = real(obj, *args, **kwargs)
        dumps.append((len(text), isinstance(obj, dict) and bool(obj.get("targets"))))
        return text

    monkeypatch.setattr(json, "dumps", recording)
    text = encode_state(big, 0, limit=limit)
    monkeypatch.undo()
    assert text == _one_shot(big, 0, with_targets=False) and len(text) <= limit
    assert all(e.targets == () for e in decode_state(text))
    assert max(size for size, _targets in dumps) <= piece < limit
    assert sum(size for size, targets in dumps if targets) <= limit + piece  # stopped once past the limit
    assert len(full) > 4 * limit


# --------------------------------------------------------------------------- read_state: one bad site is skipped


def test_read_state_skips_only_the_bad_sites_and_lists_them():
    data = json.loads(encode_state([entry(), entry(offset=0x2000)], 0x1000))
    data["sites"]["x86_64@0x2000"]["origin"] = "bogus"
    data["sites"]["nokey"] = {"idiom": "count=1"}
    data["sites"]["arm@0x10"] = {"idiom": "count=1", "origin": "manual"}
    read = state.read_state(json.dumps(data), start=0x1000)
    assert [e.offset for e in read.entries] == [0x1050] and read.start == 0x1000
    assert {site.key: site.reason for site in read.rejected} == {
        "x86_64@0x2000": "the stored state has an unknown origin", "nokey": "the stored state has an invalid site key",
        "arm@0x10": "the stored state has an invalid idiom (table= is required)"}
    assert read.rejected[0].value == data["sites"]["x86_64@0x2000"]  # kept as stored
    assert sum(read.reasons().values()) == 3
    with pytest.raises(ParseError, match="unknown origin"):  # the strict reader still refuses the whole state
        decode_state(json.dumps(data), start=0x1000)


@pytest.mark.parametrize("change", [
    lambda d: d.update(format="other"), lambda d: d.update(version=2), lambda d: d.update(start=-1),
    lambda d: d.update(sites=[]),
])
def test_read_state_still_refuses_a_bad_frame(change):
    with pytest.raises(ParseError):
        state.read_state(_broken(change), start=0x1000)
    with pytest.raises(ParseError):
        state.read_state(b"{}")


def test_read_state_checks_the_rebased_idiom_against_the_address_size():
    wide = entry(arch="x86", offset=0x10, idiom=parse_idiom("table=0xfffff000 count=1"))
    text = encode_state([wide, entry(arch="x86", offset=0x20, idiom=parse_idiom("table=0x1000 count=1"))], 0)
    read = state.read_state(text, start=0x2000, address_size=4)  # 0xfffff000 + 0x2000 needs 33 bits
    assert [e.offset for e in read.entries] == [0x20]
    assert [(s.key, s.reason) for s in read.rejected] == [("x86@0x10", "idioms that do not fit the view's 32-bit "
                                                                        "addresses")]
    assert len(state.read_state(text, start=0x2000).entries) == 2  # 64-bit addresses: both fit
    assert len(decode_state(text, start=0x2000)) == 2


def test_encode_state_writes_unreadable_sites_back_unchanged():
    data = json.loads(encode_state([entry(), entry(offset=0x2000)], 0x1000))
    data["sites"]["x86_64@0x2000"]["origin"] = "bogus"
    bad = data["sites"]["x86_64@0x2000"]
    read = state.read_state(json.dumps(data), start=0x1000)
    text = encode_state(list(read.entries) + [entry(offset=0x3000)], 0x1000, keep=read)
    again = state.read_state(text, start=0x1000)
    assert sorted(e.offset for e in again.entries) == [0x1050, 0x3000]
    assert [(s.key, s.value) for s in again.rejected] == [("x86_64@0x2000", bad)]  # not erased
    replaced = encode_state([entry(offset=0x2000)], 0x1000, keep=read)  # a new entry under the same key wins
    assert state.read_state(replaced, start=0x1000).rejected == ()
    assert encode_state([entry()], 0x1000, keep=state.StateRead()) == encode_state([entry()], 0x1000)


def test_encode_state_refuses_to_move_or_lose_unreadable_sites():
    data = json.loads(encode_state([entry()], 0x1000))
    data["sites"]["x86_64@0x2000"] = {"idiom": "nonsense", "origin": "manual"}
    read = state.read_state(json.dumps(data), start=0x5000)  # the view was rebased since
    with pytest.raises(ParseError, match="another view start"):
        encode_state(read.entries, 0x5000, keep=read)
    odd = state.StateRead((), (state.RejectedSite("x@0x1", object(), "odd"),), 0)
    with pytest.raises(ParseError, match="cannot be stored again"):
        encode_state([], 0, keep=odd)
    with pytest.raises(TypeError):
        encode_state([], 0, keep=state.StateRead((), ("x@0x1",), 0))
    full = state.StateRead((), tuple(state.RejectedSite(f"x@{i:#x}", {}, "odd") for i in range(MAX_SITES)), 0)
    with pytest.raises(LimitError):
        encode_state([entry()], 0, keep=full)
    with pytest.raises(LimitError):
        encode_state([], 0, keep=full, limit=100)
