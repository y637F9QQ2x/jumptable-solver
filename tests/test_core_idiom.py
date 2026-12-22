from __future__ import annotations

import dataclasses
import random

import pytest

from jumptable_solver.core.errors import LimitError, ParseError
from jumptable_solver.core.idiom import (FORM_FIELDS, check_idiom, fields_from_idiom, format_idiom, idiom_from_fields,
                                         parse_idiom, rebase_idiom, table_extent, value_extent)
from jumptable_solver.core.model import MAX_ENTRIES, MAX_TABLE_BYTES, Idiom, arch_profile

from tables import ARM, THUMB, X64, X86

CANONICAL = "table=0x401000 count=32 size=4 signed kind=relative base=table shift=0 first=0 default=0x401200"


def test_the_canonical_example_round_trips():
    idiom = parse_idiom(CANONICAL)
    assert idiom == Idiom(0x401000, 32, 4, True, "relative", "table", 0, 0, False, 0, 0, 0, 0x401200)
    assert format_idiom(idiom) == CANONICAL


def test_every_key_and_flag():
    idiom = parse_idiom("TABLE=0x10, count=3 size=2 unsigned kind=RELATIVE base=0x20 shift=8 sub stride=4 "
                        "offset=2 first=-5 default=0x30 values=0x40 vsize=2 vcount=7")
    assert idiom == Idiom(0x10, 3, 2, False, "relative", "explicit", 0x20, 8, True, 4, 2, -5, 0x30, 0x40, 2, 7)
    text = format_idiom(idiom)
    assert text == ("table=0x10 count=3 size=2 unsigned kind=relative base=0x20 shift=8 sub stride=4 offset=2 "
                    "first=-5 default=0x30 values=0x40 vsize=2 vcount=7")
    assert parse_idiom(text) == idiom
    assert parse_idiom("table=16 count=1").table == 16
    assert parse_idiom("table=1 count=1 base=pc kind=relative", arch=ARM).base_mode == "pc"


def test_presets():
    tbb = parse_idiom("tbb count=5", source=0x8100, arch=THUMB)
    assert (tbb.table, tbb.entry_size, tbb.signed, tbb.shift, tbb.kind, tbb.base_mode) == \
        (0x8104, 1, False, 1, "relative", "pc")
    tbh = parse_idiom("tbh count=3 table=0x9000 signed", arch=THUMB)
    assert (tbh.table, tbh.entry_size, tbh.signed) == (0x9000, 2, True)
    assert parse_idiom("tbb count=2", source=0x100, arch=ARM).table == 0x108
    with pytest.raises(ParseError, match="needs table="):
        parse_idiom("tbb count=5")
    with pytest.raises(ParseError, match="needs table="):
        parse_idiom("tbb count=5", source=0x10, arch=X64)


@pytest.mark.parametrize("text, message", [
    ("", "empty"),
    ("   ", "empty"),
    ("count=3", "table= is required"),
    ("table=0x10", "count= is required"),
    ("table=0x10 count=3 colour=red", "unknown key"),
    ("table=0x10 count=3 table=0x20", "given twice"),
    ("table=0x10 count=", "needs a value"),
    ("table=0x10 count=3 banana", "unknown word"),
    ("table=0x10 count=3 sub sub kind=relative", "given twice"),
    ("table=0x10 count=3 signed unsigned", "contradict"),
    ("table=0x10 count=3 tbb tbh", "contradict"),
    ("table=0x10 count=0", "at least 1"),
    ("table=0x10 count=-1", "decimal or 0x"),
    ("table=0x10 count=1e3", "decimal or 0x"),
    ("table=0x10 count=0x1_0", "decimal or 0x"),
    ("table=0x10 count=3 size=3", "size must be"),
    ("table=0x10 count=3 kind=pointer", "kind= is absolute"),
    ("table=0x10 count=3 shift=9", "shift must be"),
    ("table=0x10 count=3 stride=5000", "stride must be"),
    ("table=0x10 count=3 offset=4", "offset= needs stride="),
    ("table=0x10 count=3 stride=4 offset=4", "at least offset= plus size="),
    ("table=0x10 count=3 kind=slot", "kind=slot needs stride="),
    ("table=0x10 count=3 base=0x20", "kind=relative only"),
    ("table=0x10 count=3 sub", "kind=relative only"),
    ("table=0x10 count=3 vsize=2", "need values="),
    ("table=0x10 count=3 values=0x20 vsize=8 vcount=1", "vsize must be"),
    ("table=0x10 count=3 values=0x20", "vcount must be"),
    ("table=0x10 count=3 first=-0x8000000000000001", "first must fit"),
])
def test_errors_name_the_problem(text, message):
    with pytest.raises(ParseError, match=message):
        parse_idiom(text)


def test_errors_name_the_field():
    with pytest.raises(ParseError) as info:
        parse_idiom("table=0x10 count=3 size=3")
    assert info.value.field == "size"
    with pytest.raises(ParseError) as info:
        parse_idiom("table=zz count=1")
    assert info.value.field == "table" and "'zz'" in info.value.message
    with pytest.raises(ParseError) as info:
        parse_idiom("table=\x00" + "z" * 40 + " count=1")
    assert "?" in info.value.message and "..." in info.value.message


def test_limits():
    with pytest.raises(LimitError):
        parse_idiom("table=0x10 count=1 " + "x" * 1024)
    with pytest.raises(LimitError):
        parse_idiom(" ".join(["sub"] * 33))
    with pytest.raises(LimitError):
        parse_idiom("table=0x10 count=99999999999999999999")
    with pytest.raises(LimitError):
        parse_idiom("table=99999999999999999999 count=1")
    with pytest.raises(LimitError):
        parse_idiom(f"table=0x10 count={MAX_ENTRIES + 1}")
    with pytest.raises(LimitError):
        parse_idiom("table=0x10 count=1 values=0x20 vcount=65537")
    with pytest.raises(LimitError):
        parse_idiom("table=0x10 count=2000 size=8 stride=4096")
    with pytest.raises(LimitError):
        parse_idiom("table=0x10 count=2000 kind=slot stride=4096")
    assert parse_idiom(f"table=0x10 count={MAX_ENTRIES} size=8").count == MAX_ENTRIES
    with pytest.raises(LimitError):
        check_idiom(parse_idiom("table=0x10 count=100"), X64, 99)


def test_architecture_checks():
    with pytest.raises(ParseError, match="32-bit address space"):
        parse_idiom("table=0x100000000 count=1", arch=X86)
    with pytest.raises(ParseError, match="known PC offset"):
        parse_idiom("table=0x10 count=1 kind=relative base=pc", arch=X64)
    with pytest.raises(ParseError, match="past the end"):
        parse_idiom("table=0xfffffffe count=2 size=4", arch=X86)
    with pytest.raises(ParseError, match="value table runs past"):
        parse_idiom("table=0x10 count=1 values=0xffffffff vcount=2", arch=X86)
    with pytest.raises(ParseError, match="default target"):
        parse_idiom("table=0x10 count=1 default=0x100000000", arch=X86)
    with pytest.raises(ParseError, match="base address"):
        parse_idiom("table=0x10 count=1 kind=relative base=0x100000000", arch=X86)


def test_check_idiom_refuses_hand_made_nonsense():
    good = Idiom(0x10, 1)
    for change, message in ((dict(count=True), "at least 1"), (dict(entry_size=True), "size must"),
                            (dict(signed=1), "flags"), (dict(base_mode="gp"), "base must"),
                            (dict(kind="relative", base=5), "needs base="), (dict(first_case=1.5), "first must"),
                            (dict(value_table=0x20, value_size=True, value_count=1), "vsize must"),
                            (dict(value_table=0x20, value_count=True), "vcount must"),
                            (dict(table=-1), "address space")):
        with pytest.raises(ParseError, match=message):
            check_idiom(dataclasses.replace(good, **change))
    with pytest.raises(TypeError):
        check_idiom("table=0x10 count=1")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        check_idiom(good, None, 0)
    assert check_idiom(good) is good


def _random_idiom(rng: random.Random) -> Idiom:
    kind = rng.choice(("absolute", "relative", "slot"))
    size = rng.choice((1, 2, 4, 8))
    stride = 0
    offset = 0
    if kind == "slot":
        stride = rng.randint(1, 64)
        offset = rng.randint(0, stride - 1) if rng.random() < 0.5 else 0
    elif rng.random() < 0.3:
        stride = rng.randint(size, 64)
        offset = rng.randint(0, stride - size)
    base_mode = rng.choice(("table", "explicit")) if kind == "relative" else "table"
    values = rng.random() < 0.3
    return Idiom(table=rng.randint(0, 1 << 40), count=rng.randint(1, 4096), entry_size=size,
                 signed=rng.random() < 0.5, kind=kind, base_mode=base_mode,
                 base=rng.randint(0, 1 << 48) if base_mode == "explicit" else 0, shift=rng.randint(0, 8),
                 subtract=kind == "relative" and rng.random() < 0.3, stride=stride, field_offset=offset,
                 first_case=rng.randint(-(1 << 63), 1 << 40), default=rng.choice((None, rng.randint(0, 1 << 48))),
                 value_table=rng.randint(0, 1 << 40) if values else None,
                 value_size=rng.choice((1, 2, 4)) if values else 1, value_count=rng.randint(1, 4096) if values else 0)


def test_round_trip_of_random_valid_idioms():
    rng = random.Random(20261216)
    for _ in range(500):
        idiom = check_idiom(_random_idiom(rng))
        assert parse_idiom(format_idiom(idiom)) == idiom


def test_extents_and_rebasing():
    idiom = parse_idiom("table=0x1000 count=4 size=8 stride=16 offset=8 values=0x2000 vsize=2 vcount=5")
    assert table_extent(idiom) == (0x1000, 3 * 16 + 8 + 8) and value_extent(idiom) == (0x2000, 10)
    assert table_extent(parse_idiom("table=0x1000 count=4 kind=slot stride=4")) is None
    assert value_extent(parse_idiom("table=0x1000 count=4")) is None
    moved = rebase_idiom(parse_idiom("table=0x1000 count=1 kind=relative base=0x500 default=0x600 values=0x700 "
                                     "vcount=1"), 0x10000)
    assert (moved.table, moved.base, moved.default, moved.value_table) == (0x11000, 0x10500, 0x10600, 0x10700)
    plain = parse_idiom("table=0x1000 count=1")
    assert rebase_idiom(plain, 0) is plain and rebase_idiom(plain, -0x1000).table == 0
    assert rebase_idiom(plain, 0x10).default is None and rebase_idiom(plain, 0x10).base == 0


def test_form_fields_round_trip():
    keys = [spec.key for spec in FORM_FIELDS]
    assert len(keys) == len(set(keys)) == 16
    for text, arch in ((CANONICAL, None), ("table=0x10 count=3 size=8 kind=slot stride=8", None),
                       ("table=0x10 count=3 size=2 unsigned kind=relative base=0x20 shift=2 sub first=-1 "
                        "values=0x40 vsize=4 vcount=2", None), ("tbb count=4 table=0x8104", THUMB)):
        idiom = parse_idiom(text, arch=arch)
        assert idiom_from_fields(fields_from_idiom(idiom), arch) == idiom
    defaults = fields_from_idiom(None, {"table": 0x5000, "count": 9, "unknown": 1})
    assert defaults["table"] == 0x5000 and defaults["count"] == 9 and "unknown" not in defaults
    assert fields_from_idiom(None)["size"] == 2


def test_form_fields_ignore_what_does_not_apply_and_refuse_bad_answers():
    values = fields_from_idiom(parse_idiom("table=0x10 count=3"))
    values.update(base=1, explicit_base=0x99, subtract=True)
    assert idiom_from_fields(values) == parse_idiom("table=0x10 count=3")
    values["vsize"] = 2
    assert idiom_from_fields(values).value_size == 1
    for key, bad, message in (("count", -1, "negative"), ("kind", 7, "no valid choice"), ("table", None, "number"),
                              ("signed", None, "no answer"), ("table", "0x10", "number")):
        broken = dict(values)
        broken[key] = bad
        with pytest.raises(ParseError, match=message):
            idiom_from_fields(broken)
    values["signed"] = 1
    assert idiom_from_fields(values).signed is True
    with pytest.raises(LimitError):
        idiom_from_fields(dict(values, count=100), X64, 50)


def test_absolute_and_arm_idioms_parse():
    assert parse_idiom("table=0x9000 count=3 size=4 kind=absolute", arch=ARM).kind == "absolute"
    assert parse_idiom("table=0x8104 count=1 kind=relative base=pc shift=1", arch=arch_profile("thumb2")).shift == 1
    assert MAX_TABLE_BYTES == 4 << 20


def test_case_values_are_signed_64_bit_and_fit_the_dialog():
    assert parse_idiom("table=0x10 count=1 first=9223372036854775807").first_case == (1 << 63) - 1
    assert parse_idiom("table=0x10 count=1 first=-9223372036854775808").first_case == -(1 << 63)
    with pytest.raises(ParseError, match="first must fit"):
        parse_idiom("table=0x10 count=1 first=0x8000000000000000")
    with pytest.raises(ParseError, match="first must fit"):
        check_idiom(Idiom(0x10, 1, first_case=(1 << 64) - 5))
    for value in (-(1 << 63), -5, 0, (1 << 63) - 1):
        fields = fields_from_idiom(parse_idiom(f"table=0x10 count=1 first={value}"))
        signed = ((fields["first"] + (1 << 63)) % (1 << 64)) - (1 << 63)  # what the dialog's c_longlong keeps
        assert signed == fields["first"] == value


def test_the_last_case_value_must_fit_in_a_signed_64_bit_integer():
    top = (1 << 63) - 1
    assert check_idiom(Idiom(0x1000, 3, first_case=top - 2)).first_case == top - 2
    with pytest.raises(ParseError, match="last case value") as caught:
        parse_idiom("table=0x1000 count=3 size=4 first=9223372036854775807")
    assert caught.value.field == "first"
    with pytest.raises(ParseError, match="last case value"):
        check_idiom(Idiom(0x1000, 1, first_case=top - 1, value_table=0x2000, value_count=3))
    assert check_idiom(Idiom(0x1000, 1, first_case=top - 2, value_table=0x2000, value_count=3))
    assert check_idiom(Idiom(0x1000, 3, first_case=-(1 << 63)))
