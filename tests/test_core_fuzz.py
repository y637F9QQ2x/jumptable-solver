"""Seeded fuzzing of every parser: only ParseError/LimitError may escape, results stay bounded, nothing hangs."""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import random
import time

import pytest

from jumptable_solver.core.errors import LimitError, ParseError
from jumptable_solver.core.evaluate import evaluate
from jumptable_solver.core.expr import check_tree, constants, load_extents
from jumptable_solver.core.idiom import (FORM_FIELDS, check_idiom, fields_from_idiom, format_idiom, idiom_from_fields,
                                         parse_idiom)
from jumptable_solver.core.model import (CANCEL_POLL, MAX_CANDIDATES, MAX_CONSTANTS, MAX_ENTRIES, MAX_EXPR_NODES,
                                         MAX_SHAPE_DECODES, ExprNode, Idiom, LoadExtent, ResolvedSite, Segment,
                                         SegmentMap, Site, TableVar, VRange)
from jumptable_solver.core.reader import READ_SIZES, ByteReader
from jumptable_solver.core.shapes import candidates, fit, suggest
from jumptable_solver.core.state import StateEntry, decode_state, encode_state, site_key
from jumptable_solver.core.truncation import check_truncation, plan

from tables import AARCH64, ARM, FIXTURES, THUMB, X64, X86, pack

#: CPU-time budgets (time.process_time: other processes' load cannot stretch them).  They are algorithmic-regression
#: guards, not benchmarks.  CASE_BUDGET is the denial-of-service guarantee: no single input, random or crafted
#: against the caps (``test_crafted_worst_cases_stay_within_the_case_budget``), may take longer.  The slowest
#: crafted input takes about 1 s under coverage on Python 3.10 (0.2 s without), a random one under 0.1 s; the
#: budget leaves room for slower CI machines, while a table crafted against an uncapped shape search (6 s without
#: coverage, about 30 s with it) still fails it.  MODULE_BUDGET only catches a slowdown spread over every case: the
#: module takes about 25 to 45 s under coverage on Python 3.10 (thousands of fast cases, the stored-state ones with
#: up to 70,000 targets each), so it is as generous as the rest of the suite's.
CASE_BUDGET = 5.0
MODULE_BUDGET = 120.0
#: The CPU-time comparisons are machine-dependent, so they are opt-in (JUMPTABLE_SOLVER_PERF=1); the work caps
#: themselves are enforced by the functional assertions, which always run.
PERF = bool(os.environ.get("JUMPTABLE_SOLVER_PERF"))
#: CPU seconds spent by this module's tests so far, and by its slowest case.
_SPENT = [0.0]
_SLOWEST = [0.0]


@pytest.fixture(autouse=True)
def _account_time():
    started = time.process_time()
    yield
    _SPENT[0] += time.process_time() - started


@contextlib.contextmanager
def case():
    """One fuzz case: it must use less than CASE_BUDGET seconds of CPU time."""
    started = time.process_time()
    yield
    elapsed = time.process_time() - started
    _SLOWEST[0] = max(_SLOWEST[0], elapsed)
    if PERF:
        assert elapsed < CASE_BUDGET, elapsed


SEEDS = (1, 7, 20261216)
ARCHES = (X64, X86, ARM, THUMB)


def _mutate_text(rng: random.Random, text: str) -> str:
    choice = rng.randrange(7)
    tokens = text.split()
    if choice == 0 and text:
        position = rng.randrange(len(text))
        return text[:position] + chr(rng.randrange(256)) + text[position + 1:]
    if choice == 1 and tokens:
        del tokens[rng.randrange(len(tokens))]
        return " ".join(tokens)
    if choice == 2 and tokens:
        tokens.insert(rng.randrange(len(tokens) + 1), rng.choice(tokens))
        return " ".join(tokens)
    if choice == 3:
        key = rng.choice(("count", "table", "size", "shift", "stride", "offset", "first", "vcount", "vsize", "base",
                          "default", "values"))
        value = rng.choice(("0xffffffffffffffff", "99999999999999999999", "0x" + "f" * 17, "-1", "0", "65537",
                            str(rng.randrange(1 << 64)), "-0x8000000000000000", "1" * 30))
        return f"{text} {key}={value}"
    if choice == 4:
        return text[:rng.randrange(len(text) + 1)]
    if choice == 5:
        return "".join(chr(rng.randrange(256)) for _ in range(rng.randrange(80)))
    return text + " " + " ".join(rng.choice(("sub", "tbb", "tbh", "signed", "unsigned", "kind=slot", "base=pc"))
                                 for _ in range(rng.randrange(1, 4)))


def test_fuzz_parse_idiom():
    rng = random.Random(SEEDS[0])
    seeds = [make().idiom_text for make in FIXTURES] + ["table=0x10 count=3 kind=slot stride=4 offset=1"]
    parsed = 0
    for _ in range(2500):
        with case():
            text = rng.choice(seeds)
            for _round in range(rng.randrange(1, 4)):
                text = _mutate_text(rng, text)
            arch = rng.choice(ARCHES + (None,))
            try:
                idiom = parse_idiom(text, source=rng.choice((None, 0x8100, 0)), arch=arch)
            except ParseError:
                continue
            parsed += 1
            assert 1 <= idiom.count <= 65536
            assert parse_idiom(format_idiom(idiom), arch=arch) == idiom
    assert parsed > 100


def test_fuzz_decode_state():
    rng = random.Random(SEEDS[1])
    entries = [StateEntry("x86_64", 0x1050, parse_idiom("table=0x402000 count=8 size=4 signed kind=relative"),
                          "manual", (0x401100, 0x401120), (0x401100,)),
               StateEntry("thumb2", 0x100, parse_idiom("tbb count=5", source=0x8100, arch=THUMB), "repair", (), ())]
    good = encode_state(entries, 0x400000).encode("utf-8")
    decoded = 0
    for index in range(2500):
        with case():
            data = bytearray(good)
            choice = rng.randrange(6)
            if choice == 0:
                for _ in range(rng.randrange(1, 8)):
                    position = rng.randrange(len(data))
                    data[position] ^= 1 << rng.randrange(8)
            elif choice == 1:
                del data[rng.randrange(len(data)):]
            elif choice == 2:
                text = data.decode("utf-8").replace("count=8", f"count={rng.choice(('0', '70000', '1' * 25))}")
                data = bytearray(text.encode("utf-8"))
            elif choice == 3:
                depth = rng.choice((10, 1000, 100000))
                data = bytearray(b"[" * depth + b"]" * depth)
            elif choice == 4:
                obj = json.loads(good)
                obj["sites"]["x86_64@0x1050"]["targets"] = [rng.randrange(-5, 1 << 65)] * rng.randrange(0, 70000, 997)
                data = bytearray(json.dumps(obj).encode("utf-8"))
            else:
                position = rng.randrange(len(data))
                data[position:position] = bytes(rng.randrange(256) for _ in range(rng.randrange(1, 20)))
            text = data.decode("latin-1") if index % 2 else data.decode("utf-8", "replace")
            try:
                result = decode_state(text, start=rng.choice((0, 0x400000, 1 << 40)))
            except ParseError:
                continue
            decoded += 1
            assert len(result) <= 2 and all(len(e.targets) <= 65537 for e in result)
    assert decoded > 50


_INFLATED = (("count", (0, -3, 1 << 20, 1 << 64)), ("stride", (5000, 1 << 32, -1)),
             ("field_offset", (4095, 5000, -8)), ("shift", (9, 64, -1)), ("first_case", (1 << 64, -(1 << 64))),
             ("default", (-1, 1 << 65)), ("value_count", (70000, -1)), ("entry_size", (3, 16, 0)),
             ("base", (-1, 1 << 65)), ("table", (-5, 1 << 65)))


def _random_idiom(rng: random.Random, table: int) -> Idiom:
    """A mostly valid idiom; about a third get one field inflated past its limits."""
    kind = rng.choice(("absolute", "relative", "relative", "slot"))
    size = rng.choice((1, 2, 4, 8))
    stride = rng.choice((0, 0, size, 16, 24))
    if kind == "slot":
        stride = stride or 4
    offset = rng.choice((0, 0, stride - size)) if stride and kind != "slot" and stride >= size else 0
    has_values = rng.random() < 0.3
    base_mode = rng.choice(("table", "explicit", "pc")) if kind == "relative" else "table"
    idiom = Idiom(table=table + rng.randrange(0, 64), count=rng.randrange(1, 300), entry_size=size,
                  signed=rng.random() < 0.5, kind=kind, base_mode=base_mode,
                  base=rng.randrange(0, 1 << 32) if base_mode == "explicit" else 0, shift=rng.choice((0, 1, 2, 8)),
                  subtract=kind == "relative" and rng.random() < 0.2, stride=stride, field_offset=offset,
                  first_case=rng.randrange(-(1 << 40), 1 << 40), default=rng.choice((None, rng.randrange(1 << 32))),
                  value_table=table if has_values else None, value_size=rng.choice((1, 2, 4)) if has_values else 1,
                  value_count=rng.randrange(1, 400) if has_values else 0)
    if rng.random() < 0.33:
        name, choices = rng.choice(_INFLATED)
        idiom = dataclasses.replace(idiom, **{name: rng.choice(choices)})
    return idiom


def test_fuzz_evaluate():
    rng = random.Random(SEEDS[2])
    evaluated = 0
    for _ in range(3000):
        with case():
            table = rng.randrange(0, 1 << 33)
            size = rng.choice((0, 7, 64, 1024, 5000))
            data = bytes(rng.randrange(256) for _ in range(size))
            idiom = _random_idiom(rng, table)
            arch = rng.choice(ARCHES)
            values = ByteReader(data[: rng.randrange(len(data) + 1)], table) if rng.random() < 0.5 else None
            try:
                resolution = evaluate(idiom, ByteReader(data, table, arch.big_endian), values, arch,
                                      rng.choice((None, rng.randrange(1 << 32))))
            except ParseError:
                continue
            evaluated += 1
            limit = (idiom.value_count if idiom.value_table is not None else idiom.count) + 1
            assert len(resolution.cases) <= limit and len(resolution.targets) <= limit
            assert len(resolution.problems) <= idiom.count + idiom.value_count
            assert all(0 <= t <= arch.mask for t in resolution.targets)
    assert evaluated > 300


def _random_tree(rng: random.Random, depth: int, shared: list) -> ExprNode:
    if shared and rng.random() < 0.05:
        return rng.choice(shared)
    ops = ("jump", "load", "var", "phi", "add", "sub", "mul", "lsl", "zx", "sx", "const", "other", "bogus")
    op = rng.choice(ops) if depth > 0 else rng.choice(("const", "var", "other"))
    arity = {"jump": 1, "load": 1, "var": rng.choice((0, 1)), "add": 2, "sub": 2, "mul": 2, "lsl": 2, "zx": 1,
             "sx": 1}.get(op, 0)
    if rng.random() < 0.03:
        arity += rng.choice((-1, 1))
    children = tuple(_random_tree(rng, depth - 1, shared) for _ in range(max(0, arity)))
    vrange = None
    if rng.random() < 0.4:
        start = rng.choice((0, rng.randrange(-(1 << 63), 1 << 64), rng.randrange(0, 100)))
        vrange = VRange(start, start + rng.choice((0, 1, 11, 1 << 20, 1 << 64)), rng.choice((0, 1, 2, 4, 8, -1)),
                        rng.random() < 0.5)
    value = rng.choice((None, rng.randrange(-(1 << 64), 1 << 65), rng.randrange(0, 16), 0x402000))
    if op == "const" and value is None and rng.random() < 0.9:
        value = rng.randrange(1 << 32)
    node = ExprNode(op, rng.choice((0, 1, 2, 4, 8, 3, 17)), value, children, vrange)
    if rng.random() < 0.1:
        shared.append(node)
    return node


def test_fuzz_expression_trees():
    rng = random.Random(SEEDS[0] + 1)
    checked = 0
    for _ in range(2000):
        with case():
            depth = rng.choice((3, 6, 10, 70, 200))
            tree = _random_tree(rng, min(depth, 12), [])
            if depth > 64:
                for _level in range(depth):
                    tree = ExprNode(rng.choice(("zx", "sx", "jump")), 8, None, (tree,))
            if rng.random() < 0.02:
                object.__setattr__(tree, "children", (tree,) * len(tree.children) if isinstance(tree.children, tuple)
                                   else tree.children)
            arch = rng.choice(ARCHES)
            try:
                nodes = check_tree(tree)
                extents = load_extents(tree, arch, rng.choice((1, 100, 65536)))
                found = constants(tree, arch)
            except ParseError:
                continue
            checked += 1
            assert nodes <= MAX_EXPR_NODES and len(found) <= 64
            assert all(2 <= e.count <= 65536 and 0 <= e.table <= arch.mask for e in extents)
    assert checked > 100


def test_fuzz_truncation():
    rng = random.Random(SEEDS[1] + 1)
    table = 0x402000
    segments = SegmentMap.build([Segment(0x401000, 0x402000, executable=True), Segment(0x402000, 0x403000)])
    statuses = set()
    for _ in range(2000):
        with case():
            count = rng.randrange(1, 40)
            targets = [0x401000 + rng.randrange(0, 0x1000) for _ in range(count)]
            data = bytearray(b"".join(pack(t - table, 4, signed=True) for t in targets))
            for _flip in range(rng.randrange(0, 4)):
                if data:
                    data[rng.randrange(len(data))] ^= 1 << rng.randrange(8)
            if rng.random() < 0.2:
                del data[rng.randrange(len(data) + 1):]
            bound = count + rng.choice((0, 0, 3, -1, 1000, 70000))
            index = ExprNode("var", 8, None, (), VRange(rng.choice((0, 0, -2)), max(bound - 1, 0),
                                                       rng.choice((1, 1, 2))))
            address = ExprNode("add", 8, None, (ExprNode("const", 8, table), ExprNode("lsl", 8, None, (
                index, ExprNode("const", 1, rng.choice((2, 2, 3, 70)))))))
            tree = ExprNode("jump", 0, None, (ExprNode("add", 8, None, (
                ExprNode("sx", 8, None, (ExprNode("load", rng.choice((4, 4, 2, 3)), None, (address,)),)),
                ExprNode("const", 8, table))),))
            if rng.random() < 0.6:
                known = frozenset(targets[:rng.randrange(0, count + 1)])
            else:
                known = frozenset(rng.sample(targets, rng.randrange(0, len(targets) + 1)))
            variable = None
            if rng.random() < 0.3:
                variable = TableVar(table, rng.choice((4, 8)), True, rng.randrange(-1, 50), rng.random() < 0.5)
            resolved = ResolvedSite(Site("x86_64", 0x401050, 0x401000), known, tree, variable,
                                    rng.choice((None, table + 4 * rng.randrange(0, 40), table - 4)),
                                    (0x401000, 0x401FFF), 0x400000,
                                    tuple(sorted({table + 4 * rng.randrange(0, 40) for _ in range(rng.randrange(3))})),
                                    frozenset({0x401000}))
            finding = check_truncation(resolved, ByteReader(bytes(data), table), X64, segments,
                                       max_entries=rng.choice((4096, 10, 65536)))
            statuses.add(finding.status)
            assert finding.status in ("repairable", "complete", "rejected", "unchecked") and finding.reason
            if finding.status == "repairable":
                assert finding.idiom is not None and finding.extra_targets
                assert len(finding.targets) <= finding.extent_count + len(known)
    assert {"repairable", "complete", "rejected", "unchecked"} <= statuses


def test_fuzz_reader():
    rng = random.Random(SEEDS[2] + 1)
    for _ in range(2000):
        with case():
            base = rng.randrange(0, 1 << 40)
            data = bytes(rng.randrange(256) for _ in range(rng.randrange(0, 32)))
            reader = ByteReader(data, base, rng.random() < 0.5)
            address = base + rng.randrange(-16, 48) if rng.random() < 0.9 else rng.randrange(-(1 << 64), 1 << 64)
            size = rng.choice((1, 2, 4, 8, 0, 3, 16, -1))
            try:
                value = reader.read(address, size, rng.random() < 0.5)
            except ParseError:
                assert size not in READ_SIZES or not reader.has(address, size)
                continue
            assert reader.has(address, size) and -(1 << 63) <= value < (1 << 64)


_FIELD_VALUES = (None, True, False, -1, -(1 << 70), 0, 1, 2, 3, 7, 4096, 65537, (1 << 63) - 1, 1 << 63, 1 << 64,
                 (1 << 64) + 5, "0x10", 1.5, b"1")


def test_fuzz_idiom_from_fields():
    """The dialog's raw answers: random, missing, negative, huge, boolean and non-integer values."""
    rng = random.Random(SEEDS[0] + 7)
    keys = [spec.key for spec in FORM_FIELDS]
    seeds = [fields_from_idiom(make().idiom) for make in FIXTURES] + [fields_from_idiom(None)]
    accepted = 0
    for _ in range(3000):
        with case():
            answers = dict(rng.choice(seeds))
            for key in rng.sample(keys, rng.randrange(1, 5)):
                answers[key] = rng.choice(_FIELD_VALUES + (rng.randrange(-(1 << 65), 1 << 65),
                                                           rng.randrange(0, 1 << 32), rng.randrange(0, 8)))
            if rng.random() < 0.05:
                del answers[rng.choice(keys)]
            arch = rng.choice(SHAPE_ARCHES + (None,))
            limit = rng.choice((1, 16, 4096, 65536))
            try:
                idiom = idiom_from_fields(answers, arch, limit)
            except ParseError:
                continue
            accepted += 1
            assert check_idiom(idiom, arch, limit) is idiom
            assert parse_idiom(format_idiom(idiom), arch=arch) == idiom
            assert idiom_from_fields(fields_from_idiom(idiom), arch, limit) == idiom
    assert accepted > 300


SHAPE_ARCHES = (X64, X86, ARM, THUMB, AARCH64)


def _flip(rng: random.Random, data: bytearray) -> bytearray:
    for _ in range(rng.randrange(0, 6)):
        if data:
            data[rng.randrange(len(data))] ^= 1 << rng.randrange(8)
    if data and rng.random() < 0.2:
        del data[rng.randrange(len(data)):]
    return data


def test_fuzz_candidates_fit_and_suggest():
    """Every architecture, strides, PC bases, missing sources, bit-flipped and truncated tables."""
    rng = random.Random(SEEDS[1] + 7)
    segments = SegmentMap.build([Segment(0x401000, 0x402000, executable=True), Segment(0x402000, 0x403000),
                                 Segment(0x8000, 0x9000, executable=True), Segment(0x10000, 0x11000, executable=True)])
    matched = suggested = 0
    for _ in range(2200):
        with case():
            arch = rng.choice(SHAPE_ARCHES)
            size = rng.choice((1, 2, 4, 8))
            stride = rng.choice((0, 0, size, 2 * size, 16, 4096, 5000))
            count = rng.choice((1, 2, 5, 12, 40))
            table = rng.choice((0x402000, 0x8104, 0x11000, arch.mask - rng.randrange(0, 64), 0))
            source = rng.choice((None, 0x401050, 0x8100, 0x10300, arch.mask))
            coherent = rng.random() < 0.4
            if coherent:  # a well-formed table of offsets from itself, in code: the matching paths are reached
                table, stride = 0x8104, 0
                targets = [table + 4 * rng.randrange(-32, 32) for _ in range(count)]
                data = bytearray(b"".join(((t - table) & ((1 << (8 * size)) - 1)).to_bytes(size, "little")
                                          for t in targets))
            elif rng.random() < 0.5:
                targets = [rng.choice((0x401000, 0x8000, 0x10000)) + 4 * rng.randrange(0, 0x400)
                           for _ in range(count)]
                base = rng.choice((table, 0x10400, 0x400000))
                data = _flip(rng, bytearray(b"".join(((t - base) & ((1 << (8 * size)) - 1)).to_bytes(size, "little")
                                                     for t in targets)))
            else:
                targets = []
                data = _flip(rng, bytearray(rng.randbytes(rng.choice((0, 16, 256, 2048)))))
            extent = LoadExtent(table, size, count, rng.choice((0, 3, -5, 1 << 63)), "index", stride)
            shift = 0 if coherent else rng.choice((0, 0, 0, 1, -1))
            reader = ByteReader(bytes(data), table + shift if table else 0, arch.big_endian)
            found = candidates(extent, arch, source=source, image_base=rng.choice((0, 0x400000)),
                               constants=[rng.randrange(0, 1 << 64) for _ in range(rng.randrange(4))] + [0x10400])
            assert len(found) <= MAX_CANDIDATES and all(c.table == table and c.count == count for c in found)
            known = rng.sample(targets, min(len(targets), rng.randrange(0, 6))) if targets else \
                [rng.randrange(0, 1 << 32) for _ in range(rng.randrange(0, 3))]
            matches = fit(found, reader, arch, known, rng.choice((None, 0, 1, 3, count, count + 5)), source=source)
            assert all(candidate in found and 1 <= entries <= candidate.count for candidate, entries in matches)
            matched += bool(matches)
            others = frozenset(rng.sample(targets, min(len(targets), 2))) if targets else frozenset()
            check = rng.choice((None, lambda a, t: (None, None), lambda a, t: ("not code", None) if a & 4 else
                                (None, None), lambda a, t: (None, "doubt")))
            guess = suggest(found, reader, arch, segments, rng.choice((None, (0x401000, 0x401FFF), (0x8000, 0x8FFF))),
                            source=source, other_starts=others, soft_starts=frozenset(list(others)[:1]),
                            code_check=check)
            assert guess is None or guess in found
            suggested += guess is not None
    assert matched > 50 and suggested > 50


def test_fuzz_parse_idiom_bit_flips_and_inflated_text():
    rng = random.Random(SEEDS[2] + 7)
    texts = [make().idiom_text for make in FIXTURES] + [format_idiom(make().idiom) for make in FIXTURES]
    parsed = limited = 0
    for index in range(3000):
        with case():
            raw = bytearray(rng.choice(texts).encode("latin-1"))
            choice = index % 4
            if choice == 0:
                raw = _flip(rng, raw)
            elif choice == 1:
                raw = bytearray(b" ".join([bytes(raw)] * rng.randrange(2, 40)))  # repeated keys, over 32 words
            elif choice == 2:
                raw += b" " + bytes(rng.choice(b"0123456789abcdefx ") for _ in range(rng.randrange(900, 1400)))
            else:
                raw = _flip(rng, raw) + b" sub" * rng.randrange(0, 40)
            text = raw.decode("latin-1")
            try:
                idiom = parse_idiom(text, source=rng.choice((None, 0x8100)), arch=rng.choice(SHAPE_ARCHES + (None,)))
            except LimitError:
                limited += 1
                continue
            except ParseError:
                continue
            parsed += 1
            assert len(text) <= 1024 and len(text.replace(",", " ").split()) <= 32
            assert parse_idiom(format_idiom(idiom)) == idiom
    assert parsed > 100 and limited > 300


def test_fuzz_evaluate_mutated_fixture_tables():
    rng = random.Random(SEEDS[0] + 11)
    decoded = 0
    for _ in range(2400):
        with case():
            fixture = rng.choice(FIXTURES)()
            idiom = fixture.idiom
            inflated = rng.random() < 0.2
            if inflated:
                idiom = dataclasses.replace(idiom, count=idiom.count * rng.choice((2, 1000, 100000)))
            table = ByteReader(bytes(_flip(rng, bytearray(fixture.table_bytes))), fixture.table_base,
                               fixture.arch.big_endian)
            values = None
            if fixture.value_bytes is not None:
                values = ByteReader(bytes(_flip(rng, bytearray(fixture.value_bytes))), fixture.value_base,
                                    fixture.arch.big_endian)
            try:
                resolution = evaluate(idiom, table, values, fixture.arch, rng.choice((fixture.source, None)))
            except ParseError:
                continue
            decoded += 1
            assert all(0 <= t <= fixture.arch.mask for t in resolution.targets)
            entries = idiom.value_count if idiom.value_table is not None else idiom.count
            assert len(resolution.cases) <= entries + 1 and len(resolution.problems) <= idiom.count + idiom.value_count
            if table.size == len(fixture.table_bytes) and not inflated and values is None:
                assert len(resolution.cases) == len(fixture.expected)
    assert decoded > 1500


def test_fuzz_tree_depth_ignores_the_operand_order():
    rng = random.Random(SEEDS[1] + 11)
    for _ in range(2000):
        with case():
            shared: list = []
            first = _random_tree(rng, rng.choice((3, 6, 10)), shared)
            second = _random_tree(rng, rng.choice((3, 6, 10)), shared)
            for _level in range(rng.choice((0, 20, 55, 60, 63))):
                second = ExprNode(rng.choice(("zx", "sx")), 8, None, (second,))
            outcomes = []
            for tree in (ExprNode("add", 8, None, (first, second)), ExprNode("add", 8, None, (second, first))):
                try:
                    outcomes.append(("ok", check_tree(tree)))
                except ParseError as exc:
                    outcomes.append((type(exc).__name__, None))
            if outcomes[0][0] != "ParseError" and outcomes[1][0] != "ParseError":
                assert outcomes[0] == outcomes[1]


#: The crafted table: MAX_ENTRIES equal 4-byte offsets, read by a jump whose sum holds MAX_CONSTANTS constants.
CRAFTED = 0x402000
OFFSET = 4


def _crafted_jump() -> ExprNode:
    """jump(sx(load4(table + index * 4)) + c1 + ... + c64), the sum balanced to stay shallow: with the image
    base, it gives MAX_CANDIDATES table shapes."""
    index = ExprNode("var", 8, None, (), VRange(0, MAX_ENTRIES - 1))
    address = ExprNode("add", 8, None, (ExprNode("const", 8, CRAFTED),
                                        ExprNode("lsl", 8, None, (index, ExprNode("const", 1, 2)))))
    terms = [ExprNode("sx", 8, None, (ExprNode("load", 4, None, (address,)),))]
    terms += [ExprNode("const", 8, 0x500000 + 0x1000 * k) for k in range(MAX_CONSTANTS)]
    while len(terms) > 1:
        terms = [ExprNode("add", 8, None, (terms[i], terms[i + 1])) if i + 1 < len(terms) else terms[i]
                 for i in range(0, len(terms), 2)]
    return ExprNode("jump", 0, None, (terms[0],))


def test_crafted_worst_cases_stay_within_the_case_budget():
    """Single inputs crafted against the caps: every table shape decodes the whole table without ever failing
    or covering Binary Ninja's targets (a repair check), or fails only at the last entry (a suggestion).  The
    cancellation polls count the entry reads (one poll per CANCEL_POLL reads of a shape): MAX_SHAPE_DECODES of
    them at most, where an uncapped search would read MAX_CANDIDATES full tables."""
    tree = _crafted_jump()
    extent = plan(tree, X64)
    found = candidates(extent, X64, image_base=0x400000, constants=constants(tree, X64))
    assert extent.count == MAX_ENTRIES and len(found) == MAX_CANDIDATES
    code = SegmentMap.build([Segment(0x1000, 0x900000, executable=True)])
    most_polls = MAX_SHAPE_DECODES // CANCEL_POLL + MAX_CANDIDATES
    same = ByteReader(pack(OFFSET, 4) * MAX_ENTRIES, CRAFTED)
    known = frozenset(c.base + OFFSET if c.base_mode == "explicit" else
                      CRAFTED + OFFSET if c.kind == "relative" else OFFSET for c in found)
    polls = []
    with case():
        finding = check_truncation(ResolvedSite(Site("x86_64", 0x401050, 0x401000), known, tree,
                                                image_base=0x400000), same, X64, code, max_entries=MAX_ENTRIES,
                                   should_cancel=lambda: bool(polls.append(1)))
    assert finding.status == "rejected" and "too many table shapes" in finding.reason
    assert MAX_SHAPE_DECODES // CANCEL_POLL <= len(polls) <= most_polls
    last_fails = ByteReader(pack(OFFSET, 4) * (MAX_ENTRIES - 1) + pack(0x7FFFFFFF, 4), CRAFTED)
    polls.clear()
    with case():
        guess = suggest(found, last_fails, X64, code, None, code_check=lambda a, t: (None, None),
                        should_cancel=lambda: bool(polls.append(1)))
    assert guess is None and MAX_SHAPE_DECODES // CANCEL_POLL <= len(polls) <= most_polls
    with case():
        guess = suggest(found, same, X64, code, None, code_check=lambda a, t: (None, None))
    assert guess is not None and guess.kind == "relative"  # one shape decodes the whole table to code
    widest = Idiom(CRAFTED, MAX_ENTRIES, 4, signed=True, kind="relative", value_table=CRAFTED,
                   value_count=MAX_ENTRIES)
    with case():
        resolution = evaluate(widest, same, ByteReader(bytes(MAX_ENTRIES), CRAFTED), X64, None)
    assert len(resolution.cases) == MAX_ENTRIES and resolution.targets == (CRAFTED + OFFSET,)


def _pick(rng: random.Random, good, bad):
    """Mostly a value the reader takes, one time in ten one it refuses."""
    return rng.choice(bad) if rng.random() < 0.1 else rng.choice(good)


def _stored_targets(rng: random.Random, big: float) -> tuple:
    """A target list: short and plausible, or (with probability ``big``) about as long as the reader's cap, or
    with values the reader refuses."""
    roll = rng.random()
    if roll < big:
        return tuple(range(rng.choice((65536, 65537, 65538, 70000))))
    if roll < big + 0.05:
        return tuple(rng.choice((-1, 1 << 64, True, 0, (1 << 64) - 1)) for _ in range(rng.randrange(1, 4)))
    return tuple(rng.randrange(1 << 64) for _ in range(rng.randrange(0, 12)))


def test_fuzz_every_state_encode_accepts_decodes():
    """decode_state(encode_state(entries, start), start=start) never raises for entries encode_state accepts, and
    gives back every site; a target list is either kept whole or left out (it is only informational)."""
    rng = random.Random(SEEDS[2] + 11)
    stored = with_lists = 0
    for _ in range(2000):
        with case():
            entries = []
            for _site in range(rng.randrange(0, 4)):
                arch = _pick(rng, ("x86_64", "thumb2", "a", "a@b", "\u00e9\u2603", "x" * 64), ("", "x" * 65, None))
                offset = _pick(rng, (0, 0x1050, (1 << 64) - 1, rng.randrange(1 << 48)), (-1, 1 << 64, "0x10"))
                origin = _pick(rng, ("manual", "repair"), ("magic", None))
                entries.append(StateEntry(arch, offset, _random_idiom(rng, rng.randrange(1 << 32)), origin,
                                          _stored_targets(rng, 0.02), _stored_targets(rng, 0.01)))
            start = rng.choice((0, 0x400000, (1 << 64) - 1, rng.randrange(1 << 64)))
            limit = rng.choice((8 * 1024 * 1024, 4096, 400))
            try:
                text = encode_state(entries, start, limit=limit)
            except (ValueError, TypeError):  # ParseError and LimitError are ValueErrors
                continue
            stored += 1
            decoded = decode_state(text, start=start)  # must not raise
            expected = {site_key(e.arch, e.offset): e for e in entries}
            assert len(text) <= limit and len(decoded) == len(expected)
            for got in decoded:
                want = expected[site_key(got.arch, got.offset)]
                assert (got.idiom, got.origin, got.auto) == (want.idiom, want.origin, want.auto)
                assert got.targets in ((), want.targets)
                with_lists += bool(got.targets)
    assert stored > 500 and with_lists > 100


def test_the_module_stays_within_its_time_budget():
    """Last in the module: the CPU time of every test above together."""
    if PERF:
        assert _SPENT[0] < MODULE_BUDGET, (_SPENT[0], _SLOWEST[0])
