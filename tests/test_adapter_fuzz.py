"""Seeded fuzzing of the adapter's readers of hostile-binary-derived data: value sets and SSA MLIL.

Whatever the IL looks like (any operation, size, constant or value set,
missing operands, variables defined by themselves or by phis), the mirror
returns ``None`` or a tree that the core's :func:`check_tree` accepts, and it
never raises.
"""

from __future__ import annotations

import os
import random
import time

import binaryninja as bn
import pytest

from jumptable_solver import bn_adapter as adapter
from jumptable_solver.core.expr import check_tree, load_extents
from jumptable_solver.core.model import MAX_EXPR_NODES, U64, VRange

from tables import IL, X64

#: CPU-time algorithmic-regression guard, not a benchmark: the whole file must use well under this much CPU.
#: CPU time (time.process_time) is not stretched by other processes competing for the CPU, unlike wall clock.
FILE_BUDGET = 30.0
_STARTED = []


@pytest.fixture(autouse=True, scope="module")
def _clock():
    _STARTED.append(time.process_time())
    yield
    if os.environ.get("JUMPTABLE_SOLVER_PERF"):  # machine-dependent: opt-in
        assert time.process_time() - _STARTED[0] < FILE_BUDGET


_WEIRD = (None, "x", 1.5, True, 1 << 64, 1 << 70, -(1 << 70), -1, 0, 7, U64, -(1 << 63))


def _number(rng: random.Random):
    return rng.choice(_WEIRD + (rng.randrange(-(1 << 66), 1 << 66), rng.randrange(0, 64)))


def _value_set(rng: random.Random):
    kind = rng.randrange(9)
    if kind == 0:
        return bn.PossibleValueSet.constant(_number(rng))
    if kind == 1:
        return bn.PossibleValueSet.constant_ptr(_number(rng))
    if kind in (2, 3):
        ranges = [bn.ValueRange(_number(rng), _number(rng), _number(rng)) for _ in range(rng.choice((0, 1, 1, 2)))]
        maker = bn.PossibleValueSet.unsigned_range_value if kind == 2 else bn.PossibleValueSet.signed_range_value
        return maker(ranges)
    if kind == 4:
        start = rng.randrange(-100, 100)
        step = rng.choice((1, 2, 4, 3))
        values = {start + step * i for i in range(rng.choice((0, 1, 2, 9, 300)))}
        if rng.random() < 0.3:
            values.add(rng.choice((1 << 70, 5, -7)))
        return bn.PossibleValueSet.in_set_of_values(values)
    if kind == 5:
        return bn.PossibleValueSet(rng.choice(list(bn.RegisterValueType)), _number(rng))
    if kind == 6:
        return RuntimeError("no value set")
    if kind == 7:
        return bn.PossibleValueSet(bn.RegisterValueType.InSetOfValues, values=["a", "b"])
    return bn.PossibleValueSet.undetermined()


_BINARY = ("MLIL_ADD", "MLIL_SUB", "MLIL_MUL", "MLIL_LSL", "MLIL_AND")
_UNARY = ("MLIL_ZX", "MLIL_SX", "MLIL_LOAD_SSA", "MLIL_LOAD", "MLIL_JUMP")
_LEAVES = ("MLIL_CONST", "MLIL_CONST_PTR", "MLIL_VAR_SSA", "MLIL_NOP", "MLIL_VAR")
_NAMES = ("rax", "rbx", "rcx", "rdx")


def _random_il(rng: random.Random, il: IL, depth: int, *, complete: bool = False):
    """Random SSA MLIL; unless ``complete``, an operand is sometimes missing."""
    op = rng.choice(_BINARY + _UNARY + _LEAVES) if depth > 0 else rng.choice(_LEAVES)
    size = rng.choice((0, 1, 2, 4, 8, 8, 16, 17, -1, True, None, "8"))
    values = _value_set(rng) if rng.random() < 0.5 else None
    operands = {}
    if op in _BINARY:
        operands = {"left": _random_il(rng, il, depth - 1, complete=complete),
                    "right": _random_il(rng, il, depth - 1, complete=complete)}
    elif op in _UNARY:
        operands = {"dest" if op == "MLIL_JUMP" else "src": _random_il(rng, il, depth - 1, complete=complete)}
    elif op in ("MLIL_CONST", "MLIL_CONST_PTR"):
        operands = {"constant": _number(rng)}
    elif op == "MLIL_VAR_SSA":
        operands = {"src": bn.SSAVariable(rng.choice(_NAMES), rng.randrange(3))}
    if operands and not complete and rng.random() < 0.03:
        operands.popitem()  # an operand the IL object lacks
    return il.op(op, size, values, **operands)


def _define_variables(rng: random.Random, il: IL, complete: bool = False) -> None:
    for name in _NAMES:
        for version in range(3):
            choice = rng.randrange(4)
            if choice == 0:
                il.define(name, version, _random_il(rng, il, rng.randrange(0, 5), complete=complete))
            elif choice == 1:
                il.define(name, version, il.var(rng.choice(_NAMES), rng.randrange(3)))  # cycles are possible
            elif choice == 2:
                il.phi(name, version, (rng.choice(_NAMES), rng.randrange(3)), (name, version))


def test_fuzz_value_sets():
    rng = random.Random(20261216)
    seen = 0
    for _ in range(4000):
        instruction = bn.MediumLevelILInstruction(bn.MediumLevelILOperation.MLIL_VAR_SSA, 8, None, _value_set(rng))
        vrange = adapter._vrange(instruction)
        if vrange is None:
            continue
        seen += 1
        assert isinstance(vrange, VRange)
        for value in (vrange.start, vrange.end, vrange.step):
            assert isinstance(value, int) and -(1 << 63) <= value <= U64
    assert seen > 200


def test_fuzz_mirror():
    rng = random.Random(1216)
    built = 0
    for _ in range(2500):
        il = IL()
        _define_variables(rng, il)
        dest = _random_il(rng, il, rng.choice((1, 3, 6, 10)))
        jump = il.op(rng.choice(("MLIL_JUMP", "MLIL_JUMP_TO", "MLIL_JUMP", "MLIL_NOP")), 0,
                     None, dest=dest)
        tree = adapter.mirror(jump)
        if tree is None:
            continue
        built += 1
        assert check_tree(tree) <= MAX_EXPR_NODES  # the mirror's output always passes the core's checks
        assert all(2 <= e.count for e in load_extents(tree, X64))
    assert built > 1000


def test_fuzz_mirror_of_wide_and_deep_il():
    rng = random.Random(7)
    for _ in range(200):
        il = IL()
        _define_variables(rng, il, complete=True)
        level = [_random_il(rng, il, 2, complete=True) for _ in range(rng.choice((64, 256, 1024)))]
        while len(level) > 1:
            level = [il.op(rng.choice(_BINARY), 8, None, left=level[i], right=level[i + 1])
                     for i in range(0, len(level) - 1, 2)] + ([level[-1]] if len(level) % 2 else [])
        deep = level[0]
        for _level in range(rng.choice((10, 70, 200))):
            deep = il.op(rng.choice(("MLIL_ZX", "MLIL_SX")), 8, None, src=deep)
        tree = adapter.mirror(il.op("MLIL_JUMP", 0, None, dest=deep))
        assert tree is not None and check_tree(tree) <= MAX_EXPR_NODES
