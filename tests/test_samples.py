"""Opt-in: decode switch idioms against real compiler output (``JUMPTABLE_SOLVER_SAMPLES=<directory>``).

The directory holds raw memory dumps (any file) and, next to each, a
``<dump>.switches`` text file with one switch per line (``#`` starts a comment)::

    <arch> <dump base address> <jump address> | <idiom text> | <expected targets, space separated>

for example ``x86_64 0x400000 0x401050 | table=0x402000 count=3 size=4 signed kind=relative | 0x401100 0x401120
0x401140``.  The expected targets are the ones Binary Ninja (or another
disassembler) shows for that jump; every idiom must decode to exactly that
set, with every entry readable.  Skipped unless the variable is set.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from jumptable_solver.core.evaluate import evaluate
from jumptable_solver.core.idiom import parse_idiom
from jumptable_solver.core.model import arch_profile, normalize_target
from jumptable_solver.core.reader import ByteReader

SAMPLES = os.environ.get("JUMPTABLE_SOLVER_SAMPLES", "")
pytestmark = pytest.mark.skipif(not SAMPLES, reason="set JUMPTABLE_SOLVER_SAMPLES to a directory of samples")

#: ``name: (address size, big endian, instruction alignment)`` of the architectures a sample may name.
ARCHES = {"x86": (4, False, 1), "x86_64": (8, False, 1), "aarch64": (8, False, 4), "armv7": (4, False, 4),
          "armv7eb": (4, True, 4), "thumb2": (4, False, 2), "thumb2eb": (4, True, 2), "mips32": (4, True, 4),
          "mipsel32": (4, False, 4), "mips64": (8, True, 4), "ppc": (4, True, 4), "ppc64": (8, True, 4),
          "rv32gc": (4, False, 2), "rv64gc": (8, False, 2)}


def _switches():
    found = []
    for listing in sorted(Path(SAMPLES or ".").glob("*.switches")):
        dump = listing.with_suffix("")
        for number, line in enumerate(listing.read_text(encoding="utf-8").splitlines(), 1):
            line = line.split("#", 1)[0].strip()
            if line:
                found.append(pytest.param(dump, line, id=f"{listing.name}:{number}"))
    return found


@pytest.mark.parametrize("dump, line", _switches() if SAMPLES else [])
def test_sample_switches_decode_to_the_expected_targets(dump, line):
    head, idiom_text, expected_text = (part.strip() for part in line.split("|"))
    arch_name, base_text, source_text = head.split()
    size, big_endian, alignment = ARCHES[arch_name]
    arch = arch_profile(arch_name, size, big_endian, alignment)
    source = int(source_text, 0)
    idiom = parse_idiom(idiom_text, source=source, arch=arch)
    reader = ByteReader(dump.read_bytes(), int(base_text, 0), big_endian)
    resolution = evaluate(idiom, reader, reader, arch, source)
    assert resolution.problems == ()
    decoded = {normalize_target(arch, t)[0] for t in resolution.targets}
    assert decoded == {normalize_target(arch, int(t, 0))[0] for t in expected_text.split()}
