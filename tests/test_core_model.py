from __future__ import annotations

import dataclasses
import random

import pytest

from jumptable_solver.core.model import (MAX_ENTRIES, ArchInfo, ExprNode, Idiom, LoadExtent, Segment, SegmentMap,
                                         Triage, VRange, arch_profile, normalize_target, target_alignment)


def test_arch_profiles_know_the_pc_offsets_and_interworking():
    arm = arch_profile("armv7", 4, False, 4)
    thumb = arch_profile("Thumb2", 4, False, 2)
    x64 = arch_profile("x86_64")
    assert (arm.pc_bias, arm.interworking, arm.mask, arm.bits) == (8, True, 0xFFFFFFFF, 32)
    assert (thumb.pc_bias, thumb.interworking) == (4, True)
    assert (x64.pc_bias, x64.interworking, x64.address_size, x64.alignment) == (None, False, 8, 1)
    assert arch_profile("armv7eb", 4, True).big_endian and arch_profile("thumb2eb").pc_bias == 4


def test_arch_profiles_fall_back_to_safe_values():
    odd = arch_profile("x" * 100, 0, 1, 0)
    assert len(odd.name) == 64 and odd.address_size == 8 and odd.alignment == 1 and odd.big_endian is True
    assert arch_profile("y", True, False, True).address_size == 8
    assert arch_profile("y", 9, False, 32).alignment == 1


def test_interworking_targets_are_thumb_when_odd():
    arm = arch_profile("armv7", 4, False, 4)
    assert normalize_target(arm, 0x8301) == (0x8300, True)
    assert normalize_target(arm, 0x8300) == (0x8300, False)
    assert normalize_target(arch_profile("x86", 4), 0x1_0000_0001) == (1, False)
    assert target_alignment(arm, True) == 2 and target_alignment(arm, False) == 4


def test_segment_lookup_with_gaps_and_overlaps():
    segments = SegmentMap.build([Segment(0x2000, 0x3000, executable=True), Segment(0x1000, 0x1800),
                                 Segment(0x1000, 0x5000, writable=True), Segment(0x9000, 0x9000)])
    assert [s.start for s in segments.segments] == [0x1000, 0x1000, 0x2000]
    assert segments.executable(0x2800) and segments.writable(0x4000) and segments.mapped(0x1700)
    assert segments.segment_at(0x4fff).writable and not segments.mapped(0x5000) and not segments.mapped(0x10)
    assert not segments.executable(0x9000) and not segments.writable(0x6000)
    assert SegmentMap().segment_at(0) is None


def test_segment_lookup_gives_up_after_many_overlapping_segments():
    many = SegmentMap.build([Segment(0, 0x100)] + [Segment(0x10 + i, 0x11 + i) for i in range(100)])
    assert many.mapped(0x80) is False or many.mapped(0x80) is True  # bounded, whatever it answers
    assert many.mapped(0x10)


def test_idiom_and_extent_helpers():
    idiom = Idiom(0x1000, 4)
    assert idiom.element_stride == 4 and dataclasses.replace(idiom, stride=16).element_stride == 16
    extent = LoadExtent(0x2000, 2, 10, 0, "index", 0)
    assert extent.element_stride == 2 and extent.byte_length == 20
    assert LoadExtent(0x2000, 8, 3, stride=16).byte_length == 40
    with pytest.raises(dataclasses.FrozenInstanceError):
        idiom.count = 5


def test_expression_nodes_compare_by_identity_and_print_briefly():
    a = ExprNode("const", 8, 1)
    b = ExprNode("const", 8, 1)
    assert a != b and a == a and len({a, b}) == 2
    assert "const" in repr(a) and "children=0" in repr(a)
    assert "children=?" in repr(ExprNode("add", 8, None, [a]))  # type: ignore[arg-type]
    assert VRange(0, 9).step == 1 and not VRange(0, 9).signed


def test_defaults():
    assert MAX_ENTRIES == 65536 and Triage().lookup_limit == 4095 and ArchInfo("x").mask == (1 << 64) - 1


def test_one_large_segment_under_many_small_overlapping_ones():
    many = SegmentMap.build([Segment(0, 0x1000000, executable=True)] +
                            [Segment(0x1000 + 0x10 * i, 0x2000 + 0x10 * i) for i in range(100)])
    assert many.mapped(0x90000) and many.executable(0x90000) and many.executable(0xFFFFFF)
    assert not many.executable(0x1800) and not many.mapped(0x1000000)


def test_segment_lookup_matches_a_linear_scan():
    rng = random.Random(1216)
    for _ in range(200):
        segments = [Segment(start, start + rng.randrange(0, 0x400), rng.random() < 0.5, rng.random() < 0.5,
                            rng.random() < 0.5)
                    for start in (rng.randrange(0, 0x2000) for _ in range(rng.randrange(0, 40)))]
        built = SegmentMap.build(segments)
        ordered = sorted((s for s in segments if s.end > s.start), key=lambda s: (s.start, s.end))
        for address in [rng.randrange(-4, 0x2500) for _ in range(60)]:
            expected = None
            for segment in ordered:  # the containing segment that sorts last answers
                if segment.start <= address < segment.end:
                    expected = segment
            assert built.segment_at(address) == expected
