"""Overlays share load addresses, but helper verification must use the caller's ROM mapping."""

from types import SimpleNamespace

import pytest

from decompnet.app.engine.core import Core
from decompnet.app.engine.judging import JudgeMixin
from decompnet.network import NetworkError
from decompnet.rom.split import Segment


def engine(segments=None):
    net = object.__new__(Core)
    net._roms = {1: (b"AAAABBBBCCCCDDDDshared!!", segments or [
        Segment("first", 0, 8, 0x1000),
        Segment("second", 8, 16, 0x1000),
        Segment("resident", 16, 24, 0x2000),
    ])}
    return net


def caller(offset=12):
    return {"name": "caller", "vram": 0x1004, "size": 4, "rom_offset": offset}


@pytest.mark.parametrize("reverse", [False, True])
def test_caller_mapping_selects_helpers_independent_of_segment_order(reverse):
    net = engine()
    if reverse:
        net._roms[1][1].reverse()
    read = net.reader({"id": 1}, caller())
    assert read(0x1000, 4) == b"CCCC"
    assert read(0x1004, 4) == b"DDDD"
    assert read(0x2000, 8) == b"shared!!"
    assert read(0x3000, 4) is None


def test_two_callers_do_not_share_cached_overlay_selection():
    net = engine()
    first = net.reader({"id": 1}, caller(4))
    second = net.reader({"id": 1}, caller(12))
    assert first(0x1000, 4) == b"AAAA"
    assert second(0x1000, 4) == b"CCCC"
    assert first(0x1000, 4) == b"AAAA"


@pytest.mark.parametrize("offset", [None, 100])
def test_unknown_caller_mapping_cannot_skip_or_guess_verification(offset):
    read = engine().reader({"id": 1}, caller(offset))
    with pytest.raises(NetworkError, match="multiple ROM overlays"):
        read(0x1000, 4)


def test_ambiguous_data_outside_caller_overlay_is_rejected():
    net = engine()
    net._roms[1][1].extend([Segment("other-a", 0, 4, 0x3000), Segment("other-b", 8, 12, 0x3000)])
    with pytest.raises(NetworkError, match="multiple ROM overlays"):
        net.reader({"id": 1}, caller())(0x3000, 4)


def test_duplicate_mapping_is_not_ambiguous():
    net = engine([Segment("one", 0, 8, 0x1000), Segment("alias", 0, 8, 0x1000)])
    assert net.reader({"id": 1}, caller(4))(0x1000, 4) == b"AAAA"


def test_address_only_reader_keeps_existing_behavior():
    assert engine().reader({"id": 1})(0x1000, 4) == b"AAAA"


@pytest.mark.parametrize("helper", [b"CCCC", b"AAAA"])
def test_judge_passes_caller_context_and_does_not_accept_foreign_helper(helper):
    net = engine()
    def link(obj, name, target, symbols, read):
        exact = obj == read(0x1000, 4)
        return SimpleNamespace(candidate=obj, exact=exact, problems=[] if exact else ["helper differs"])
    net.is_rom = lambda proj: True
    net.console = lambda proj: SimpleNamespace(link_function=link)
    net._rom_target = lambda fn: None
    net.symbols = lambda project_id: None
    candidate, exact, problems = JudgeMixin._evaluate(net, caller(), {"id": 1}, helper)
    assert candidate == helper
    assert exact == (helper == b"CCCC")
    assert bool(problems) == (not exact)


def test_jtbl_asm_reads_callers_overlay_past_truncated_size():
    """_jtbl_asm reads from the caller's overlay (not the first at that address) and scans until a word falls
    outside the function or leaves the overlay, instead of trusting a truncated stored symbol size."""
    import struct

    from decompnet.app.engine.briefs import BriefMixin
    from decompnet.rom.symbols import Symbol, SymbolTable

    # Two overlays at 0x80020000: function sits at 0x80020000..0x80020040, jump table at 0x80020040.
    # The first overlay has a 5th valid entry (0x80020010, also inside fn_second) plus a sentinel, so stepping
    # past the second overlay's boundary would leak the first overlay's 5th entry without the segment bound check.
    fn_bytes = bytes(0x40)
    first_seg = fn_bytes + struct.pack("<6I", 0x80020000, 0x80020004, 0x80020008, 0x8002000C, 0x80020010, 0xDEADBEEF)
    second_seg = fn_bytes + struct.pack("<4I", 0x80020010, 0x80020014, 0x80020018, 0x8002001C)
    net = object.__new__(Core)
    net._roms = {1: (first_seg + second_seg, [
        Segment("ovl_first", 0, len(first_seg), 0x80020000),
        Segment("ovl_second", len(first_seg), len(first_seg) + len(second_seg), 0x80020000),
    ])}
    net.cfg = lambda proj: {"big_endian": False}
    # Stored size is truncated to 4 bytes (1 entry), as if taken from a partial or rival overlay symbol.
    net.symbols = lambda pid: SymbolTable([Symbol("jtbl_80020040", 0x80020040, 4, "jtbl")])

    # Function in second overlay: reads all 4 words and stops cleanly at its overlay boundary.
    fn_second = {"vram": 0x80020000, "size": 0x40, "rom_offset": len(first_seg),
                 "asm": "lui $at, %hi(jtbl_80020040)\nlw $t0, %lo(jtbl_80020040)($at)"}
    assert BriefMixin._jtbl_asm(net, {"id": 1}, fn_second) == [
        ".section .rodata",
        "dlabel jtbl_80020040",
        ".word .L80020010",
        ".word .L80020014",
        ".word .L80020018",
        ".word .L8002001C",
    ]

    # Function in first overlay: reads its own 5 words and stops before the 0xDEADBEEF sentinel.
    fn_first = {"vram": 0x80020000, "size": 0x40, "rom_offset": 0,
                "asm": "lui $at, %hi(jtbl_80020040)\nlw $t0, %lo(jtbl_80020040)($at)"}
    assert BriefMixin._jtbl_asm(net, {"id": 1}, fn_first) == [
        ".section .rodata",
        "dlabel jtbl_80020040",
        ".word .L80020000",
        ".word .L80020004",
        ".word .L80020008",
        ".word .L8002000C",
        ".word .L80020010",
    ]
