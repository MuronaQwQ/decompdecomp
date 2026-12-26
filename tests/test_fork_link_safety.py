"""Unit tests for ForkEngine linking safety, unassigned data rejection, failure fingerprints, and config races."""

from __future__ import annotations

import json
import os
import struct
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from decompnet.app.engine import RomNetwork
from decompnet.app.forkengine import ForkEngine
from decompnet.forks import project as fork_project
from decompnet.network import NetworkError


def _elf32(sections: list[tuple[str, int, int, bytes | int]],
           symbols: list[tuple[str, int, int, int]] = ()) -> bytes:
    """Build a minimal valid big-endian ELF32 relocatable object for datadiff.compare tests.

    Each section entry is (name, sh_type, sh_flags, data_bytes_or_nobits_size).
    Each symbol entry is (name, user_section_index, value, size) where user_section_index is 0-based into `sections`.
    """
    shstr = bytearray(b"\0")
    sh_name_offs = []
    for name in (".shstrtab", ".strtab", ".symtab", *(s[0] for s in sections)):
        sh_name_offs.append(len(shstr))
        shstr += name.encode("ascii") + b"\0"

    strtab = bytearray(b"\0")
    sym_bytes = bytearray(16)  # STN_UNDEF
    for name, user_idx, value, size in symbols:
        no = len(strtab)
        strtab += name.encode("ascii") + b"\0"
        # st_name, st_value, st_size, st_info (STB_GLOBAL=1, STT_OBJECT=1 -> 0x11), st_other, st_shndx
        sym_bytes += struct.pack(">IIIBBH", no, value, size, 0x11, 0, 4 + user_idx)

    # Order: 0=NULL, 1=.shstrtab, 2=.strtab, 3=.symtab, 4..=user sections
    raw_secs: list[tuple[int, int, int, bytes, int, int, int, int]] = [
        (0, 0, 0, b"", 0, 0, 0, 0),
        (sh_name_offs[0], 3, 0, bytes(shstr), 0, 0, 1, 0),
        (sh_name_offs[1], 3, 0, bytes(strtab), 0, 0, 1, 0),
        (sh_name_offs[2], 2, 0, bytes(sym_bytes), 2, 1, 4, 16),
    ]
    for i, (_name, stype, sflags, payload) in enumerate(sections):
        if stype == 8:  # SHT_NOBITS
            raw_secs.append((sh_name_offs[3 + i], stype, sflags, b"", 0, 0, 4, int(payload)))
        else:
            raw_secs.append((sh_name_offs[3 + i], stype, sflags, bytes(payload), 0, 0, 4, 0))

    header_size = 52
    shent_size = 40
    shoff = header_size
    body_off = shoff + shent_size * len(raw_secs)
    body = bytearray()
    shdrs = bytearray()
    for name_off, stype, sflags, data, slink, sinfo, salign, sentsz in raw_secs:
        if stype == 8:  # SHT_NOBITS: sentsz carries size
            size = sentsz
            entsz = 0
            off = body_off + len(body)
        else:
            size = len(data)
            entsz = sentsz
            off = body_off + len(body) if size else 0
            body += data
        shdrs += struct.pack(">IIIIIIIIII", name_off, stype, sflags, 0, off, size, slink, sinfo, salign, entsz)

    ident = b"\x7fELF\x01\x02\x01" + b"\0" * 9
    ehdr = struct.pack(">16sHHIIIIIHHHHHH", ident, 1, 20, 1, 0, 0, shoff, 0, header_size, 0, 0, shent_size,
                       len(raw_secs), 1)
    return ehdr + bytes(shdrs) + bytes(body)


def _make_dtk_fork(tmp_path: Path, sources: list[str], *,
                   matching: set[str] = frozenset(),
                   unit_objs: dict[str, tuple[bytes, bytes]] | None = None):
    """Create a lightweight fake dtk-template fork project in SQLite without external compilers."""
    root = tmp_path / "proj"
    (root / "src").mkdir(parents=True)
    (root / "build").mkdir(parents=True)
    (root / "expected").mkdir(parents=True)
    (root / "config" / "GABC01").mkdir(parents=True)
    (root / "config" / "GABC01" / "config.yml").write_text(
        "splits: config/GABC01/splits.txt\nsymbols: config/GABC01/symbols.txt\n", encoding="utf-8",
    )
    splits_lines = ["Sections:", "\t.text type:code align:4", ""]
    obj_lines = ["Matching, NonMatching = True, False", "def Object(linked, src): return linked, src", "objects = ["]
    units_json = []
    report_units = []
    for src in sources:
        p = root / src
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"int fn_{p.stem}(void) {{ return 0; }}\n", encoding="utf-8")
        rel = src[4:] if src.startswith("src/") else src
        state = "Matching" if src in matching else "NonMatching"
        obj_lines.append(f'    Object({state}, "{rel}"),')
        splits_lines += [f"{rel}:", "\t.text       start:0x00001000 end:0x00001010", ""]
        stem = p.stem
        t_path = root / "expected" / f"{stem}.o"
        b_path = root / "build" / f"{stem}.o"
        if unit_objs and src in unit_objs:
            t_bytes, b_bytes = unit_objs[src]
            t_path.write_bytes(t_bytes)
            b_path.write_bytes(b_bytes)
        units_json.append({
            "name": stem,
            "target_path": f"expected/{stem}.o",
            "base_path": f"build/{stem}.o",
            "metadata": {"source_path": src, "complete": src in matching},
        })
        report_units.append({
            "name": stem,
            "metadata": {"source_path": src, "complete": src in matching},
            "measures": {"total_code": 16, "matched_code": 16, "total_data": 0, "matched_data": 0},
            "functions": [{"name": f"fn_{stem}", "fuzzy_match_percent": 100.0}],
        })
    obj_lines.append("]")
    (root / "configure.py").write_text("\n".join(obj_lines) + "\n", encoding="utf-8")
    (root / "config" / "GABC01" / "splits.txt").write_text("\n".join(splits_lines), encoding="utf-8")
    (root / "config" / "GABC01" / "symbols.txt").write_text("fn_a = .text:0x00001000; size:0x10\n", encoding="utf-8")
    (root / "objdiff.json").write_text(json.dumps({
        "custom_make": "ninja",
        "units": units_json,
    }), encoding="utf-8")
    (root / "build.ninja").write_text("build build/ok: phony\n", encoding="utf-8")

    net = RomNetwork(tmp_path / "app.db", tmp_path / "ws")
    cfg = {"kind": "fork", "platform": "gc", "version": "GABC01", "ready": True, "origin": "fork",
           "suggestions": [{"id": 1, "toolchain": None, "flags": [], "ranges": None, "status": "open"}]}
    with net.store.tx() as db:
        db.execute(
            "INSERT INTO projects(slug, name, description, arch, big_endian, root, config) VALUES(?,?,?,?,?,?,?)",
            ("p", "Proj", "", "ppc", 1, str(root), json.dumps(cfg)),
        )
    proj, fp, _ = net.forks.get("p")
    rep = {"units": report_units}
    return net, "p", proj, fp, rep


def _stub_fork_build(monkeypatch, fp, rep, verify_fn, *, commit_fn=None):
    monkeypatch.setattr(fork_project.ForkProject, "check_target", lambda self: "build/ok")
    monkeypatch.setattr(fork_project.ForkProject, "build_all", lambda self, **kw: (True, ""))
    monkeypatch.setattr(fork_project.ForkProject, "build_unit", lambda self, u, **kw: (True, ""))
    monkeypatch.setattr(fork_project.ForkProject, "report", lambda self, **kw: rep)
    monkeypatch.setattr(fork_project.ForkProject, "verify", verify_fn)
    monkeypatch.setattr(ForkEngine, "sync", lambda self, *a, **kw: {})
    if commit_fn is not None:
        monkeypatch.setattr(ForkEngine, "_commit", commit_fn)
    else:
        monkeypatch.setattr(ForkEngine, "_commit", lambda self, *a, **kw: None)


def test_unassigned_data_sections_block_link_candidates(tmp_path):
    """#457: total_data == 0 must not mark a unit finished when its compiled object emits extra data."""
    text_only = _elf32([(".text", 1, 0x6, b"\x4e\x80\x00\x20")])
    with_rodata = _elf32([(".text", 1, 0x6, b"\x4e\x80\x00\x20"), (".rodata", 1, 0x2, b"hello\0\0\0")],
                         [("str0", 1, 0, 8)])
    with_sdata2 = _elf32([(".text", 1, 0x6, b"\x4e\x80\x00\x20"), (".sdata2", 1, 0x2, struct.pack(">f", 1.5))],
                         [("flt0", 1, 0, 4)])
    with_data = _elf32([(".text", 1, 0x6, b"\x4e\x80\x00\x20"), (".data", 1, 0x3, b"\x00\x00\x00\x03")],
                       [("gCount", 1, 0, 4)])
    with_bss = _elf32([(".text", 1, 0x6, b"\x4e\x80\x00\x20"), (".bss", 8, 0x3, 16)],
                      [("gBuf", 1, 0, 16)])
    with_pad_only = _elf32([(".text", 1, 0x6, b"\x4e\x80\x00\x20"), (".rodata", 1, 0x2, b"\0\0\0\0")],
                           [("gap_0", 1, 0, 4)])
    # Identical raw bytes sliced at different symbol boundaries must NOT falsely block linking.
    split_target = _elf32([(".text", 1, 0x6, b"\x4e\x80\x00\x20"), (".rodata", 1, 0x2, b"\x01\x02\x03\x04\x05\x06\x07\x08")],
                          [("a", 1, 0, 4), ("b", 1, 4, 4)])
    merged_base = _elf32([(".text", 1, 0x6, b"\x4e\x80\x00\x20"), (".rodata", 1, 0x2, b"\x01\x02\x03\x04\x05\x06\x07\x08")],
                         [("ab", 1, 0, 8)])
    # Non-ELF (COFF-like) objects must be tolerated as "no verdict".
    coff_like = b"\x4c\x01\x01\x00" + b"\0" * 32

    sources = ["src/ok.c", "src/ro.c", "src/s2.c", "src/da.c", "src/bs.c", "src/pad.c",
               "src/pad_t.c", "src/sym.c", "src/coff.c", "src/missing.c"]
    objs = {
        "src/ok.c": (text_only, text_only),
        "src/ro.c": (text_only, with_rodata),
        "src/s2.c": (text_only, with_sdata2),
        "src/da.c": (text_only, with_data),
        "src/bs.c": (text_only, with_bss),
        "src/pad.c": (text_only, with_pad_only),
        "src/pad_t.c": (with_pad_only, text_only),
        "src/sym.c": (split_target, merged_base),
        "src/coff.c": (coff_like, coff_like),
    }
    net, _slug, proj, fp, rep = _make_dtk_fork(tmp_path, sources, unit_objs=objs)
    assert net.forks.link_candidates(proj, fp, rep) == [
        "src/coff.c", "src/missing.c", "src/ok.c", "src/pad.c", "src/pad_t.c", "src/sym.c",
    ]


def test_link_restores_configure_py_on_exception(tmp_path, monkeypatch):
    """#457: an exception during trial verification must always restore configure.py."""
    net, slug, _proj, fp, rep = _make_dtk_fork(tmp_path, ["src/a.c"])
    conf = fp.root / "configure.py"
    original = conf.read_text(encoding="utf-8")
    calls = []

    def verify(self, log=lambda *_: None):
        calls.append(conf.read_text(encoding="utf-8"))
        if len(calls) == 1:
            return True, "ok"
        if len(calls) == 2:
            assert "Matching" in calls[-1]
            raise RuntimeError("boom during verify")
        return True, "restored"

    _stub_fork_build(monkeypatch, fp, rep, verify)
    with pytest.raises(RuntimeError, match="boom during verify"):
        net.forks.link(slug, log=lambda *_: None)
    assert conf.read_text(encoding="utf-8") == original
    assert len(calls) == 3  # baseline ok, trial boom, finally restore verify


def test_link_records_and_clears_baseline_broken_with_suspect_hint(tmp_path, monkeypatch):
    """#457: broken untouched baseline is recorded with Matching suspect hint, exposed in overview, and cleared."""
    text_only = _elf32([(".text", 1, 0x6, b"\x4e\x80\x00\x20")])
    with_rodata = _elf32([(".text", 1, 0x6, b"\x4e\x80\x00\x20"), (".rodata", 1, 0x2, b"dup\0")],
                         [("s0", 1, 0, 4)])
    net, slug, _proj, fp, rep = _make_dtk_fork(
        tmp_path, ["src/linked.c", "src/todo.c"], matching={"src/linked.c"},
        unit_objs={"src/linked.c": (text_only, with_rodata), "src/todo.c": (text_only, text_only)},
    )
    ok_flag = [False]
    _stub_fork_build(monkeypatch, fp, rep, lambda self, log=lambda *_: None: (ok_flag[0], "sha1 mismatch"))

    res = net.forks.link(slug, log=lambda *_: None)
    assert "error" in res and "src/linked.c (.rodata)" in res["error"]
    ov = net.forks.overview(slug)
    assert ov["baseline_broken"] and "src/linked.c (.rodata)" in ov["baseline_broken"]

    ok_flag[0] = True
    res2 = net.forks.link(slug, log=lambda *_: None)
    assert res2["linked"] == ["src/todo.c"]
    assert net.forks.overview(slug)["baseline_broken"] is None


def test_rename_symbol_reports_broken_baseline_instead_of_blaming_rename(tmp_path, monkeypatch):
    """#457: rename_symbol verifies the restored tree and names broken Matching units instead of blaming rename."""
    text_only = _elf32([(".text", 1, 0x6, b"\x4e\x80\x00\x20")])
    with_data = _elf32([(".text", 1, 0x6, b"\x4e\x80\x00\x20"), (".data", 1, 0x3, b"\x11\x22\x33\x44")],
                       [("d0", 1, 0, 4)])
    net, slug, _proj, fp, _rep = _make_dtk_fork(
        tmp_path, ["src/linked.c"], matching={"src/linked.c"},
        unit_objs={"src/linked.c": (text_only, with_data)},
    )
    monkeypatch.setattr(fork_project.ForkProject, "check_target", lambda self: "build/ok")
    monkeypatch.setattr(fork_project.ForkProject, "setup_commands", lambda self, version=None: [["fake"]])
    monkeypatch.setattr(fork_project.ForkProject, "run", lambda self, cmd, log=print, **kw: (False, "checksum FAILED"))
    monkeypatch.setattr(fork_project.ForkProject, "verify", lambda self, log=lambda *_: None: (False, "baseline BAD"))

    with pytest.raises(NetworkError) as exc:
        net.forks.rename_symbol(None, slug, "old_sym", "new_sym")
    msg = str(exc.value)
    assert "the project does not build identically even without your change" in msg
    assert "src/linked.c (.data)" in msg
    assert net.forks.get(slug)[2]["baseline_broken"]


def test_link_failure_fingerprints_prevent_starvation_and_prune(tmp_path, monkeypatch):
    """#457: unchanged stale failures are skipped so candidate #41 links; editing/removing updates keys."""
    sources = [f"src/f{i:02d}.c" for i in range(41)]
    net, slug, _proj, fp, rep = _make_dtk_fork(tmp_path, sources)
    conf = fp.root / "configure.py"
    tried_singles: list[str] = []
    verify_calls = [0]

    def verify(self, log=lambda *_: None):
        verify_calls[0] += 1
        text = conf.read_text(encoding="utf-8")
        states = self._states_in(text)
        active = sorted(s for s, (st, _, _) in states.items() if st == "Matching")
        if len(active) == 1:
            tried_singles.append(active[0])
        # Only src/f40.c is actually linkable.
        if active == [] or active == ["src/f40.c"]:
            return True, "ok"
        return False, "FAILED: hash mismatch"

    _stub_fork_build(monkeypatch, fp, rep, verify)

    # Round 1: tries f00..f39 (all fail); f40 is beyond LINK_BATCH=40.
    r1 = net.forks.link(slug, log=lambda *_: None)
    assert r1["linked"] == [] and len(r1["failed"]) == 40
    cfg1 = net.forks.get(slug)[2]
    assert isinstance(cfg1["link_failed"]["src/f00.c"], str)
    assert len(cfg1["link_failed_keys"]) == 40
    assert cfg1["link_cursor"] == "src/f39.c"

    # Round 2: all 40 failures are unchanged, so only f40 is tried and linked immediately!
    tried_singles.clear()
    verify_calls[0] = 0
    r2 = net.forks.link(slug, log=lambda *_: None)
    assert r2["linked"] == ["src/f40.c"] and r2["failed"] == {}
    assert verify_calls[0] == 2  # baseline + all-at-once([f40])

    # Mark f40 as Matching on disk, then Round 3 finds 0 fresh candidates and skips fp.verify() entirely!
    conf.write_text(fp.marked_matching(conf.read_text(encoding="utf-8"), ["src/f40.c"], "GABC01"), encoding="utf-8")
    verify_calls[0] = 0
    r3 = net.forks.link(slug, log=lambda *_: None)
    assert r3 == {"linked": [], "failed": {}, "skipped": 40}
    assert verify_calls[0] == 0

    # Modifying f05's source changes its fingerprint, so Round 4 retries ONLY f05.
    f05 = fp.root / "src" / "f05.c"
    f05.write_text(f05.read_text(encoding="utf-8") + "// touched\n", encoding="utf-8")
    st = f05.stat()
    os.utime(f05, ns=(st.st_atime_ns, st.st_mtime_ns + 10_000_000))
    r4 = net.forks.link(slug, log=lambda *_: None)
    assert list(r4["failed"]) == ["src/f05.c"]
    assert "src/f40.c" not in net.forks.get(slug)[2]["link_failed_keys"]


def test_link_and_sync_do_not_clobber_concurrent_suggestion_resolution(tmp_path, monkeypatch):
    """#457: answering a suggestion while a link round runs must not revert its status to open."""
    net, slug, _proj, fp, rep = _make_dtk_fork(tmp_path, ["src/a.c"])
    answered = [False]

    def verify(self, log=lambda *_: None):
        if not answered[0]:
            answered[0] = True
            net.resolve_suggestion(slug, 1, apply=False)
        return True, "ok"

    real_sync = ForkEngine.sync
    _stub_fork_build(monkeypatch, fp, rep, verify)
    res = net.forks.link(slug, log=lambda *_: None)
    assert res["linked"] == ["src/a.c"]
    s1 = next(s for s in net.forks.get(slug)[2]["suggestions"] if s["id"] == 1)
    assert s1["status"] == "dismissed"

    # Also verify real sync() directly does not overwrite a suggestion resolved mid-sync.
    monkeypatch.setattr(ForkEngine, "sync", real_sync)
    real_count = ForkEngine._count_uncovered

    def count_and_dismiss(rep_arg):
        net.resolve_suggestion(slug, 1, apply=True)
        return real_count(rep_arg)

    monkeypatch.setattr(ForkEngine, "_count_uncovered", staticmethod(count_and_dismiss))
    net.forks.sync(slug, log=lambda *_: None, rep=rep)
    s1_after = next(s for s in net.forks.get(slug)[2]["suggestions"] if s["id"] == 1)
    assert s1_after["status"] == "applied"


def test_try_compiler_and_search_flags_take_exclusive_tree_lock_when_unlinked(tmp_path, monkeypatch):
    """#457: try_compiler and search_flags edit shared project config, so they must hold exclusive() even unlinked."""
    net, slug, proj, fp, _rep = _make_dtk_fork(tmp_path, ["src/a.c"])
    unit = fp.unit("a")
    assert not unit.complete
    seen_writers: list[int | None] = []

    def set_comp(fp_, source, compiler):
        seen_writers.append(net.forks._tree(proj)._writer)
        return "configure.py"

    def set_flags(fp_, source, flags):
        seen_writers.append(net.forks._tree(proj)._writer)
        return "configure.py"

    fake_console = SimpleNamespace(
        file_compiler=lambda fp_, src: "c1",
        set_file_compiler=set_comp,
        project_compilers=lambda fp_: [SimpleNamespace(id="c1"), SimpleNamespace(id="c2")],
        file_flags=lambda fp_, src: ["-O2"],
        flag_variants=lambda own, fp_, src, flags: [own, ["-O1"]],
        set_file_flags=set_flags,
    )
    monkeypatch.setattr("decompnet.app.forkengine.consoles.get", lambda platform: fake_console)
    monkeypatch.setattr(net.forks, "_baseline", lambda *a, **kw: ({}, True))
    monkeypatch.setattr(net.forks, "_attempt", lambda *a, **kw: {"matched": False, "score": 100, "text": "score 100"})
    monkeypatch.setattr(net.forks, "_build_unit", lambda *a, **kw: (True, ""))
    monkeypatch.setattr(net.forks, "_hold_for_try", lambda *a, **kw: None)
    monkeypatch.setattr(net.forks, "_fn", lambda s, f: {"id": 1, "name": "fn_a", "unit": "a", "status": "open"})
    agent, _ = net.local_agent("a1")

    net.forks.try_compiler(agent, slug, "fn_a", "c2", source="int fn_a(void){return 0;}")
    net.forks.search_flags(agent, slug, "fn_a", source="int fn_a(void){return 0;}")
    me = threading.get_ident()
    # Both the switch and the revert in try_compiler and search_flags ran under exclusive().
    assert len(seen_writers) == 4 and all(w == me for w in seen_writers)


def test_split_file_reports_broken_baseline_instead_of_blaming_split(tmp_path, monkeypatch):
    """#457: split_file checks the restored tree's verify() and reports a broken baseline with suspect hint."""
    text_only = _elf32([(".text", 1, 0x6, b"\x4e\x80\x00\x20")])
    with_rodata = _elf32([(".text", 1, 0x6, b"\x4e\x80\x00\x20"), (".rodata", 1, 0x2, b"bad\0")],
                         [("r0", 1, 0, 4)])
    net, slug, proj, fp, _rep = _make_dtk_fork(
        tmp_path, ["src/linked.c", "src/a.c"], matching={"src/linked.c"},
        unit_objs={"src/linked.c": (text_only, with_rodata), "src/a.c": (text_only, text_only)},
    )
    (fp.root / "config" / "GABC01" / "splits.txt").write_text(
        "Sections:\n\t.text type:code align:4\n\n"
        "a.c:\n\t.text       start:0x00001000 end:0x00001020\n",
        encoding="utf-8",
    )
    (fp.root / "config" / "GABC01" / "symbols.txt").write_text(
        "fn_a = .text:0x00001000; size:0x10\nfn_b = .text:0x00001010; size:0x10\n",
        encoding="utf-8",
    )
    (fp.root / "src" / "a.c").write_text(
        "int fn_a(void) { return 0; }\nint fn_b(void) { return 1; }\n",
        encoding="utf-8",
    )
    with net.store.tx() as db:
        db.execute(
            "INSERT INTO functions(project_id, name, unit, status, meta) VALUES(?,?,?,?,?)",
            (proj["id"], "fn_a", "a", "open", json.dumps({"symbol": "fn_a"})),
        )
        db.execute(
            "INSERT INTO functions(project_id, name, unit, status, meta) VALUES(?,?,?,?,?)",
            (proj["id"], "fn_b", "a", "open", json.dumps({"symbol": "fn_b"})),
        )
    monkeypatch.setattr(fork_project.ForkProject, "check_target", lambda self: "build/ok")
    monkeypatch.setattr(net.forks, "_baseline", lambda *a, **kw: ({}, True))
    monkeypatch.setattr(fork_project.ForkProject, "build_unit", lambda self, u, **kw: (True, ""))
    monkeypatch.setattr(fork_project.ForkProject, "verify", lambda self, log=lambda *_: None: (False, "baseline BAD"))

    with pytest.raises(NetworkError) as exc:
        net.forks.split_file(None, slug, "src/a.c", "fn_b")
    msg = str(exc.value)
    assert "the project does not build identically even without your change" in msg
    assert "src/linked.c (.rodata)" in msg
    assert net.forks.get(slug)[2]["baseline_broken"]


def test_link_cursor_rotates_past_40_fresh_failures(tmp_path, monkeypatch):
    """#457: even when all 45 candidates keep changing, cursor rotation reaches candidates past slot 40."""
    sources = [f"src/f{i:02d}.c" for i in range(45)]
    net, slug, _proj, fp, rep = _make_dtk_fork(tmp_path, sources)
    conf = fp.root / "configure.py"
    seen_round: list[str] = []

    def verify(self, log=lambda *_: None):
        states = self._states_in(conf.read_text(encoding="utf-8"))
        active = sorted(s for s, (st, _, _) in states.items() if st == "Matching")
        if len(active) == 1:
            seen_round.append(active[0])
        if active == []:
            return True, "ok"
        return False, "FAILED: hash mismatch"

    _stub_fork_build(monkeypatch, fp, rep, verify)

    net.forks.link(slug, log=lambda *_: None)
    assert seen_round[:40] == sources[:40]
    assert net.forks.get(slug)[2]["link_cursor"] == "src/f39.c"

    # Touch every source so all 45 are fresh again in round 2.
    for i, src in enumerate(sources):
        p = fp.root / src
        st = p.stat()
        os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + 10_000_000 + i))

    seen_round.clear()
    net.forks.link(slug, log=lambda *_: None)
    # Round 2 must start AFTER f39.c so f40..f44 are tried immediately.
    assert seen_round[:5] == sources[40:]
    assert len(seen_round) == 40
    assert net.forks.get(slug)[2]["link_cursor"] == "src/f34.c"
