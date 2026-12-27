"""Tests for SQLite trigger/index performance, ForkProject unit caching, objdiff ops skipping, and job cancellation."""

import json
import os
import sqlite3
import threading
import time

from decompnet.app.support import Jobs
from decompnet.forks import objdiff
from decompnet.forks.project import ForkProject, Unit
from decompnet.store import SCHEMA, Store


def test_existing_database_migration_backfills_project_kind_and_replaces_dirty_triggers(tmp_path):
    """Existing databases gain projects.kind, backfill existing rows, replace json_extract dirty triggers, and create
    the composite events/attempts indexes."""
    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(SCHEMA)
    conn.execute("INSERT INTO projects(slug,name,root,config) VALUES('rom-p','ROM','/r',?)",
                 (json.dumps({"kind": "rom", "platform": "n64"}),))
    conn.execute("INSERT INTO projects(slug,name,root,config) VALUES('fork-p','Fork','/f',?)",
                 (json.dumps({"kind": "fork", "platform": "pc"}),))
    conn.execute("INSERT INTO projects(slug,name,root,config) VALUES('empty-p','Empty','/e','{}')")
    conn.execute("INSERT INTO projects(slug,name,root,config) VALUES('bad-p','Bad','/b','not-json')")
    # Legacy trigger using json_extract(config, '$.kind') that CREATE TRIGGER IF NOT EXISTS would leave behind.
    conn.executescript("""
        CREATE TRIGGER progress_dirty_functions_insert AFTER INSERT ON functions
        WHEN EXISTS (SELECT 1 FROM projects WHERE id=NEW.project_id
                     AND CASE WHEN json_valid(config) THEN json_extract(config,'$.kind') END='rom')
        BEGIN
          INSERT OR IGNORE INTO progress_dirty(project_id) VALUES(NEW.project_id);
          UPDATE progress_dirty SET token=lower(hex(randomblob(16))), functions=1 WHERE project_id=NEW.project_id;
        END;
    """)
    conn.commit()
    conn.close()

    store = Store(db_path)
    try:
        kinds = {r["slug"]: r["kind"] for r in store.all("SELECT slug, kind FROM projects")}
        assert kinds == {"rom-p": "rom", "fork-p": "fork", "empty-p": None, "bad-p": None}

        dirty_triggers = store.all(
            "SELECT name, sql FROM sqlite_master WHERE type='trigger' AND name LIKE 'progress_dirty_%'"
        )
        assert len(dirty_triggers) == 13
        for trig in dirty_triggers:
            assert "json_extract" not in trig["sql"], trig["name"]
            assert "kind='rom'" in trig["sql"], trig["name"]

        indexes = {r["name"] for r in store.all("SELECT name FROM sqlite_master WHERE type='index'")}
        assert "idx_events_proj_kind_agent_time" in indexes
        assert "idx_attempts_fn_agent_time" in indexes

        plan_events = " ".join(
            r["detail"] for r in store.all(
                "EXPLAIN QUERY PLAN SELECT created_at FROM events "
                "WHERE project_id=1 AND kind='release' AND agent_id=1 AND created_at>=0"
            )
        )
        assert "idx_events_proj_kind_agent_time" in plan_events
        plan_attempts = " ".join(
            r["detail"] for r in store.all(
                "EXPLAIN QUERY PLAN SELECT created_at FROM attempts "
                "WHERE function_id=1 AND agent_id=1 AND created_at>=0"
            )
        )
        assert "idx_attempts_fn_agent_time" in plan_attempts
    finally:
        store.conn.close()


def test_project_kind_triggers_sync_on_insert_and_config_update(tmp_path):
    """Inserting a project or updating projects.config keeps projects.kind in sync without changing callers."""
    store = Store(tmp_path / "sync.db")
    try:
        with store.tx() as db:
            rom_id = db.execute(
                "INSERT INTO projects(slug,name,root,config) VALUES('r','R','/r',?)",
                (json.dumps({"kind": "rom"}),),
            ).lastrowid
            fork_id = db.execute(
                "INSERT INTO projects(slug,name,root,config) VALUES('f','F','/f',?)",
                (json.dumps({"kind": "fork"}),),
            ).lastrowid
            bad_id = db.execute(
                "INSERT INTO projects(slug,name,root,config) VALUES('b','B','/b','{broken')",
            ).lastrowid
        assert rom_id and fork_id and bad_id
        assert store.one("SELECT kind FROM projects WHERE id=?", rom_id)["kind"] == "rom"
        assert store.one("SELECT kind FROM projects WHERE id=?", fork_id)["kind"] == "fork"
        assert store.one("SELECT kind FROM projects WHERE id=?", bad_id)["kind"] is None

        with store.tx() as db:
            db.execute("UPDATE projects SET config=? WHERE id=?", (json.dumps({"kind": "fork"}), rom_id))
        assert store.one("SELECT kind FROM projects WHERE id=?", rom_id)["kind"] == "fork"

        with store.tx() as db:
            db.execute("UPDATE projects SET config=json_set(config, '$.kind', 'rom') WHERE id=?", (rom_id,))
        assert store.one("SELECT kind FROM projects WHERE id=?", rom_id)["kind"] == "rom"

        with store.tx() as db:
            db.execute("UPDATE projects SET name='Renamed' WHERE id=?", (rom_id,))
        assert store.one("SELECT kind FROM projects WHERE id=?", rom_id)["kind"] == "rom"

        with store.tx() as db:
            db.execute("UPDATE projects SET config='{}' WHERE id=?", (rom_id,))
        assert store.one("SELECT kind FROM projects WHERE id=?", rom_id)["kind"] is None

        with store.tx() as db:
            db.execute("UPDATE projects SET config='invalid' WHERE id=?", (fork_id,))
        assert store.one("SELECT kind FROM projects WHERE id=?", fork_id)["kind"] is None
    finally:
        store.conn.close()


def test_dirty_triggers_mark_progress_dirty_for_rom_projects_only(tmp_path):
    """DIRTY_TRIGGERS mark progress_dirty on writes for ROM projects only, including after config kind changes."""
    store = Store(tmp_path / "dirty.db")
    try:
        with store.tx() as db:
            rom_id = db.execute(
                "INSERT INTO projects(slug,name,root,config) VALUES('r','R','/r',?)",
                (json.dumps({"kind": "rom"}),),
            ).lastrowid
            fork_id = db.execute(
                "INSERT INTO projects(slug,name,root,config) VALUES('f','F','/f',?)",
                (json.dumps({"kind": "fork"}),),
            ).lastrowid
            agent_id = db.execute(
                "INSERT INTO agents(name,token_hash,created_at) VALUES('a1','h1',0)"
            ).lastrowid

            for pid in (rom_id, fork_id):
                db.execute("INSERT INTO functions(project_id,name,size,n_insns,unit) VALUES(?,'fn1',4,1,'')", (pid,))
                db.execute("INSERT INTO notes(project_id,text,created_at) VALUES(?,'n',0)", (pid,))
                db.execute("INSERT INTO context_versions(project_id,version,header,created_at,unit) VALUES(?,1,'',0,'')",
                           (pid,))
                db.execute("INSERT INTO symbols(project_id,name,address,size,kind) VALUES(?,'s1',4096,4,'data')", (pid,))

        rom_dirty = store.one("SELECT functions, headers, metadata FROM progress_dirty WHERE project_id=?", rom_id)
        assert dict(rom_dirty) == {"functions": 1, "headers": 1, "metadata": 1}
        assert store.one("SELECT name FROM progress_dirty_file WHERE project_id=?", rom_id)["name"] == "fn1"
        assert store.one("SELECT 1 FROM progress_dirty WHERE project_id=?", fork_id) is None

        # Agent rename marks ROM projects only.
        with store.tx() as db:
            db.execute("DELETE FROM progress_dirty")
            db.execute("UPDATE agents SET name='a2' WHERE id=?", (agent_id,))
        assert store.one("SELECT metadata FROM progress_dirty WHERE project_id=?", rom_id)["metadata"] == 1
        assert store.one("SELECT 1 FROM progress_dirty WHERE project_id=?", fork_id) is None

        # Switching config from rom to fork stops dirty tracking; switching back resumes it.
        with store.tx() as db:
            db.execute("UPDATE projects SET config=? WHERE id=?", (json.dumps({"kind": "fork"}), rom_id))
            db.execute("DELETE FROM progress_dirty")
            db.execute("UPDATE functions SET matched_source='int fn1(void){}' WHERE project_id=? AND name='fn1'",
                       (rom_id,))
        assert store.one("SELECT 1 FROM progress_dirty WHERE project_id=?", rom_id) is None

        with store.tx() as db:
            db.execute("UPDATE projects SET config=? WHERE id=?", (json.dumps({"kind": "rom"}), rom_id))
            db.execute("UPDATE functions SET matched_source='int fn1(void){return 0;}' WHERE project_id=? AND name='fn1'",
                       (rom_id,))
        assert store.one("SELECT functions FROM progress_dirty WHERE project_id=?", rom_id)["functions"] == 1
    finally:
        store.conn.close()


def test_fork_project_units_and_units_for_cache_and_invalidate_on_objdiff_change(tmp_path, monkeypatch):
    """units() and units_for() serve from _config_entry()'s cache without rebuilding Units, and refresh when
    objdiff.json changes on disk."""
    cfg_path = tmp_path / "objdiff.json"
    initial = {
        "units": [
            {"name": "u1", "target_path": "t/u1.o", "base_path": "b/u1.o", "metadata": {"source_path": "src/shared.c"}},
            {"name": "u2", "target_path": "t/u2.o", "base_path": "b/u2.o", "metadata": {"source_path": "src/shared.c"}},
            {"name": "u3", "target_path": "t/u3.o", "base_path": "b/u3.o", "metadata": {"source_path": "src/other.c"}},
            {"name": "u4", "target_path": "t/u4.o", "base_path": "b/u4.o", "metadata": {}},
        ]
    }
    cfg_path.write_text(json.dumps(initial), encoding="utf-8")
    fp = ForkProject(tmp_path)

    real_units_of = ForkProject._units_of
    builds = []
    monkeypatch.setattr(ForkProject, "_units_of", lambda self, cfg: (builds.append(1), real_units_of(self, cfg))[1])

    first = fp.units()
    second = fp.units()
    assert [u.name for u in first] == ["u1", "u2", "u3", "u4"]
    assert second == first and second is not first
    first.append(Unit("mutated", None, None, None, False, None))
    assert len(fp.units()) == 4

    shared = fp.units_for("src/shared.c")
    assert [u.name for u in shared] == ["u1", "u2"]
    assert [u.name for u in fp.units_for("src/other.c")] == ["u3"]
    assert fp.units_for("src/missing.c") == []
    assert len(builds) == 1

    # Rewrite objdiff.json with a new unit and bump mtime so stat key changes even within a coarse FS tick.
    updated = {
        "units": [
            {"name": "u1", "target_path": "t/u1.o", "base_path": "b/u1.o", "metadata": {"source_path": "src/shared.c"}},
            {"name": "u5", "target_path": "t/u5.o", "base_path": "b/u5.o", "metadata": {"source_path": "src/new.c"}},
        ]
    }
    cfg_path.write_text(json.dumps(updated), encoding="utf-8")
    st = cfg_path.stat()
    os.utime(cfg_path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))

    assert [u.name for u in fp.units()] == ["u1", "u5"]
    assert [u.name for u in fp.units_for("src/shared.c")] == ["u1"]
    assert [u.name for u in fp.units_for("src/new.c")] == ["u5"]
    assert fp.units_for("src/other.c") == []
    assert len(builds) == 2

    # Monkeypatching ForkProject.units still flows through units_for().
    custom = [Unit("patched", None, None, "src/patched.c", False, None)]
    monkeypatch.setattr(ForkProject, "units", lambda self: custom)
    assert fp.units_for("src/patched.c") == custom


def test_jobs_cancel_stops_inside_progress_with_generic_error():
    """Cancelling any background job stops at log.progress() and records a generic cancellation message."""
    jobs = Jobs()
    entered, cancelled = threading.Event(), threading.Event()
    continued = []

    def work(log):
        entered.set()
        assert cancelled.wait(2)
        log.progress({"done": 1, "total": 10})
        continued.append(True)
        return {"ok": True}

    jid = jobs.start("deep-permuter", work)
    assert entered.wait(1)
    assert jobs.cancel(jid)
    cancelled.set()
    for _ in range(100):
        if jobs.jobs[jid]["state"] != "running":
            break
        time.sleep(0.01)

    job = jobs.jobs[jid]
    assert job["state"] == "cancelled"
    assert job["error"] == "Cancelled."
    assert job["progress"] is None
    assert job["result"] is None
    assert not continued


def test_objdiff_diff_can_skip_building_ops(tmp_path, monkeypatch):
    """diff(..., include_ops=False) skips building the unit-wide mnemonic dictionary while keeping all other fields."""
    data = {
        "left": {
            "symbols": [
                {
                    "name": "fn_a", "kind": "SYMBOL_FUNCTION", "size": "8", "address": "4096",
                    "match_percent": 100.0,
                    "instructions": [
                        {"instruction": {"formatted": "addiu $sp, $sp, -0x10", "size": 4}},
                        {"instruction": {"formatted": "jr $ra", "size": 4}},
                    ],
                },
                {
                    "name": "fn_b", "kind": "SYMBOL_FUNCTION", "size": "4", "address": "4104",
                    "match_percent": 50.0,
                    "instructions": [{"instruction": {"formatted": "nop", "size": 4}}],
                },
            ]
        },
        "right": {
            "symbols": [
                {
                    "name": "fn_a", "kind": "SYMBOL_FUNCTION", "size": "8", "match_percent": 100.0,
                    "instructions": [
                        {"instruction": {"formatted": "addiu $sp, $sp, -0x10", "size": 4}},
                        {"instruction": {"formatted": "jr $ra", "size": 4}},
                    ],
                },
                {
                    "name": "fn_b", "kind": "SYMBOL_FUNCTION", "size": "4", "match_percent": 50.0,
                    "instructions": [{"instruction": {"formatted": "nop", "size": 4}}],
                },
            ]
        },
    }
    monkeypatch.setattr(objdiff, "_run", lambda *args, **kwargs: json.dumps(data))

    full = objdiff.diff(None, None, "fn_a", cwd=tmp_path)
    fast = objdiff.diff(None, None, "fn_a", cwd=tmp_path, include_ops=False)
    assert full.ops == {"fn_a": ["addiu", "jr"], "fn_b": ["nop"]}
    assert fast.ops == {}
    assert fast.symbol == full.symbol
    assert fast.match_percent == full.match_percent == 100.0
    assert fast.rows == full.rows
    assert fast.target_size == full.target_size
    assert fast.unit_scores == full.unit_scores
    assert fast.order == full.order
    assert fast.renamed == full.renamed
    assert fast.refs == full.refs
