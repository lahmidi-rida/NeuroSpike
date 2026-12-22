"""SQLite run metadata. Single-worker execution avoids competing GPU measurements."""

import sqlite3, json, uuid, time, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from training import train, Cancelled
from experiments import sweep, plasticity, replication
from simulation import simulate
from config import SimulationConfig, TrainConfig, SweepConfig


class Store:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "datasets").mkdir(exist_ok=True)
        self.db = self.root / "research.sqlite3"
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="experiment")
        self.cancels = {}
        self.lock = threading.Lock()
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute(
                """CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY,kind TEXT,status TEXT,
                config TEXT,result TEXT,event TEXT,error TEXT,created REAL,updated REAL)"""
            )
            db.execute(
                "UPDATE jobs SET status='failed',error='Interrupted by server restart' WHERE status IN ('queued','running','cancelling')"
            )

    def connect(self):
        db = sqlite3.connect(self.db, timeout=30)
        db.row_factory = sqlite3.Row
        return db

    def row(self, row, include_result=True):
        if not row:
            return None
        obj = dict(row)
        for k in ["config", "result", "event"]:
            obj[k] = json.loads(obj[k]) if obj[k] else None
        if not include_result:
            obj.pop("result", None)
        return obj

    def get(self, id):
        with self.connect() as db:
            return self.row(db.execute("SELECT * FROM jobs WHERE id=?", (id,)).fetchone())

    def list(self):
        with self.connect() as db:
            rows = db.execute(
                "SELECT id,kind,status,config,NULL AS result,event,error,created,updated FROM jobs ORDER BY created DESC LIMIT 100"
            ).fetchall()
        return [self.row(r, False) for r in rows]

    def update(self, id, **kw):
        kw["updated"] = time.time()
        for k in ["config", "result", "event"]:
            if k in kw:
                kw[k] = json.dumps(kw[k], allow_nan=False)
        with self.connect() as db:
            db.execute(
                "UPDATE jobs SET " + ",".join(k + "=?" for k in kw) + " WHERE id=?",
                (*kw.values(), id),
            )

    def submit(self, kind, c):
        id = uuid.uuid4().hex[:16]
        now = time.time()
        with self.connect() as db:
            db.execute(
                "INSERT INTO jobs VALUES(?,?,?,?,?,?,?,?,?)",
                (id, kind, "queued", json.dumps(c.model_dump()), None, None, None, now, now),
            )
        event = threading.Event()
        with self.lock:
            self.cancels[id] = event
        self.pool.submit(self._run, id, kind, c, event)
        return self.get(id)

    def _run(self, id, kind, c, event):
        try:
            if event.is_set():
                raise Cancelled()
            self.update(id, status="running")
            emit = lambda e: self.update(id, event=e)
            if kind == "training":
                result = train(c, self.root, id, emit, event.is_set)
            elif kind == "sweep":
                result = sweep(c, self.root, id, emit, event.is_set)
            elif kind == "simulation":
                result = simulate(c)
            elif kind == "plasticity":
                result = plasticity(c, self.root, id, emit, event.is_set)
            elif kind == "replication":
                result = replication(c, self.root, id, emit, event.is_set)
            else:
                raise ValueError("Unsupported experiment")
            if event.is_set():
                raise Cancelled()
            self.update(
                id, status="completed", result=result, event={"phase": "completed", "progress": 1}
            )
        except Cancelled:
            self.update(id, status="cancelled", event={"phase": "cancelled"})
        except Exception as exc:
            self.update(id, status="failed", error=f"{type(exc).__name__}: {exc}")
        finally:
            with self.lock:
                self.cancels.pop(id, None)

    def cancel(self, id):
        with self.lock:
            ev = self.cancels.get(id)
            if ev and self.get(id)["status"] in ("queued", "running"):
                ev.set()
                self.update(id, status="cancelling")
                return True
        return False
