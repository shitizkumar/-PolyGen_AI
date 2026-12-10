
"""SQLite storage for bounded, recoverable jobs on one host."""

from contextlib import closing, contextmanager
from dataclasses import dataclass
import json
from pathlib import Path
import sqlite3
from time import time
from uuid import uuid4
from backend.routing_store import RoutingStore, SCHEMA

ACTIVE = "'queued', 'running'"
TERMINAL = "'succeeded', 'failed', 'cancelled'"
EXPIRED = {"status": "failed", "error": {"status_code": 503, "detail": "Job recovery attempts exhausted."}}


class JobQueueFull(Exception):
    pass


@dataclass(frozen=True)
class JobInput:
    kind: str
    prompt: str
    provider: str | None = None
    obj: bytes | None = None


@dataclass(frozen=True)
class Claim:
    id: str
    token: str
    payload: JobInput


class JobStore(RoutingStore):
    def __init__(self, path: Path, capacity: int, history: int, lease: float, attempts: int):
        self.path = path
        self.capacity = capacity
        self.history = history
        self.lease = lease
        self.attempts = attempts

    @contextmanager
    def _database(self):
        with closing(sqlite3.connect(self.path, timeout=3)) as connection, connection:
            connection.row_factory = sqlite3.Row
            yield connection

    def initialize(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._database() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    prompt TEXT,
                    provider TEXT,
                    obj BLOB,
                    status TEXT NOT NULL,
                    created REAL NOT NULL,
                    finished REAL,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    token TEXT,
                    expires REAL,
                    result TEXT
                );
                CREATE INDEX IF NOT EXISTS jobs_status_created ON jobs(status, created);
                CREATE INDEX IF NOT EXISTS jobs_finished ON jobs(finished);
            """)
            db.executescript(SCHEMA)

    def enqueue(self, payload: JobInput, owner: str | None = None) -> str:
        identifier = uuid4().hex
        with self._database() as db:
            db.execute("BEGIN IMMEDIATE")
            self._insert_job(db, identifier, payload)
            if owner is not None:
                db.execute("INSERT INTO remote_owners(job,owner) VALUES(?,?)",(identifier,owner))
        return identifier

    def _insert_job(self, db, identifier, payload):
        count, = db.execute(f"SELECT count(*) FROM jobs WHERE status IN ({ACTIVE})").fetchone()
        if count >= self.capacity:
            raise JobQueueFull
        db.execute("""
            INSERT INTO jobs (id, kind, prompt, provider, obj, status, created)
            VALUES (?, ?, ?, ?, ?, 'queued', ?)
        """, (identifier, payload.kind, payload.prompt, payload.provider, payload.obj, time()))

    def claim(self) -> Claim | None:
        available = """
            SELECT id, attempts FROM jobs WHERE status = 'queued'
                OR (status = 'running' AND expires <= ?)
            ORDER BY created, id LIMIT 1
        """
        with self._database() as db:
            if db.execute(available, (time(),)).fetchone() is None:
                return None
            db.execute("BEGIN IMMEDIATE")
            now = time()
            while row := db.execute(available, (now,)).fetchone():
                if row["attempts"] >= self.attempts:
                    self._finish(db, row["id"], EXPIRED)
                    continue
                token = uuid4().hex
                db.execute("""
                    UPDATE jobs SET status = 'running', attempts = attempts + 1, token = ?, expires = ?
                    WHERE id = ?
                """, (token, now + self.lease, row["id"]))
                payload = db.execute("""
                    SELECT kind, prompt, provider, obj FROM jobs WHERE id = ?
                """, (row["id"],)).fetchone()
                return Claim(row["id"], token, JobInput(*payload))
        return None

    def renew(self, tokens: tuple[str, ...]):
        with self._database() as db:
            expires = time() + self.lease
            db.executemany("UPDATE jobs SET expires = ? WHERE token = ? AND status = 'running'",
                           ((expires, token) for token in tokens))

    def finish(self, claim: Claim, result: dict) -> bool:
        with self._database() as db:
            db.execute("BEGIN IMMEDIATE")
            current = db.execute("""
                SELECT token FROM jobs WHERE id = ? AND status = 'running'
            """, (claim.id,)).fetchone()
            if current is None or current["token"] != claim.token:
                return False
            self._finish(db, claim.id, result)
            return True

    def _finish(self, db, identifier: str, result: dict):
        encoded = json.dumps(result)
        db.execute("""
            UPDATE jobs SET status = ?, result = ?, finished = ?, token = NULL, expires = NULL,
                prompt = NULL, provider = NULL, obj = NULL WHERE id = ?
        """, (result["status"], encoded, time(), identifier))
        db.execute("""
            UPDATE routed_requests SET outcome=?,result=?,cache_hit=? WHERE id=?
        """,(result["status"],encoded if result["status"]=="succeeded" else None,
             int(result.get("result",{}).get("cache_hit",False)),identifier))
        db.execute("UPDATE remote_attempts SET state='released' WHERE job=? AND state='reserved'",(identifier,))
        self._trim_jobs(db)

    def _trim_jobs(self, db):
        db.execute(f"""
            DELETE FROM jobs WHERE id IN (
                SELECT id FROM jobs WHERE status IN ({TERMINAL})
                ORDER BY finished DESC, id DESC LIMIT -1 OFFSET ?
            )
        """, (self.history,))
        db.execute("DELETE FROM remote_owners WHERE job NOT IN (SELECT id FROM jobs)")

    def get(self, identifier: str) -> dict | None:
        with self._database() as db:
            row = db.execute("SELECT status, result FROM jobs WHERE id = ?", (identifier,)).fetchone()
        if row is None:
            return None
        return json.loads(row["result"]) if row["result"] else {"status": row["status"]}

    def counts(self) -> tuple[int, int]:
        with self._database() as db:
            counts = dict(db.execute(f"""
                SELECT status, count(*) FROM jobs WHERE status IN ({ACTIVE}) GROUP BY status
            """).fetchall())
        return counts.get("queued", 0), counts.get("running", 0)

    def cancel_remote_image(self, identifier: str, owner=None) -> bool:
        with self._database() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT kind, status FROM jobs WHERE id = ?", (identifier,)).fetchone()
            if row is None or row["kind"] not in (
                    "image-remote","image-hybrid","routed-native","routed-text","routed-image"):
                return False
            principal = db.execute("""
                SELECT owner FROM routed_requests WHERE id=? UNION ALL
                SELECT owner FROM remote_owners WHERE job=?
            """,(identifier,identifier)).fetchone()
            if principal and principal["owner"] != owner:
                return False
            if row["status"] in ("queued", "running"):
                self._finish(db, identifier, {"status": "cancelled"})
                return True
            return row["status"] == "cancelled"

    def owns(self, claim: Claim) -> bool:
        with self._database() as db:
            return db.execute(
                "SELECT 1 FROM jobs WHERE id = ? AND status = 'running' AND token = ?",
                (claim.id, claim.token),
            ).fetchone() is not None
