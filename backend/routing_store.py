"""Atomic routing, budget and quota records in the durable queue database."""

from datetime import datetime, timezone
from time import time
from uuid import uuid4


def month_key():
    return datetime.now(timezone.utc).strftime("%Y-%m")


class RoutingLimit(Exception):
    pass


SCHEMA = """
CREATE TABLE IF NOT EXISTS routed_requests (
    id TEXT PRIMARY KEY, owner TEXT NOT NULL, fingerprint TEXT NOT NULL, month TEXT NOT NULL,
    created REAL NOT NULL, engine TEXT, outcome TEXT, cache_hit INTEGER NOT NULL DEFAULT 0,
    duplicate_count INTEGER NOT NULL DEFAULT 0, result TEXT
);
CREATE INDEX IF NOT EXISTS router_identity ON routed_requests(owner,fingerprint,created DESC);
CREATE INDEX IF NOT EXISTS router_month ON routed_requests(month,owner);
CREATE TABLE IF NOT EXISTS remote_attempts (
    id TEXT PRIMARY KEY, job TEXT NOT NULL, claim TEXT NOT NULL, owner TEXT NOT NULL,
    month TEXT NOT NULL, engine TEXT NOT NULL, price INTEGER NOT NULL,
    state TEXT NOT NULL CHECK (state IN ('reserved','sent','released')),
    api_calls INTEGER NOT NULL DEFAULT 0, created REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS attempts_month ON remote_attempts(month,state,owner);
CREATE INDEX IF NOT EXISTS attempts_job ON remote_attempts(job,claim,state);
CREATE TABLE IF NOT EXISTS remote_owners (job TEXT PRIMARY KEY, owner TEXT NOT NULL);
"""


class RoutingStore:
    def route_owner(self, job):
        with self._database() as db:
            row = db.execute("SELECT owner FROM routed_requests WHERE id = ?", (job,)).fetchone()
            if row is None:
                row = db.execute("SELECT owner FROM remote_owners WHERE job = ?", (job,)).fetchone()
            return row["owner"] if row else None

    def enqueue_routed(self, payload, owner, fingerprint, quota, engine, reuse=None):
        identifier = uuid4().hex
        month = month_key()
        with self._database() as db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute("""
                SELECT r.id FROM routed_requests r JOIN jobs j ON j.id = r.id
                WHERE r.owner = ? AND r.fingerprint = ? AND j.status IN ('queued','running')
                ORDER BY r.created DESC LIMIT 1
            """, (owner,fingerprint)).fetchone()
            if existing:
                db.execute("UPDATE routed_requests SET duplicate_count=duplicate_count+1 WHERE id=?",(existing["id"],))
                return existing["id"], True
            count, = db.execute("SELECT count(*) FROM routed_requests WHERE owner=? AND month=?",(owner,month)).fetchone()
            if count >= quota:
                raise RoutingLimit("Monthly generation quota reached.")
            reusable = None
            if reuse:
                prior = db.execute("""
                    SELECT result FROM routed_requests WHERE owner=? AND fingerprint=? AND outcome='succeeded'
                    ORDER BY created DESC LIMIT 1
                """,(owner,fingerprint)).fetchone()
                if prior:
                    reusable = reuse(prior["result"])
            if reusable:
                encoded, actual_engine = reusable
                db.execute("""
                    INSERT INTO jobs(id,kind,status,created,finished,result)
                    VALUES (?,?,'succeeded',?,?,?)
                """,(identifier,payload.kind,time(),time(),encoded))
                db.execute("""
                    INSERT INTO routed_requests(id,owner,fingerprint,month,created,engine,outcome,cache_hit,result)
                    VALUES (?,?,?,?,?,?,'succeeded',1,?)
                """,(identifier,owner,fingerprint,month,time(),actual_engine,encoded))
                self._trim_jobs(db)
                return identifier, True
            self._insert_job(db, identifier, payload)
            db.execute("""
                INSERT INTO routed_requests(id,owner,fingerprint,month,created,engine) VALUES(?,?,?,?,?,?)
            """,(identifier,owner,fingerprint,month,time(),engine))
            return identifier, False

    def reserve(self, claim, owner, engine, price, budget, quota):
        identifier = uuid4().hex
        month = month_key()
        with self._database() as db:
            db.execute("BEGIN IMMEDIATE")
            self._require_claim(db, claim)
            # A lease recovery can replace an unsent reservation. Sent attempts
            # remain charged even if the prior worker crashed or timed out.
            db.execute("""
                UPDATE remote_attempts SET state='released'
                WHERE job=? AND claim<>? AND state='reserved'
            """,(claim.id,claim.token))
            total, owned = db.execute("""
                SELECT COALESCE(SUM(price),0), COALESCE(SUM(owner=?),0)
                FROM remote_attempts WHERE month=? AND state IN ('reserved','sent')
            """,(owner,month)).fetchone()
            if total + price > budget:
                raise RoutingLimit("Monthly inference budget reached.")
            if owned >= quota:
                raise RoutingLimit("Monthly remote inference quota reached.")
            db.execute("""
                INSERT INTO remote_attempts(id,job,claim,owner,month,engine,price,state,created)
                VALUES(?,?,?,?,?,?,?,'reserved',?)
            """,(identifier,claim.id,claim.token,owner,month,engine,price,time()))
        return identifier

    @staticmethod
    def _require_claim(db, claim):
        if db.execute("SELECT 1 FROM jobs WHERE id=? AND token=? AND status='running'",
                      (claim.id,claim.token)).fetchone() is None:
            raise RoutingLimit("Generation is no longer active.")

    def record_send(self, claim, identifier, method):
        with self._database() as db:
            db.execute("BEGIN IMMEDIATE")
            if method in ("PUT","POST"):
                self._require_claim(db,claim)
                if not db.execute("""
                    UPDATE remote_attempts SET state='sent',api_calls=api_calls+1
                    WHERE id=? AND state='reserved' AND month=?
                """,(identifier,month_key())).rowcount:
                    raise RoutingLimit("Remote reservation expired. Submit the job again.")
            else:
                db.execute("UPDATE remote_attempts SET api_calls=api_calls+1 WHERE id=? AND state='sent'",(identifier,))

    def release(self, identifier):
        with self._database() as db:
            db.execute("UPDATE remote_attempts SET state='released' WHERE id=? AND state='reserved'",(identifier,))

    def set_route_engine(self, job, engine):
        with self._database() as db:
            db.execute("UPDATE routed_requests SET engine=? WHERE id=?",(engine,job))

    def usage(self, owner, price):
        month = month_key()
        with self._database() as db:
            requests = db.execute("""
                SELECT engine,outcome,COUNT(*) AS count,SUM(cache_hit) AS hits,SUM(duplicate_count) AS duplicates
                FROM routed_requests WHERE month=? AND owner=? GROUP BY engine,outcome
            """,(month,owner)).fetchall()
            charged,reserved,calls,attempts = db.execute("""
                SELECT COALESCE(SUM(CASE WHEN state='sent' THEN price END),0),
                       COALESCE(SUM(CASE WHEN state='reserved' THEN price END),0),
                       COALESCE(SUM(api_calls),0), COUNT(CASE WHEN state='sent' THEN 1 END)
                FROM remote_attempts WHERE month=?
            """,(month,)).fetchone()
            avoided, = db.execute("""
                SELECT COUNT(*) FROM routed_requests r
                WHERE r.month=? AND r.owner=? AND r.outcome='succeeded' AND NOT EXISTS(
                    SELECT 1 FROM remote_attempts a WHERE a.job=r.id AND a.state='sent')
            """,(month,owner)).fetchone()
        return {"month":month,"engines":[dict(row) for row in requests],"spent_paise":charged,
                "reserved_paise":reserved,"api_calls":calls,"remote_attempts":attempts,
                "local_or_cached_successes":avoided,"estimated_savings_paise":avoided*price}
