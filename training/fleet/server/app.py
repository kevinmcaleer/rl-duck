"""duck fleet coordinator: one job queue, one results table, many Macs.

Runs in Docker on the home lab (see ../README.md). Each Mac runs
`python -m duckmac.fleet worker --server http://<this host>:8642`, which asks
here for its next job, reports progress every few seconds, uploads the
finished policy and posts its test-track scores.

Standard library only: an HTTP server, SQLite in /data/fleet.db, and
uploaded files under /data/files/<job id>/.

Writes need the X-Fleet-Token header when FLEET_TOKEN is set. Reads are open
to anyone who can reach the port, so keep it on the home network.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

DATA = Path(os.environ.get("FLEET_DATA", "/data"))
TOKEN = os.environ.get("FLEET_TOKEN", "")
PORT = int(os.environ.get("FLEET_PORT", "8642"))
STATIC = Path(__file__).with_name("static")
OFFLINE_AFTER = 90  # seconds without a heartbeat before a Mac shows as offline
HINT_EXPIRES = 600  # a requeued job waits this long for the Mac that has its checkpoints
TIERS = {"small": 0, "big": 1}
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
FILE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
MAX_UPLOAD = 64 * 1024 * 1024

SCHEMA = """
create table if not exists jobs (
  id integer primary key autoincrement,
  name text not null,
  env text not null,
  steps text not null,
  seed integer not null default 0,
  start_from text not null default '',
  args text not null default '[]',
  min_tier text not null default 'small',
  pin text not null default '',
  hint text not null default '',
  priority integer not null default 0,
  status text not null default 'queued',
  worker text not null default '',
  progress text not null default '{}',
  error text not null default '',
  policy text not null default '',
  note text not null default '',
  created real not null,
  started real,
  finished real
);
create table if not exists workers (
  name text primary key,
  info text not null default '{}',
  state text not null default 'idle',
  job_id integer,
  progress text not null default '{}',
  log text not null default '',
  last_seen real not null
);
create table if not exists results (
  id integer primary key autoincrement,
  job_id integer not null,
  test text not null,
  fell real,
  reward_per_s real,
  detail text not null default '{}',
  created real not null
);
"""


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute("pragma journal_mode=wal")
        self.db.executescript(SCHEMA)
        self.lock = threading.Lock()

    def q(self, sql, *args):
        with self.lock:
            return [dict(r) for r in self.db.execute(sql, args).fetchall()]

    def x(self, sql, *args):
        with self.lock:
            cur = self.db.execute(sql, args)
            return cur.lastrowid


store: Store


# ---------------------------------------------------------------- state
def worker_online(w: dict, now: float) -> bool:
    return now - w["last_seen"] < OFFLINE_AFTER


def champions(results: list[dict], jobs: dict[int, dict]) -> dict[str, int]:
    """Best job per env on the 'standard' test: fewest falls, then most reward."""
    best: dict[str, tuple] = {}
    for r in results:
        if r["test"] != "standard" or r["fell"] is None:
            continue
        job = jobs.get(r["job_id"])
        if not job or job["status"] != "done":
            continue
        key = (r["fell"], -(r["reward_per_s"] or 0.0))
        if job["env"] not in best or key < best[job["env"]][0]:
            best[job["env"]] = (key, job["id"])
    return {env: v[1] for env, v in best.items()}


def state() -> dict:
    now = time.time()
    jobs = store.q("select * from jobs order by id")
    for j in jobs:
        j["args"] = json.loads(j["args"])
        j["progress"] = json.loads(j["progress"])
    workers = store.q("select * from workers order by name")
    for w in workers:
        w["info"] = json.loads(w["info"])
        w["progress"] = json.loads(w["progress"])
        w["online"] = worker_online(w, now)
        w["seen_ago"] = round(now - w["last_seen"])
    results = store.q("select * from results order by id")
    for r in results:
        r["detail"] = json.loads(r["detail"])
    by_id = {j["id"]: j for j in jobs}
    envs = sorted({e for w in workers for e in w["info"].get("envs", [])})
    return {
        "now": now,
        "jobs": jobs,
        "workers": workers,
        "results": results,
        "champions": champions(results, by_id),
        "envs": envs,
    }


# ---------------------------------------------------------------- queue
def add_jobs(body: dict) -> list[int]:
    name = str(body.get("name", "")).strip()
    env = str(body.get("env", "")).strip()
    if not NAME_RE.match(name) or not env:
        raise ValueError("name (letters, digits, _ . -) and env are required")
    seeds = max(1, min(16, int(body.get("seeds", 1))))
    seed0 = int(body.get("seed", 0))
    tier = str(body.get("min_tier", "small"))
    if tier not in TIERS:
        raise ValueError("min_tier is small or big")
    args = body.get("args", [])
    if isinstance(args, str):
        args = args.split()
    if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
        raise ValueError("args is a list of strings")
    names = [name if seeds == 1 else f"{name}_s{seed0 + i}" for i in range(seeds)]
    taken = {r["name"] for r in store.q("select name from jobs where status != 'cancelled'")}
    clash = [n for n in names if n in taken]
    if clash:
        raise ValueError(f"run name already used: {', '.join(clash)}")
    ids = []
    for i, n in enumerate(names):
        ids.append(store.x(
            "insert into jobs (name, env, steps, seed, start_from, args, min_tier, pin, priority,"
            " note, created) values (?,?,?,?,?,?,?,?,?,?,?)",
            n, env, str(body.get("steps", "300M")), seed0 + i, str(body.get("start_from", "")),
            json.dumps(args), tier, str(body.get("pin", "")), int(body.get("priority", 0)),
            str(body.get("note", ""))[:500], time.time()))
    return ids


def claim(worker: str, tier: str) -> dict | None:
    now = time.time()
    online = {w["name"] for w in store.q("select * from workers") if worker_online(w, now)}
    rank = TIERS.get(tier, 0)
    with store.lock:
        rows = store.db.execute(
            "select * from jobs where status='queued' order by priority desc, id").fetchall()
        for r in rows:
            j = dict(r)
            if TIERS.get(j["min_tier"], 0) > rank:
                continue
            if j["pin"] and j["pin"] != worker:
                continue
            # a requeued job goes back to the Mac holding its checkpoints, unless it's gone
            if j["hint"] and j["hint"] != worker and (
                    j["hint"] in online or now - (j["finished"] or 0) < HINT_EXPIRES):
                continue
            store.db.execute(
                "update jobs set status='running', worker=?, started=coalesce(started, ?),"
                " error='' where id=? and status='queued'", (worker, now, j["id"]))
            j["status"], j["worker"] = "running", worker
            j["args"] = json.loads(j["args"])
            return j
    return None


def heartbeat(body: dict) -> dict:
    name = str(body.get("worker", ""))
    if not NAME_RE.match(name):
        raise ValueError("bad worker name")
    now = time.time()
    st = str(body.get("state", "idle"))
    job_id = body.get("job_id")
    progress = body.get("progress") or {}
    info = body.get("info")
    store.x(
        "insert into workers (name, info, state, job_id, progress, log, last_seen) values (?,?,?,?,?,?,?)"
        " on conflict(name) do update set info=coalesce(?, info), state=?, job_id=?, progress=?,"
        " log=?, last_seen=?",
        name, json.dumps(info or {}), st, job_id, json.dumps(progress), str(body.get("log", ""))[-6000:], now,
        json.dumps(info) if info else None, st, job_id, json.dumps(progress),
        str(body.get("log", ""))[-6000:], now)
    if job_id is not None:
        store.x("update jobs set progress=? where id=? and worker=?", json.dumps(progress), job_id, name)
    if st == "starting":
        # this Mac's worker (re)started: anything it was running goes back in the queue for it
        for j in store.q("select id from jobs where status in ('running','testing') and worker=?", name):
            store.x("update jobs set status='queued', hint=?, finished=?, note=note || ?"
                    " where id=?", name, now, " [requeued after worker restart]", j["id"])
    reply = {"ok": True}
    if job_id is not None:
        rows = store.q("select status from jobs where id=?", job_id)
        if rows and rows[0]["status"] == "cancelled":
            reply["cancel"] = True
    return reply


def finish(job_id: int, body: dict) -> None:
    status = body.get("status")
    now = time.time()
    if status == "testing":
        store.x("update jobs set status='testing', policy=? where id=? and status='running'",
                str(body.get("policy", "")), job_id)
    elif status == "done":
        store.x("update jobs set status='done', finished=?, policy=coalesce(nullif(?, ''), policy)"
                " where id=? and status in ('running','testing')", now, str(body.get("policy", "")), job_id)
    elif status == "failed":
        store.x("update jobs set status='failed', finished=?, error=? where id=? and status in"
                " ('running','testing')", now, str(body.get("error", ""))[-4000:], job_id)
    elif status == "interrupted":
        worker = str(body.get("worker", ""))
        store.x("update jobs set status='queued', hint=?, finished=? where id=? and status in"
                " ('running','testing')", worker, now, job_id)
    else:
        raise ValueError("status is testing, done, failed or interrupted")


def job_action(job_id: int, action: str) -> None:
    if action == "cancel":
        store.x("update jobs set status='cancelled', finished=? where id=? and status in"
                " ('queued','running','testing')", time.time(), job_id)
    elif action == "retry":
        store.x("update jobs set status='queued', worker='', error='', progress='{}', started=null,"
                " finished=null where id=? and status in ('failed','cancelled')", job_id)
    elif action in ("up", "down"):
        store.x(f"update jobs set priority=priority {'+' if action == 'up' else '-'} 1 where id=?", job_id)
    else:
        raise ValueError("unknown action")


def resolve(ref: str) -> dict:
    """champion:<env> or job:<id> or job:<name> -> the job whose policy to download."""
    kind, _, val = ref.partition(":")
    if kind == "champion":
        st = state()
        jid = st["champions"].get(val)
        if jid is None:
            raise LookupError(f"no champion for {val} yet")
    elif kind == "job":
        rows = store.q("select id from jobs where id=? or name=?", val, val)
        if not rows:
            raise LookupError(f"no job {val}")
        jid = rows[0]["id"]
    else:
        raise ValueError("use champion:<env> or job:<id or name>")
    job = store.q("select * from jobs where id=?", jid)[0]
    if not job["policy"]:
        raise LookupError(f"job {job['name']} has no uploaded policy")
    return {"job_id": jid, "name": job["name"], "file": job["policy"],
            "url": f"/api/files/{jid}/{job['policy']}"}


# ---------------------------------------------------------------- HTTP
class Handler(BaseHTTPRequestHandler):
    server_version = "duckfleet/1"

    def log_message(self, fmt, *args):  # quieter: only errors
        pass

    def _send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200):
        self._send(code, json.dumps(obj).encode(), "application/json")

    def _err(self, code: int, msg: str):
        self._json({"error": msg}, code)

    def _body(self) -> bytes:
        n = int(self.headers.get("Content-Length") or 0)
        if n > MAX_UPLOAD:
            raise ValueError("upload too large")
        return self.rfile.read(n) if n else b""

    def _authorised(self) -> bool:
        return not TOKEN or self.headers.get("X-Fleet-Token") == TOKEN

    def do_GET(self):
        u = urlparse(self.path)
        p = u.path
        try:
            if p in ("/", "/index.html"):
                return self._send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
            if p == "/api/state":
                return self._json(state())
            if p == "/api/resolve":
                ref = parse_qs(u.query).get("ref", [""])[0]
                return self._json(resolve(ref))
            m = re.match(r"^/api/files/(\d+)/([^/]+)$", p)
            if m and FILE_RE.match(m.group(2)):
                f = DATA / "files" / m.group(1) / m.group(2)
                if f.is_file():
                    return self._send(200, f.read_bytes(), "application/octet-stream")
            return self._err(404, "not found")
        except LookupError as e:
            return self._err(404, str(e))
        except ValueError as e:
            return self._err(400, str(e))

    def do_POST(self):
        p = urlparse(self.path).path
        if not self._authorised():
            return self._err(401, "missing or wrong X-Fleet-Token")
        try:
            m = re.match(r"^/api/files/(\d+)/([^/]+)$", p)
            if m:
                if not FILE_RE.match(m.group(2)):
                    raise ValueError("bad file name")
                folder = DATA / "files" / m.group(1)
                folder.mkdir(parents=True, exist_ok=True)
                tmp = folder / (m.group(2) + ".part")
                tmp.write_bytes(self._body())
                tmp.replace(folder / m.group(2))
                return self._json({"ok": True})
            body = json.loads(self._body() or b"{}")
            if p == "/api/jobs":
                return self._json({"ids": add_jobs(body)})
            if p == "/api/heartbeat":
                return self._json(heartbeat(body))
            if p == "/api/claim":
                return self._json({"job": claim(str(body.get("worker", "")), str(body.get("tier", "small")))})
            m = re.match(r"^/api/jobs/(\d+)/(finish|cancel|retry|up|down)$", p)
            if m:
                jid = int(m.group(1))
                if m.group(2) == "finish":
                    finish(jid, body)
                else:
                    job_action(jid, m.group(2))
                return self._json({"ok": True})
            m = re.match(r"^/api/jobs/(\d+)/results$", p)
            if m:
                now = time.time()
                for r in body.get("results", []):
                    store.x("insert into results (job_id, test, fell, reward_per_s, detail, created)"
                            " values (?,?,?,?,?,?)", int(m.group(1)), str(r["test"])[:40],
                            r.get("fell"), r.get("reward_per_s"), json.dumps(r.get("detail", {})), now)
                return self._json({"ok": True})
            return self._err(404, "not found")
        except (ValueError, KeyError, json.JSONDecodeError) as e:
            return self._err(400, str(e))


def main():
    global store
    store = Store(DATA / "fleet.db")
    srv = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    print(f"duck fleet on :{PORT}, data in {DATA}, token {'on' if TOKEN else 'off'}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
