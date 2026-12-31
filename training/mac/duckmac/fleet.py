"""Share one training queue across several Macs.

A small server in Docker (training/fleet) holds the queue, a results table
and every finished policy. Each Mac runs a worker that takes the next job it
can handle, trains it with duckmac.train, uploads the policy and scores it on
the test track. The dashboard shows the queue, the results and what each Mac
is doing.

    export DUCK_FLEET=http://homelab.local:8642      # and DUCK_FLEET_TOKEN if set
    python -m duckmac.fleet worker                    # on each Mac (keeps it awake)
    python -m duckmac.fleet add walk_m6_bam --env walk_m6 --steps 300M --seeds 3 --tier big
    python -m duckmac.fleet add getup_b --env getup --steps 100M --from champion:getup
    python -m duckmac.fleet add walk_quick --env walk --steps 50M -- --set push.enable=False
    python -m duckmac.fleet list
    python -m duckmac.fleet cancel 12
    python -m duckmac.fleet test policy.onnx --env walk_m6   # the test track on its own

--from takes champion:<env> (the best finished policy for that env so far),
job:<id or name>, or anything duckmac.train --from takes on that Mac.
Everything after -- goes to duckmac.train unchanged.

Big jobs (--tier big) go only to Macs with 12 or more CPU cores (M4 Pro,
M6 mini); the worker decides its own tier unless given --tier.
If a Mac's worker stops mid-job, the job goes back in the queue for that Mac
(its checkpoints are there) and the run carries on where it left off; after
10 minutes without that Mac, any Mac may take it and start it again.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]  # training/mac
CACHE = Path.home() / ".duckfleet"
WALK_ENVS = {"walk", "walk_m6", "rough", "bigstep"}


# ---------------------------------------------------------------- client
class Fleet:
    def __init__(self, server: str | None, token: str | None):
        server = server or os.environ.get("DUCK_FLEET")
        if not server:
            sys.exit("Set DUCK_FLEET=http://<host>:8642 or pass --server")
        self.base = server.rstrip("/")
        self.token = token if token is not None else os.environ.get("DUCK_FLEET_TOKEN", "")

    def _req(self, method: str, path: str, body=None, raw: bytes | None = None, timeout=30):
        data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
        req = urllib.request.Request(self.base + path, data=data, method=method)
        if raw is None:
            req.add_header("Content-Type", "application/json")
        if self.token:
            req.add_header("X-Fleet-Token", self.token)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                payload = r.read()
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="replace")
            try:
                msg = json.loads(msg).get("error", msg)
            except ValueError:
                pass
            raise RuntimeError(f"{method} {path}: {e.code} {msg}") from None
        return payload

    def get(self, path):
        return json.loads(self._req("GET", path))

    def post(self, path, body=None):
        return json.loads(self._req("POST", path, body or {}))

    def upload(self, job_id: int, file: Path):
        self._req("POST", f"/api/files/{job_id}/{file.name}", raw=file.read_bytes(), timeout=300)

    def download(self, path: str, dest: Path):
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        tmp.write_bytes(self._req("GET", path, timeout=300))
        tmp.replace(dest)


# ---------------------------------------------------------------- this Mac
def sysctl(key: str) -> str:
    try:
        out = subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, timeout=3)
        return out.stdout.strip() if out.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def mac_info() -> dict:
    name = ""
    if sys.platform == "darwin":
        try:
            name = subprocess.run(["scutil", "--get", "ComputerName"], capture_output=True,
                                  text=True, timeout=3).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    perf = sysctl("hw.perflevel0.physicalcpu")
    mem = sysctl("hw.memsize")
    from . import envs

    return {
        "computer": name or socket.gethostname(),
        "chip": sysctl("machdep.cpu.brand_string") or platform.processor() or platform.machine(),
        "perf_cores": int(perf) if perf.isdigit() else None,
        "cores": os.cpu_count(),
        "memory_gb": round(int(mem) / 2**30) if mem.isdigit() else None,
        "os": platform.platform(terse=True),
        "envs": sorted(envs.ENVS),
    }


def default_name(info: dict) -> str:
    n = re.sub(r"[^A-Za-z0-9_.-]+", "-", info["computer"]).strip("-.") or "mac"
    return n[:64]


def default_tier(info: dict) -> str:
    # 12+ cores (M4 Pro, M6 mini) take the big jobs; an 8-10 core M1/M2 takes the small ones
    return "big" if (info.get("cores") or 0) >= 12 else "small"


# ---------------------------------------------------------------- test track
def test_track(env_name: str, policy: Path, playground=None, seconds: float = 20.0, seed: int = 1) -> list[dict]:
    """Score a policy the same way every time.

    standard: random commands, shoves and randomized physics (as in training).
    Walking envs also get forward, backward and both turns, held for the whole
    test, with shoves but no physics randomization.
    """
    from . import envs
    from .evaluate import evaluate

    cls = envs.make(env_name)
    tests = [("standard", None, 256, True)]
    if env_name in WALK_ENVS:
        tests += [
            ("forward", [0.1, 0, 0, 0, 0, 0, 0], 64, False),
            ("backward", [-0.1, 0, 0, 0, 0, 0, 0], 64, False),
            ("turn_left", [0, 0, 0.5, 0, 0, 0, 0], 64, False),
            ("turn_right", [0, 0, -0.5, 0, 0, 0, 0], 64, False),
        ]
    out = []
    for name, command, ducks, randomize in tests:
        cfg = cls.default_config()
        cfg.randomize.enable = randomize
        cfg.episode_length = 10**9
        env = cls(ducks, cfg, playground=playground, seed=seed)
        res = evaluate(env, str(policy), seconds, seed, command)
        out.append({
            "test": name,
            "fell": round(res["fell"], 4),
            "reward_per_s": round(res["reward_per_s"], 3),
            "detail": {"command": command, "ducks": ducks, "seconds": seconds,
                       "terms": {k: round(float(v), 4) for k, v in res["terms"].items()}},
        })
        print(f"  test {name:<11} fell {res['fell']:.0%}  reward/s {res['reward_per_s']:.2f}", flush=True)
    return out


# ---------------------------------------------------------------- worker
class Worker:
    def __init__(self, fleet: Fleet, name: str, tier: str, info: dict, a):
        self.fleet, self.name, self.tier, self.info, self.a = fleet, name, tier, info, a
        self.lock = threading.Lock()
        self.state = "starting"
        self.job: dict | None = None
        self.progress: dict = {}
        self.log: list[str] = []
        self.proc: subprocess.Popen | None = None
        self.cancelled = False
        self.stopping = False

    # -- reporting
    def say(self, line: str):
        print(line, flush=True)
        with self.lock:
            self.log = (self.log + [line])[-40:]

    def beat(self, send_info=False):
        with self.lock:
            body = {"worker": self.name, "state": self.state,
                    "job_id": self.job["id"] if self.job else None,
                    "progress": self.progress, "log": "\n".join(self.log)}
        if send_info:
            body["info"] = dict(self.info, tier=self.tier)
        try:
            reply = self.fleet.post("/api/heartbeat", body)
        except (RuntimeError, OSError) as e:
            print(f"(server unreachable: {e}; carrying on)", flush=True)
            return
        if reply.get("cancel") and self.proc and not self.cancelled:
            self.cancelled = True
            self.say("Cancelled from the dashboard: stopping this run.")
            self.proc.terminate()

    def heartbeat_loop(self):
        while not self.stopping:
            time.sleep(self.a.beat)
            self.read_progress()
            self.beat()

    def read_progress(self):
        job = self.job
        if not job or self.state != "training":
            return
        f = Path(self.a.out).expanduser() / job["name"] / "progress.csv"
        try:
            with open(f) as fh:
                rows = list(csv.DictReader(fh))
        except OSError:
            return
        if not rows:
            return
        last = rows[-1]
        total = parse_steps(job["steps"])
        step = int(float(last.get("step") or 0))
        sps = float(last.get("steps_per_s") or 0) or None
        recent = [float(r["steps_per_s"]) for r in rows[-10:] if r.get("steps_per_s")]
        avg = sum(recent) / len(recent) if recent else None
        p = {
            "step": step,
            "total": total,
            "return": _num(last.get("episode_return")),
            "fell": _num(last.get("fell_rate")),
            "steps_per_s": round(avg or sps or 0),
            "eta_min": round((total - step) / avg / 60, 1) if avg else None,
        }
        with self.lock:
            self.progress = p

    # -- the loop
    def run(self):
        self.say(f"Worker {self.name} ({self.info['chip']}, {self.info.get('perf_cores')} performance"
                 f" cores, tier {self.tier}) -> {self.fleet.base}")
        self.beat(send_info=True)  # 'starting': the server requeues anything this Mac left running
        self.state = "idle"
        self.beat()
        threading.Thread(target=self.heartbeat_loop, daemon=True).start()
        signal.signal(signal.SIGTERM, lambda *_: self.stop())
        try:
            while not self.stopping:
                try:
                    job = self.fleet.post("/api/claim", {"worker": self.name, "tier": self.tier}).get("job")
                except (RuntimeError, OSError) as e:
                    print(f"(server unreachable: {e}; retrying)", flush=True)
                    job = None
                if job is None:
                    if self.a.once:
                        break
                    time.sleep(self.a.poll)
                    continue
                self.do_job(job)
                if self.a.once:
                    break
        except KeyboardInterrupt:
            print("\nWorker stopped.", flush=True)
        finally:
            self.stopping = True
            with self.lock:
                self.state, self.job, self.progress = "offline", None, {}
            self.beat()

    def stop(self):
        """SIGTERM: stop the run (it keeps its checkpoints) and leave the loop."""
        self.stopping = True
        if self.proc and self.proc.poll() is None:
            self.say("Stopping: the run keeps its checkpoints and resumes when this worker starts again.")
            self.proc.terminate()  # duckmac.train resumes from its newest checkpoint

    def interrupted(self, job: dict):
        proc = self.proc
        if proc and proc.poll() is None:
            try:
                proc.wait(30)
            except subprocess.TimeoutExpired:
                proc.kill()
        try:
            self.fleet.post(f"/api/jobs/{job['id']}/finish", {"status": "interrupted", "worker": self.name})
        except (RuntimeError, OSError):
            pass

    def do_job(self, job: dict):
        with self.lock:
            self.job, self.state, self.progress, self.log = job, "preparing", {}, []
        self.cancelled = False
        self.say(f"== Job {job['id']} {job['name']}: {job['env']}, {job['steps']} steps, seed {job['seed']}")
        jid = job["id"]
        try:
            start_from = self.resolve_from(job.get("start_from", ""))
            cmd = [sys.executable, "-u", "-m", "duckmac.train", "--env", job["env"], "--run", job["name"],
                   "--out", str(Path(self.a.out).expanduser()), "--steps", job["steps"],
                   "--seed", str(job["seed"])]
            if start_from:
                cmd += ["--from", start_from]
            if self.a.playground:
                cmd += ["--playground", self.a.playground]
            cmd += list(job.get("args") or [])
            self.say("$ " + " ".join(cmd[2:]))
            with self.lock:
                self.state = "training"
            code = self.train(cmd)
            if self.cancelled:
                return
            if self.stopping:
                self.interrupted(job)
                return
            if code != 0:
                raise RuntimeError(f"duckmac.train exited with code {code}")
            run_dir = Path(self.a.out).expanduser() / job["name"]
            policy = newest_onnx(run_dir)
            if policy is None:
                raise RuntimeError(f"no .onnx in {run_dir}")
            for f in (policy, run_dir / "progress.csv", run_dir / "config.json"):
                if f.exists():
                    self.fleet.upload(jid, f)
            self.fleet.post(f"/api/jobs/{jid}/finish", {"status": "testing", "policy": policy.name})
            with self.lock:
                self.state = "testing"
            self.say(f"Test track for {policy.name}")
            results = test_track(job["env"], policy, self.a.playground, self.a.test_seconds)
            self.fleet.post(f"/api/jobs/{jid}/results", {"results": results})
            self.fleet.post(f"/api/jobs/{jid}/finish", {"status": "done", "policy": policy.name})
            self.say(f"== Job {jid} done")
        except KeyboardInterrupt:
            self.interrupted(job)
            raise
        except Exception as e:  # report and move on to the next job
            self.say(f"!! Job {jid} failed: {e}")
            try:
                with self.lock:
                    tail = "\n".join(self.log[-25:])
                self.fleet.post(f"/api/jobs/{jid}/finish", {"status": "failed", "error": tail})
            except (RuntimeError, OSError):
                pass
        finally:
            with self.lock:
                self.job, self.state, self.progress, self.proc = None, "idle", {}, None
            self.beat()

    def resolve_from(self, ref: str) -> str:
        if not ref or not ref.startswith(("champion:", "job:")):
            return ref
        info = self.fleet.get("/api/resolve?ref=" + urllib.parse.quote(ref))
        dest = CACHE / "policies" / str(info["job_id"]) / info["file"]
        if not dest.exists():
            self.say(f"Downloading {ref} ({info['name']}/{info['file']})")
            self.fleet.download(info["url"], dest)
        return str(dest)

    def train(self, cmd: list[str]) -> int:
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        self.proc = subprocess.Popen(cmd, cwd=HERE, env=env, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, bufsize=1)
        awake = None
        if sys.platform == "darwin" and shutil.which("caffeinate") and not self.a.allow_sleep:
            awake = subprocess.Popen(["caffeinate", "-dims", "-w", str(self.proc.pid)])
        for line in self.proc.stdout:
            self.say(line.rstrip())
        code = self.proc.wait()
        if awake:
            awake.terminate()
        return code


def _num(v):
    try:
        return round(float(v), 4)
    except (TypeError, ValueError):
        return None


def parse_steps(text: str) -> int:
    t = str(text).strip().upper().replace("_", "")
    mult = {"K": 1e3, "M": 1e6, "B": 1e9}.get(t[-1:], 1)
    return int(float(t[:-1] if t[-1:] in "KMB" else t) * mult)


def newest_onnx(folder: Path) -> Path | None:
    files = [f for f in folder.glob("*.onnx") if f.stem.rsplit("_", 1)[-1].isdigit()]
    files.sort(key=lambda p: int(p.stem.rsplit("_", 1)[-1]))
    return files[-1] if files else None


# ---------------------------------------------------------------- CLI
def cmd_worker(a):
    info = mac_info()
    tier = a.tier if a.tier != "auto" else default_tier(info)
    Worker(Fleet(a.server, a.token), a.name or default_name(info), tier, info, a).run()


def cmd_add(a):
    body = {"name": a.name, "env": a.env, "steps": a.steps, "seed": a.seed, "seeds": a.seeds,
            "start_from": a.start_from or "", "min_tier": a.tier, "pin": a.on or "",
            "priority": a.priority, "note": a.note or "", "args": a.train_args}
    ids = Fleet(a.server, a.token).post("/api/jobs", body)["ids"]
    print(f"Queued job{'s' if len(ids) > 1 else ''} {', '.join(map(str, ids))}")


def cmd_list(a):
    st = Fleet(a.server, a.token).get("/api/state")
    print("Macs:")
    for w in st["workers"]:
        p = w["progress"]
        doing = w["state"] if w["online"] else f"offline ({w['seen_ago'] // 60} min)"
        if w["job_id"] and p.get("total"):
            doing += f" job {w['job_id']} {p['step'] / p['total']:.0%}, {p.get('steps_per_s', 0):,} steps/s"
        print(f"  {w['name']:<24} {w['info'].get('chip', ''):<20} {doing}")
    print("Queue:")
    for j in st["jobs"]:
        if j["status"] in ("queued", "running", "testing", "failed"):
            print(f"  {j['id']:>4} {j['status']:<9} {j['name']:<24} {j['env']:<10} {j['steps']:>6}"
                  f" {j['worker'] or j['pin'] or ('big Macs' if j['min_tier'] == 'big' else '')}")
    champ = st["champions"]
    print("Champions:", ", ".join(f"{e}: job {i}" for e, i in champ.items()) or "none yet")


def cmd_action(a):
    Fleet(a.server, a.token).post(f"/api/jobs/{a.id}/{a.cmd}")
    print(f"{a.cmd}: job {a.id}")


def cmd_test(a):
    test_track(a.env, Path(a.policy), a.playground, a.seconds)


def main(argv=None):
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    argv = list(sys.argv[1:] if argv is None else argv)
    train_args: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, train_args = argv[:i], argv[i + 1:]
    p = argparse.ArgumentParser(prog="duckmac.fleet", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--server", help="coordinator URL (default $DUCK_FLEET)")
    p.add_argument("--token", help="coordinator token (default $DUCK_FLEET_TOKEN)")
    sub = p.add_subparsers(dest="cmd", required=True)

    w = sub.add_parser("worker", help="train jobs from the queue on this Mac")
    w.add_argument("--name", help="this Mac's name on the dashboard (default: its computer name)")
    w.add_argument("--tier", default="auto", choices=["auto", "big", "small"])
    w.add_argument("--out", default="checkpoints", help="run folder, as duckmac.train --out")
    w.add_argument("--playground")
    w.add_argument("--test-seconds", type=float, default=20.0)
    w.add_argument("--beat", type=float, default=10.0, help="seconds between progress reports")
    w.add_argument("--poll", type=float, default=20.0, help="seconds between queue checks when idle")
    w.add_argument("--once", action="store_true", help="do one job (or none) and exit")
    w.add_argument("--allow-sleep", action="store_true", help="don't keep the Mac awake while training")
    w.set_defaults(fn=cmd_worker)

    ad = sub.add_parser("add", help="queue a training job (args after -- go to duckmac.train)")
    ad.add_argument("name", help="run name; with --seeds N, names get _s0, _s1, ...")
    ad.add_argument("--env", required=True)
    ad.add_argument("--steps", default="300M")
    ad.add_argument("--seed", type=int, default=0)
    ad.add_argument("--seeds", type=int, default=1, help="queue this many runs with different seeds")
    ad.add_argument("--from", dest="start_from", help="champion:<env>, job:<id|name>, or a path on the Mac")
    ad.add_argument("--tier", default="small", choices=["small", "big"], help="big: only the big Macs")
    ad.add_argument("--on", help="only this Mac (its dashboard name)")
    ad.add_argument("--priority", type=int, default=0)
    ad.add_argument("--note")
    ad.set_defaults(fn=cmd_add)

    sub.add_parser("list", help="Macs, queue and champions").set_defaults(fn=cmd_list)
    for c in ("cancel", "retry"):
        x = sub.add_parser(c, help=f"{c} a job")
        x.add_argument("id", type=int)
        x.set_defaults(fn=cmd_action)

    t = sub.add_parser("test", help="run the test track on one policy")
    t.add_argument("policy")
    t.add_argument("--env", required=True)
    t.add_argument("--seconds", type=float, default=20.0)
    t.add_argument("--playground")
    t.set_defaults(fn=cmd_test)

    a = p.parse_args(argv)
    a.train_args = train_args
    try:
        a.fn(a)
    except RuntimeError as e:
        sys.exit(f"duckmac.fleet: {e}")


if __name__ == "__main__":
    main()
