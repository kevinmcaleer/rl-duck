# Duck fleet: one training queue for all the Macs

A small server in Docker holds one job queue, a results table and every
finished policy. Each Mac runs a worker that:

1. takes the next job it can handle;
2. trains it with `duckmac.train`, keeping the Mac awake;
3. uploads the policy;
4. scores it on the test track.

The dashboard shows the queue, the results and what each Mac is doing.

```
 M4 Pro ─┐                         ┌─ dashboard  http://<host>:8642
 M6 mini ─┼── worker ── HTTP ──> duckfleet (Docker) ── /data: fleet.db + policies
 M2 mini ─┤
 M1 MBP  ─┘
```

Each Mac trains a whole job on its own. A single run isn't split across Macs,
because each training round would wait for the slowest one and move about
200 MB over the network. Running several jobs at once is the speed-up: seeds,
variants and skills in parallel.

## 1. Start the server (home lab, NAS or any Docker host)

```bash
cd rl-duck/training/fleet
FLEET_TOKEN=pick-a-secret docker compose up -d --build
```

- **Dashboard:** open `http://<host>:8642`.
- **Data:** the queue, results and uploaded policies live in `./data`, so they
  survive rebuilds.
- **Docker Swarm:** `docker stack deploy` ignores `build:`, so build the image
  first (`docker build -t duckfleet .`) and push it to your registry, or pin
  the service to the node that has the image.
- **No Docker:** `FLEET_DATA=./data python server/app.py` runs the same
  server. It needs only Python's standard library.
- **Token:** with `FLEET_TOKEN` set, adding, cancelling and worker updates
  need it. Reading the dashboard doesn't, so keep the port on your home network.

## 2. Start a worker on each Mac

Once per Mac, run `bash training/mac/setup.sh` as usual. Then:

```bash
cd rl-duck/training/mac
export DUCK_FLEET=http://<host>:8642 DUCK_FLEET_TOKEN=pick-a-secret
uv run python -m duckmac.fleet worker
```

- **Name:** the worker shows up under the Mac's computer name.
- **Big and small jobs:** Macs with 12 or more cores (the M4 Pro and the M6
  mini) take big jobs. The M1 and M2 take small ones. Use `--tier big|small` to
  override.
- **Keeping awake:** the worker keeps the Mac awake while it trains.
- **Stopping:** Ctrl-C stops it. The job goes back in the queue for that same
  Mac, because its checkpoints are there. When the worker starts again, the run
  carries on from its newest checkpoint.
- **If a Mac disappears:** another Mac may take the job after 10 minutes, but
  it starts the run from scratch.

## 3. Queue jobs

From any Mac, or with **+ Add job** on the dashboard:

```bash
uv run python -m duckmac.fleet add walk_m6_bam --env walk_m6 --steps 300M --seeds 3 --tier big
uv run python -m duckmac.fleet add getup_b --env getup --steps 100M --from champion:getup
uv run python -m duckmac.fleet add walk_nopush --env walk --steps 50M --note "no shoves" -- --set push.enable=False
uv run python -m duckmac.fleet list
uv run python -m duckmac.fleet cancel 12
```

- **`--seeds 3`:** queues `walk_m6_bam_s0`, `_s1` and `_s2`, so three Macs can
  run them at once.
- **`--from`:** takes `champion:<env>` (the best finished policy for that env),
  `job:<id or name>`, or a path on the Mac. The worker downloads fleet policies
  itself.
- **`--on <mac>`:** pins a job to one Mac. `--priority` moves it up the queue.
- **Train settings:** everything after `--` goes to `duckmac.train` unchanged.

## The test track

When a run finishes, its Mac scores the policy and posts the results. Each test
lasts 20 s. The score is the share of ducks that fell.

- **Standard:** 256 ducks, random commands, shoves and randomized physics, as
  in training.
- **Walking envs** (`walk`, `walk_m6`, `rough`, `bigstep`) also get:
  - forward 0.1 m/s;
  - backward 0.1 m/s;
  - turn left 0.5 rad/s;
  - turn right 0.5 rad/s.

  These run on 64 ducks each, with shoves but no physics randomization.

The **champion** for each env (★ on the dashboard) is the finished run with
the fewest falls on the standard test, with reward per second breaking ties.
`champion:<env>` always means that one.

To score a policy by hand, run
`python -m duckmac.fleet test policy.onnx --env walk_m6`.

## API

The worker and the dashboard use this API:

| | |
|---|---|
| `GET /api/state` | Macs, jobs, results and champions |
| `POST /api/jobs` | add jobs: `{name, env, steps, seeds, start_from, min_tier, pin, priority, args, note}` |
| `POST /api/jobs/<id>/cancel`, `retry`, `up`, `down` | manage a job |
| `GET /api/files/<id>/<file>` | download a run's ONNX, progress.csv or config.json |
| `GET /api/resolve?ref=champion:walk_m6` | which policy a ref means |

Worker-only endpoints are `/api/heartbeat`, `/api/claim`,
`/api/jobs/<id>/finish`, `/api/jobs/<id>/results` and the file upload.
