---
name: controlroom
description: >
  Use before running test suites, builds, compiles, training, inference, renders,
  asset bakes, or any heavy CPU/RAM/GPU job on a Linux workstation where
  controlroom is installed. Also use for timing-sensitive tests, RAM standby
  pauses, broker wait messages, exit 75, and questions about queued work.
---

# controlroom

`controlroom` coordinates heavy CPU, RAM and GPU jobs across agents and projects
on a shared Linux workstation. Always route heavy work through it instead of
running bare commands, checking free RAM yourself, or taking ad-hoc locks.

## 1. Check whether controlroom is installed

```sh
command -v controlroom && controlroom where
```

If `controlroom` is not on `PATH`, check for a local checkout (`bin/controlroom`)
or an existing state dir (`$CONTROLROOM_STATE` or `~/.local/state/controlroom`).
If the machine has none of these, this skill does not apply: run the job as you
normally would. Otherwise run `controlroom kinds` to see this machine's kinds
and class slots.

## 2. When to use `run` vs `submit`

Anything under ~2 GiB RAM, <= 4 threads (or under a minute) and no GPU can run
directly. Everything heavier goes through `controlroom`:

- **`controlroom run`** — interactive / blocking heavy work that should start as
  soon as it fits and dies with your shell: test suites, compiles, bakes,
  simulations, offscreen renders, GPU editors.
  ```sh
  controlroom run --kind KIND [options] -- CMD...
  ```
  Common options: `--name N`, `--project P`, `--agent A`, `--note TEXT`,
  `--ram-gib G`, `--max-gib G`, `--swap-gib G`, `--cpus C`, `--cpu-limit C`,
  `--vram-mib M`, `--gpu`, `--prio low|normal|high`, `--nice N`, `--wait-s S`
  (default `1200`). Passing `--ram-gib` sets `--max-gib` to 1.5x and `--swap-gib`
  to 0.5x unless overridden. Inside a brokered job (`$BROKER_LEASE` set), a
  nested `run` execs directly.

  Keep `--name` stable across repeated runs: the broker learns their peaks.
  Use `--no-standby` on the **outermost** run for timing tests, network
  timeouts or benchmarks. The job keeps its full request and the broker asks
  Linux to protect its sibling hardware threads. Other work can use measured
  idle CPU capacity. Do not assume exclusive CPU time. Example:
  ```sh
  controlroom run --kind suite --name latency --no-standby -- pytest tests/latency
  ```

- **`controlroom submit`** — long GPU jobs (training, long evals) that wait
  their fair turn on disk, one queued job at a time on the local GPU. The queue
  is kept through a reboot; a job the reboot interrupted waits for
  `controlroom requeue ID` (or the owner's `controlroom resume`):
  ```sh
  controlroom submit --agent YOU --name N --est-min M [options] -- CMD...
  ```
  Requires `--agent` (or `$CONTROLROOM_AGENT`), `--name`, and honest `--est-min`.
  Common options: `--project P`, `--prio 0|1|2`, `--vram-mib M` (default `7000`),
  `--ram-gib G`, `--max-gib G`, `--swap-gib G`, `--cpus C`, `--resumable`,
  `--run-dir DIR`, `--progress-file F --total-steps S`, `--log PATH`,
  `--detach`. Without `--detach`, waits and
  exits with the job's code (use `controlroom wait ID` later if detached).

## 3. Choosing `--kind` and declaring resources

Pick the kind that matches the workload (defaults assume ~64 GB RAM / 24 threads
/ 10 GB GPU; check `controlroom kinds` for this box's actual values):

| kind | use for | default RAM need / limit | CPUs | VRAM MiB |
|---|---|---|---|---|
| `script` | default general job | 4 / 8 GiB | 4 | 0 |
| `small` | quick CPU job (<= 15 min; 2 slots, nice 19) | 4 / 6 GiB | 1 | 0 |
| `suite` | test suite or heavy CPU run (1 slot, nice 15) | 12 / 18 GiB | 4 | 0 |
| `build` | compile / link | 5 / 8 GiB | 8 | 0 |
| `headless` | engine or sim without GPU | 3 / 4.5 GiB | 4 | 0 |
| `commandlet` | headless editor commandlet | 5 / 8 GiB | 6 | 0 |
| `bake` | asset bake | 6 / 9 GiB | 8 | 0 |
| `render` | offscreen GPU render | 5 / 8 GiB | 6 | 3900 |
| `editor` | full GPU editor (1 slot) | 12 / 18 GiB | 12 | 3900 |

- **Any command that opens a GPU device must declare VRAM**: use `--kind render`
  or `editor`, or pass `--vram-mib M` (any `M > 0` marks it a GPU job; `--gpu`
  requires `--vram-mib > 0`). Undeclared GPU use is detected, counted and
  flagged.
- Declare honest overrides (`--ram-gib`, `--cpus`, `--vram-mib`) when your job
  differs from the kind's defaults. Exceeding `MemoryMax` gets the scope killed
  by the kernel or stopped by the guard at 97%.

## 4. Exit codes

| code | from `run` / `lease` | from `submit` / `wait` |
|---|---|---|
| CMD's | command ran and exited with its code | command ran (job's own 75/125/126 mapped to 1) |
| `75` | waited `--wait-s` and never started — **try again later** | interrupted (pause, reboot, make-room, guard) |
| `64` | refused (unknown kind, bad flags, GPU without VRAM, need can never fit) | — |
| `70` | broker/systemd failed (e.g. outside user manager, bad config) | — |
| `1` | — | refused by queue (stderr says why) |
| `2` | bad command line | bad command line |
| `125` | — | cancelled |
| `126` | — | could not be started (log error or wrapper failed) |
| `127` | — | command inside card could not be executed |
| `128+n` | job or supervisor got signal `n` | waiter got signal `n` (SIGINT on `submit` cancels) |

## 5. Checking status and reading wait reasons

```sh
controlroom status          # GPU queue + broker resources in one screen (--json)
controlroom queue status    # full GPU queue view
controlroom broker status   # full RAM/CPU/VRAM/slots view
controlroom note --agent YOU "one-line progress note"
```

**RAM standby** means a job has already started with a lower memory throttle.
If the guard parks it, let it resume in place. Don't submit a second copy.
Wall-clock deadlines outside the process keep running while it is frozen.

When `run` waits, `[broker] NAME: waiting N s: WHY` prints the exact reason:
- `RAM: needs ...` / `CPU: ...` / `VRAM: needs ...` — wait for running jobs to finish.
- `N of MAX GPU jobs run (...)` or `CLASS: N of N slots taken (...)` — slot cap reached.
- `behind NAME, which waits for ...` — preserving FIFO/fair order behind an earlier waiter.
- `project P is on hold (...)`, `the user asked for room (...)`, or `paused: ...` — human hold; report and wait.

## 6. Never

- Never run heavy suites, builds, training, renders or GPU editors outside `controlroom`.
- Never work around a wait or exit 75: no `--wait-s 0` retry loops, no picking a
  smaller/non-GPU kind, no under-declaring RAM/VRAM/CPUs, and never `--kind game`.
- Never `cancel`, `stop`, `interrupt`, `pause`, `unpause`, `bump`, `hold` or
  `release` jobs that are not yours; never use `pkill -f` or `killall` (use
  `controlroom cancel --kill ID` for your own queued job).
- Never unlock the web page, edit `~/.local/state/controlroom` or its lock files
  by hand, or change machine limits/settings (`settings`, `limit`, `project`,
  `room`) on the owner's behalf.

For fuller documentation, see [docs/AGENTS_QUICKSTART.md](../../docs/AGENTS_QUICKSTART.md)
and [docs/REFERENCE.md](../../docs/REFERENCE.md).
