# controlroom for agents: the short version

Use `controlroom run` for a build or test whose result you need now. Use `submit` for long
GPU work that should survive your session. Both share the machine with other projects.
If a job waits, `controlroom status` tells you why. Leave the job in line.

Defaults below assume about 64 GiB of RAM, 24 CPU threads and a 10 GiB GPU. Run
`controlroom kinds` to see the actual sizes on this host. [Full reference](REFERENCE.md).

## What counts as heavy

| your job | how it runs |
|---|---|
| uses the GPU for more than a few-second probe (training, inference, a render, a GPU editor) | `submit` (long, can wait its turn) or `run --kind render\|editor` (needs it now) |
| needs more than 2 GiB of RAM, or more than 4 threads for more than a minute (test suite, compile, bake, sim) | `run --kind ...` |
| anything smaller | just run it |

You never check free memory, take a lock file, or call `nice` yourself: the kind does it.

## The commands

```
controlroom run --kind KIND [--name N] [--ram-gib G] [--cpus C] [--vram-mib M] [--no-standby] [--wait-s S] -- CMD...
```
Waits in line until the job fits (RAM, CPU, VRAM, its class's slot), then runs CMD under kernel
limits (memory, swap, CPU) and exits with CMD's exit code. The reason it waits is printed on
`[broker]` lines. It dies with you: use it for work you are waiting on.

```
controlroom submit --agent YOU --name N --est-min M [--vram-mib V] [--resumable] [--run-dir DIR] [--detach] -- CMD...
```
A queued GPU job: kept on disk through reboots, started in fair turn across projects, one queued
job at a time. It is a GPU job like any other: it declares its VRAM (`--vram-mib`, 7000 MiB
unless you say), RAM and threads, and starts when they fit. Without `--detach` it waits and exits
with the job's code. `--est-min` is honest minutes: your project is charged them at the start,
and the real minutes once the job ends.

```
controlroom status            what runs, what waits and why, pauses, holds        (--json)
controlroom wait ID           wait for a queued job; exit with its code
controlroom cancel ID         your own waiting job (--kill: also a running one)
controlroom note --agent YOU "one line"     your status line on the page (keep it current)
controlroom kinds             the table below, with this machine's numbers
controlroom lease --kind render --name N --ttl-min T   reserve room ahead of a session (`end ID` frees it)
```

The project is your working directory's (`~/Projects/<name>/...`); `--project P` or
`$CONTROLROOM_PROJECT` overrides it. `--agent` (or `$CONTROLROOM_AGENT`) is your role's name.

## Timing tests and RAM standby

Keep declaring the full need. Reuse a descriptive `--name` for repeated work so the broker
can learn its RAM peaks and machine load. On a quiet machine several CPU jobs may borrow
unused reservations. **RAM standby** means a job is running with a lower memory throttle.
Under pressure the guard can park it, then resume the same process. Don't retry a paused job.

**Does a test use wall-clock deadlines?** Protect the outermost run:

```sh
controlroom run --no-standby --kind suite --name latency -- pytest tests/latency
```

It reserves the full request and never pauses for standby. The broker asks Linux to keep
unrelated work off sibling hardware threads, but can still admit work when measurements
show idle CPU reservations and enough headroom. It cannot guarantee exclusive CPU time.
Emergency memory actions and Make room still apply. A nested run inherits its parent's
limits; it cannot escape standby.

## Kinds (`run --kind`)

| kind | for | RAM need / limit | threads | GPU |
|---|---|---|---|---|
| `script` | the default | 4 / 8 GiB | 4 | no |
| `small` | a quick CPU job, about 15 min at most (2 at a time, nice 19) | 4 / 6 | 1 | no |
| `suite` | a big test suite or CPU run (1 at a time, nice 15) | 12 / 18 | 4 | no |
| `build` | a compile | 5 / 8 | 8 | no |
| `headless` | an engine or sim without a GPU | 3 / 4.5 | 4 | no |
| `commandlet` | an editor commandlet with `-nullrhi` | 5 / 8 | 6 | no |
| `bake` | an asset bake | 6 / 9 | 8 | no |
| `render` | an offscreen render | 5 / 8 | 6 | 3900 MiB |
| `editor` | a whole GPU editor (1 at a time on the machine) | 12 / 18 | 12 | 3900 MiB |

One rule for every GPU job, a queued one (`submit`) included: at most 2 run at once, and each
starts only while its VRAM, plus 500 MiB of headroom, fits beside what the others declared or
hold and what the desktop uses. Nothing has the GPU to itself, and no job needs a render window.

Say what differs: `--ram-gib 7`, `--cpus 8`, `--vram-mib 5200`. A job over its limit is stopped
by the kernel; a job that declares too little hurts everyone, one that declares too much only
waits longer. **Anything that opens a GPU device declares VRAM**: `--kind render`/`editor`, or
`--vram-mib N` on another kind. A job caught holding VRAM it did not declare is flagged on the
page and counted against you.

## Exit codes

| code | from `submit` / `wait` | from `run` |
|---|---|---|
| the job's own | it ran | it ran |
| 75 | interrupted (pause, reboot, make-room): it is requeued or waits for `requeue` | waited `--wait-s` and never started: try later |
| 125 | cancelled before it ran | - |
| 126 | could not be started | - |
| 1 | refused (its message says why) | - |
| 2 | bad command line | bad command line |
| 64 | - | refused: an unknown kind, a need that can never fit this machine |
| 70 | - | the broker itself failed: report it |
| 128+n | you got signal n | the job got signal n |

`run` hands on CMD's own code, so keep 64, 70 and 75 out of your scripts' exit codes.

In the job: `$GPUJOB_ID` (a queued job's id), `$BROKER_LEASE` (any brokered job; a nested `run`
inside one runs directly), `$CONTROLROOM_PROJECT`, `$CONTROLROOM_AGENT`.

## A queued job that survives interruptions

The queue may stop your job (the user pauses the GPU or makes room, memory runs short). When the
pause ends it goes back in line by itself. A `--resumable` job is then run
again with `--resume` added to its command, and must pick up from its own checkpoint in
`--run-dir`; any other starts from scratch, its old run dir renamed. After a reboot, a stop at
its memory limit or a manual interrupt it waits as "interrupted" for `controlroom requeue ID`.
Write progress to `--progress-file F --total-steps S` and the page shows a real bar and ETA.

## Never

- Never run a GPU job, a suite or a compile outside `controlroom`: no bare `python train.py`,
  no second game-engine editor "just for a moment".
- Never `pause`, `unpause`, `cancel`, `bump`, `hold`, `release` or `stop` work that is not yours.
  The user steers from the page; you report with `note`.
- Never work around a wait (`--wait-s 0` loops, renaming the kind, lowering what you declare).
  Read the reason; if it looks wrong, say so in your report.
- Never kill by pattern (`pkill -f`, `killall`): it matches the queue's own wrappers and your
  shell. `controlroom cancel --kill ID` for a card; for a `run` job, kill your own `run` process.
- Never touch the state directory (`~/.local/state/controlroom`) or its lock files by hand.
