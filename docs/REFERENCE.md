# controlroom reference

Use [the command list](#2-commands) to start work, [admission](#5-admission-how-the-broker-decides)
to interpret a wait, and [the guard](#63-the-guard) to understand a standby pause. For a first
run, start with the [agent quickstart](AGENTS_QUICKSTART.md). [Design](DESIGN.md) explains
the trade-offs.

`<state>` is the state directory (section 10). MiB and GiB are binary. `ID` is a card's
ID or its number (`118` names `00118-trainer-run1`); `LEASE` is a broker lease ID
(`000412-pytest`).

## 1. Overview

Three parts in one checkout, standard library only, nothing started at boot:

- **The queue** (`queue.py`, `bin/gpujob`): long GPU jobs as **cards** in `<state>/queue/`, which
  outlive their submitter and reboots. A **dispatcher** (a transient user unit) runs one at a time
  on this machine's GPU, in fair turn across projects and agents.
- **The broker** (`broker.py`, `bin/broker`): RAM, CPU, VRAM, the GPU and class slots. Every job is
  a **lease** in `<state>/broker/leases/`; a `run` job waits in the **line**, then runs in a cgroup
  scope under kernel limits. The **guard** (a transient unit) freezes or stops jobs when memory
  runs short, before the kernel has to.
- **The page** (`room.py`, `server.py`, `web/`): `http://127.0.0.1:8770`, both parts' state and
  token-locked controls.

Two ways in, one ledger, one admission rule (section 5). `run` is for work that should start once
it fits (suites, builds, bakes, renders, editors): it waits in the broker's line, lives as long as
its caller and exits with the command's code. `submit` is for long GPU work that can wait its
turn: the queue, then the broker's line as a lease of kind `card`, on disk (`--detach` returns at
once; `wait` gives its code).

**Project.** Every card, lease, pause, hold and note has one, a name matching
`[A-Za-z0-9][A-Za-z0-9_.-]{0,39}`: `--project P`, else `$CONTROLROOM_PROJECT`, else the working
directory's. That is the config's `projects` entry whose `paths` hold it (the longest match wins),
else, inside a linked git worktree, the
project of its main checkout found the same way, else the first directory below one of
`projects_dirs` (default `~/Projects`; other characters become `-`, cut at 40), else `other`. **Agent:** `--agent A`, else `$CONTROLROOM_AGENT`; `submit`
and `note` need one, the broker records it when known. Every job's environment carries both
(section 7.8), so a nested call inherits them.

## 2. Commands

### 2.1 `controlroom`

No command, `-h`, `--help` or `help` prints the usage. Its own commands:

| command | does |
|---|---|
| `status [--json]` | the queue's status, then the broker's, in at most 40 lines: the broker's part is cut to 15 when both do not fit, a cut part ending `... N more lines: controlroom queue status` (or `broker status`). `--json`: `{"queue": ..., "broker": ...}`, each part's own `status --json` |
| `up` | settles dead cards and leases; starts a dispatcher if a waiting, unheld card of this machine's pool has none, and the guard if it has something to guard (section 6.3). Prints `started the dispatcher (UNIT): N job(s) wait for this machine's GPU`, `started the guard: N lease(s) live` or `nothing to start` |
| `project [NAME] [--weight W] [--tier -1\|0\|1] [--hold NOTE \| --release] [--color N]` | no name: every project (weight, tier, waiting and running cards, colour, hold). A name: its row, after any change (section 8). A hold's `by` is `$CONTROLROOM_AGENT`, else `the command line` |
| `kinds` | the kinds and classes as this machine's config has them (section 4) |
| `where [state\|config\|bin]` | the state directory, the config file, the `bin/` directory |
| `page [options]`, `resume [--no-page] [--port N]` | the page (section 9.1); the pick-up after a reboot (section 7.7) |

Every other command is handed on: `submit wait list cancel bump requeue release hold interrupt
pause unpause lane limits note dispatch` to the queue, `run lease renew end window room limit
stop settings guard` to the broker. `controlroom queue CMD` is `gpujob CMD` and
`controlroom broker CMD` is `broker CMD`: the way to each one's own `status`.

### 2.2 The queue's commands

`submit [options] -- COMMAND...` queues a card and, unless `--detach`, waits for it as `wait` does.
It prints `gpujob: queued ID` and how many secret-looking environment variables it dropped. The id
is `<ticket, 5 digits>-<agent>-<name>`, each part with characters outside `[A-Za-z0-9_.-]` turned
to `_`, at most 40. While it waits, SIGINT (ctrl-c) cancels the card, killing it if it runs;
SIGTERM and SIGHUP leave it to the queue; either way it exits 128+n.

| option | meaning |
|---|---|
| `--agent A`, `--project P` | whose it is (section 1); an agent is required |
| `--name N`, `--est-min M` | both required; M above 0, the turn's estimate (section 7.2) |
| `--prio 0\|1\|2`, `--log PATH` | low, normal (default), high; the log, which must open now (default `<state>/queue/logs/ID.log`) |
| `--progress-file F --total-steps S` | only together, S above 0 (section 7.5) |
| `--run-dir DIR`, `--resumable` | default the progress file's directory; refused if it is or holds the state directory, the working directory or controlroom's checkout. A resumable card's requeue reruns the command with `--resume` appended |
| `--vram-mib N`, `--lane L` | the VRAM it needs, above 0, default the `card` kind's (section 7.3); `local`, `remote` or `remote:TAG` (section 7.6) |
| `--ram-gib`, `--max-gib`, `--swap-gib`, `--cpus` | its numbers for the broker; default the `card` kind's. `--ram-gib` alone sets the limit to 1.5 x need and the swap to need / 2 |
| `--detach` | exit 0 once queued; `wait ID` gets the code later |

| command | does |
|---|---|
| `wait ID` | says where the card stands when that changes (`gpujob: ID waiting, 2 of 5 for this machine's GPU; WHY`, `gpujob: ID running (pgid N, log F)`) and how it ended (`gpujob: ID done (exit 0)`); exits with its code. A signal ends the wait (128+n), not the card |
| `status [--json]` | boot, pause, dispatcher, the running card with progress, users of the GPU lock outside the queue, the waiting cards in run order with `holding: WHY`, held and interrupted cards, notes |
| `list [--all]` | waiting and running cards (`--all`: every card): id, project, state (`held:hold`, `held:reboot`), prio, estimate, exit, lane (`@host` on a rented host), note |
| `cancel ID [--kill]` | cancels a waiting card, drops an interrupted one; a running one needs `--kill`: SIGTERM to its process group, SIGKILL after 30 s |
| `bump ID` | a waiting, unheld card goes first in its pool's head class, after cards bumped before it; its prio rises as far as that takes, at most 2 |
| `hold ID`, `release ID` | holds a waiting card in place; lifts a hold, releases a card held since a reboot, requeues an interrupted card |
| `requeue ID`, `requeue --failed ID --agent A` | an interrupted card goes back to its old place, a card held since a reboot is released; a failed card reruns at its old place (A: its agent or `orchestrator`; the old log is kept as `LOG.N`) |
| `interrupt ID` | stops the card this GPU runs (SIGTERM, SIGKILL after 30 s) and leaves it interrupted; asked again while it runs, it sends the signals again |
| `pause [--now] [--note T]`, `unpause` | the user's pause of this machine's GPU (section 7.4) |
| `lane ID LANE\|none`, `limits ID [--ram-gib] [--max-gib] [--swap-gib] [--cpus]` | a waiting card's lane; a waiting or interrupted card's numbers (a running one's: `broker limit`) |
| `note [--agent A] [--project P] TEXT` | the agent's status line on the page, one per project and agent |
| `dispatch` | runs a dispatcher in this process (section 7.6) |

### 2.3 The broker's commands

`run [options] -- COMMAND...` waits in the line (section 5), runs the command in a scope of its
own and exits with its code, staying outside as its supervisor (it passes SIGTERM, SIGINT and
SIGHUP on). Inside a brokered job (`$BROKER_LEASE` names its scope) it execs the command at once.
On stderr: `[broker] NAME: waiting N s: WHY` (at the start, on each change, every 60 s),
`[broker] NAME: started as LEASE: need X GiB, limit Y GiB, swap Z GiB[, suite slot 0]`,
`gave up after N s: WHY`, freezes and thaws, and how it ended if it was stopped or killed.

| option | meaning (`run` and `lease`) |
|---|---|
| `--kind K` | default `script` (section 4); `card` is refused |
| `--name N`, `--project P`, `--agent A`, `--note T` | the name (default the command's file name; `lease`: `reservation`); whose it is; a note for the page |
| `--ram-gib N`, `--max-gib N`, `--swap-gib N` | the need (normally `MemoryHigh`), the limit (`MemoryMax`), the swap allowance; with `--ram-gib` the last two default to 1.5 x and 0.5 x the need, else to the kind's |
| `--cpus N`, `--cpu-limit N` | threads promised; a hard cap of N x 100 % (`CPUQuota`) |
| `--vram-mib N`, `--gpu` | the VRAM need (above 0 makes it a GPU job); a GPU job |
| `--prio low\|normal\|high`, `--wait-s S` | default normal; give up after S s in line (exit 75), default 1200 |
| `--nice N` | `run` only: from the kind's nice (else 0) to 19 |
| `--no-standby` | `run` only: reserve the full request, never pause for standby and protect SMT siblings. Other jobs can use measured idle CPU headroom (section 5.1). Put it on the outermost run. Emergency actions and Make room still apply. |

Refused before it waits (exit 64): nothing after `--`, a program not on `PATH`, an unknown kind,
`--nice` out of range, a GPU job with no VRAM need or on a config with `gpu.adapter: none`, a limit
under the need, a swap allowance of 0, a need that can never fit. A shell outside the user manager
exits 70 (section 14).

| command | does |
|---|---|
| `lease [options] (--owner-pid PID \| --ttl-min M)` | a **reservation**: waits in line as `run` does, then holds its need, threads and VRAM with no process until PID is gone or the TTL passes; prints its id; 75 if it never got room. It takes no class slot, and refuses `--max-gib`, `--swap-gib` and `--cpu-limit` (exit 64: a reservation runs nothing, so it has no limits) |
| `renew LEASE [--ttl-min M]`, `end LEASE` | restarts a reservation's TTL or sets a new one (refused without a TTL); ends a reservation, and a pause it owns (refused while its scope has processes) |
| `window open\|close\|status` | gone: whatever options follow, prints `no window is needed: a GPU job starts when its VRAM, RAM and threads fit, like any job (broker status says what runs and who waits)` and exits 0. To hold room for a render ahead of a work session: `lease --kind render --name N --ttl-min T` (or `--owner-pid`), then `end LEASE` |
| `room on\|off` | Make room, and give it back (section 6.4) |
| `limit LEASE [--ram-gib] [--max-gib] [--swap-gib] [--cpu-limit N] [--yes]` | a lease's limits, a running job's live (section 6.2) |
| `stop LEASE` | a job: SIGTERM, SIGKILL after 5 s; a card: `interrupt`; a lease without a scope: `end` |
| `settings [--floor-gib N ...]` | changes settings (section 12); prints them all as `key = value` |
| `status [LEASE] [--json]` | RAM, swap, CPU, GPU, slots, guard, room, each job, each waiter with why, the largest holders outside the broker; with LEASE, its row |
| `guard` | runs the guard in this process (section 6.3) |

There is no `freeze` or `thaw` command: those are the page's.

### 2.4 `bin/gpujob` and `bin/broker`

Direct entry points for `controlroom queue` and `controlroom broker` (also used internally when
starting the dispatcher and guard units).

## 3. Exit codes

| code | from | meaning |
|---|---|---|
| the job's | `run`; `submit`, `wait` | `run` passes it through unchanged, so a job's own 64, 70 or 75 looks like the broker's; `submit` and `wait` report a job's own 75, 125 or 126 as 1 (the card keeps the real code) |
| 0 | the rest | done |
| 1 | queue commands | refused (`gpujob CMD: why`): no such card, the wrong state, a bad lane or project name, a need that can never fit, no `--` after `submit` |
| 1 | `page` | the page cannot start, nothing listens (`--url`), the token file is unsafe |
| 2 | the queue's and broker's commands, `page`, `resume` | a bad command line (unknown option, missing or bad value); an unknown queue command |
| 64 | broker commands | refused (`[broker] why`): section 2.3's list, no such lease, a setting out of bounds, room already on or off, an unknown command |
| 64 | `controlroom` | an unknown command, a bad command line of `status`, `up`, `project`, `kinds`, `where`, a project change refused |
| 70 | broker commands | it failed: systemd refused or timed out, a shell outside the user manager, the config unusable, an OS error, the queue's refusal (`stop` of a card that cannot be interrupted) |
| 70 | `controlroom` | `status`, `up`, `project`, `kinds` or `where` failed: the config cannot be used, or a file or a tool failed (one line, `controlroom CMD: why`) |
| 75 | `submit`, `wait` | the card was interrupted (requeued, or waiting for `requeue`) |
| 75 | `run`, `lease` | waited `--wait-s` and never started, or its lease was ended while it waited |
| 125 | `submit`, `wait` | cancelled (or ended with no exit code) |
| 126 | `submit`, `wait` | never started: its log could not be opened, or its wrapper failed 3 times |
| 127 | a card's job | its command could not be started |
| 128+n | `submit`, `wait`, `run` | signal n ended the waiter, or the job |

## 4. Kinds and classes

A kind is what a job declares unless it says otherwise (`controlroom kinds`):

| kind | need / limit / swap GiB | threads | VRAM MiB | GPU | class, nice | about |
|---|---|---|---|---|---|---|
| `script` | 4 / 8 / 2 | 4 | 0 | | | the default: anything that declares nothing |
| `small` | 4 / 6 / 2 | 1 | 0 | | `small`, 19 | a quick CPU job: at most 4 GiB and about 15 min |
| `suite` | 12 / 18 / 6 | 4 | 0 | | `suite`, 15 | a test suite, a smoke, a CPU training run |
| `build` | 5 / 8 / 3 | 8 | 0 | | | a compile |
| `headless` | 3 / 4.5 / 1.5 | 4 | 0 | | | an engine or a sim with no GPU |
| `commandlet` | 5 / 8 / 2.5 | 6 | 0 | | | an editor commandlet with `-nullrhi` |
| `bake` | 6 / 9 / 3 | 8 | 0 | | | an asset bake |
| `render` | 5 / 8 / 2.5 | 6 | 3900 | yes | | an offscreen render |
| `editor` | 12 / 18 / 4 | 12 | 3900 | yes | `editor` | a whole GPU editor, its shader compilers included: one at a time |
| `card` | 17 / 26 / 8 | 6 | 7000 | yes | | a queued job's lease; never on a command line |
| `game` | none | 0 | 0 | yes, unscoped | | the user's own: never waits, never limited, never shed |

Fields: `ram`, `max`, `swap`, `vram` (MiB), `cpus`, `gpu`, `cls`, `scoped`, `nice`, `affinity` (a
CPU list such as `0,2,4-7`; both set in the job's first process, which may lower its priority,
never raise it), `about`. A card's lease takes the `card` row for what the card does not declare.
The config's `kinds` merges fields over a row (`{"bake": {"max": 12288}}`) or adds a kind, which
starts from 0, false and null (`scoped` true); an unknown field (`exclusive` and `window` too) is
an error.

**Classes** are slots: `suite` 1, `small` 2, `editor` 1 (the config's `classes`,
`{"name": {"slots": N}}`, merges). Slot n of class c is `<state>/locks/c.n.lock`, n from 0. A `run`
job of a classed kind takes an exclusive flock on a free slot's file before its command starts and
hands it to the job: the slot is held while any of its processes lives. A flock from outside holds
a slot too (the reason names its pid); a `run` whose process already holds one (e.g.
`flock <slot file> controlroom run --kind suite ...`) uses it.
A reservation (`lease`) takes no slot: `lease --kind editor` holds an editor's memory, threads
and VRAM, not the editor slot.

## 5. Admission: how the broker decides

Each waiter looks every second (`CONTROLROOM_BROKER_POLL`) and runs a **review**: one pass over all
waiters in line order, each one admitted counted as running (its need, threads and VRAM) for the
ones after it. A waiter starts when its review says nothing against it and it gets its slot.

**One GPU reading for everyone.** While a GPU job waits in the line, every waiter's review needs a
reading of the GPU. The waiters, the guard, the page, `status` and the dispatcher share the
state's latest one (`<state>/broker/gpu_reading.json`) while it is at most 2 s old
(`broker.GPU_SHARE_S`); whoever finds it older runs `nvidia-smi` under `<state>/broker/.gpu.lock`
and the others take that reading. A GPU job starts only on a reading taken during its own review
pass: one whose review passes on an older shared reading is judged again at once on a new one, and
a card's wrapper reads the GPU anew before its card starts. A failed reading is shared like any
other (the GPU jobs wait) and tried again once it is 2 s old.

**The line's order.** The user's own (`--kind game`) first, admitted at once. Then by class, the
job's prio (low 0, normal 1, high 2) plus its project's tier (-1, 0, 1), highest first. Within a
class, round robin across projects by `k / weight`, lowest first, `k` being the waiter's place
among its project's waiters by arrival (weight 2 gets two turns to another's one); then arrival. A
card whose turn has come keeps a place in the line (a lease of kind `card` at its prio) while the
broker holds it back, so later renders do not starve it.

### 5.1 The checks

In this order; every reason that holds is listed, joined by `; `:

| check | waits when |
|---|---|
| stale | it has not looked for 30 s (stopped or frozen): passed over, blocks nobody |
| never fits | its need is above `min(MemTotal - floor_gib, slice_max_gib)`: told so, blocks nobody |
| project hold | its project is on hold: told so, blocks nobody |
| room | the user asked for room (section 6.4) |
| RAM | need > MemAvailable - promised - floor. A running job promises its need less what its scope holds (anon + shmem + swap), at least 0; a lease with no scope, its whole need |
| CPU | threads promised + its threads > `cpu_budget`, unless no thread is promised at all |
| GPU | a GPU job: section 5.2 |
| class slot | every slot of its class is held, by a running job or from outside |

**Timing-sensitive runs.** If a `--no-standby` job runs or is being admitted, keep its
full declaration. The broker measures CPU occupancy, load and per-job use. After five
quiet intervals, a warm CPU scope can release idle thread promises. The wait message
names the idle promises, busy threads and how many more fit. One smaller job can pass a
CPU-only blocker if measured capacity allows and no younger CPU job is running. The
broker requests a Linux core-scheduling cookie to keep unrelated work off sibling threads;
a warning on stderr reports refusal. This is not a guarantee of exclusive CPU time.

**Overbooking** ([design](DESIGN.md#bounded-overbooking)) can admit ordinary CPU work
beyond the RAM or thread check. A load below 60% of the budget permits bounded CPU sharing.
Ordinary loans need at least 1 GiB free swap, enforced slice limits, a guard heartbeat less
than 3 seconds old and low memory pressure (host and slice PSI some avg10 and scope full
avg10 below 1%). Several jobs can borrow unused RAM reservations. Each costs its temporary
MemoryHigh plus a 512 MiB margin even before its scope appears. The terminal and page say
“RAM standby”. `broker status --json` shows `standby_mib` and, with enough matching
successes, a `forecast` of protected RAM in MiB and expected machine load. The broker
learns from the same project, kind and name. Estimates can reduce lending, never raise it.

For normal admission swap is a limit, not extra RAM (section 6.1). A
waiter that lacks RAM holds back every later waiter (RAM is everyone's: a big job is never starved
by small ones); one that lacks CPU, the later ones that declare threads; one that lacks the GPU,
the later GPU waiters (`behind NAME, which waits for ...`). A waiter keeps a place only for what
could start it: while the GPU or its class's slot holds it back (its own shortage, or its turn
behind another GPU waiter) it sets no RAM or threads aside; one short of VRAM only because of other
programs' memory (it would not fit with no GPU job of the tool's running) holds no GPU waiter back.

### 5.2 The GPU rule

For every waiting GPU job, against one reading (`nvidia-smi -q -x`: the device's used and total,
total being its memory less the driver's reservation, and each process with its MiB):

```
meas(l)  = MiB of the processes that are lease l's: in l's scope, or, for a lease with no scope
           (a game, a reservation), descended from its owner process
held(l)  = max(l's declared VRAM, meas(l)), for every running GPU job, for its whole life
other    = max(0, used - sum of meas(l) over the running GPU jobs)    (the desktop, games, ...)
free     = total - other - sum of held(l)
```

A GPU waiter, a card like any other, waits while the GPU cannot be read (`GPU: <error>`: fail
closed, and the page raises an alert); while `gpu_max_jobs` GPU jobs run (each counts: a card, a
render, an editor, a reservation with VRAM, the user's game); while its VRAM plus
`vram_headroom_mib` is above `free`; and, unless it is a card, while a process outside the tool
holds the GPU lock `<state>/locks/gpu.lock`. The queue's cards and legacy `flock` runners take
turns on that lock (the dispatcher takes it before a card starts); a card holding it keeps no
render away. A job that must be alone declares the VRAM that leaves no room beside it.

A job counts on the GPU only once it runs; a frozen job keeps its VRAM and stays counted. A
running job that declared no GPU and is measured holding 64 MiB or more counts as a GPU job from
then on (`gpu_undeclared`): one `[broker]` line, one history row, a page alert; it is not stopped.
The guard looks every 10 s while such a candidate runs; `status` and the page look too.

**What the measurement cannot see.** A process nvidia-smi lists without memory (`N/A`), one that
has left its job's scope, and one in another PID namespace (a flatpak program, a container) match
no lease: their memory stays in `other`, which still counts against `free`, while the job they
belong to is held at its declared VRAM beside it. An error can count memory twice, never miss it.

### 5.3 The reasons, word for word

| reason | example |
|---|---|
| `passed over: its waiter has not looked for 30 s` | |
| `RAM: needs N GiB, and at most M GiB can ever be free for a job here: it can never start, so lower its need` | `RAM: needs 60 GiB, and at most 52 GiB ...` |
| `project P is on hold (by WHO[: NOTE])` | `project mapforge is on hold (by the control room: demo at 3)` |
| `the user asked for room (since MM-DD HH:MM)` | `the user asked for room (since 11-11 14:02)` |
| `RAM: needs N GiB, F GiB free above the FLOOR GiB floor (A available, P promised)` | `RAM: needs 12 GiB, 7.5 GiB free above the 10 GiB floor (21.5 available, 4 promised)` |
| `behind NAME, which waits for RAM` (also `CPU`, `VRAM`, `the GPU`) | `behind pytest, which waits for RAM` |
| `CPU: P of B threads promised, needs N` | `CPU: 28 of 30 threads promised, needs 4` |
| `GPU: ERROR` | `GPU: nvidia-smi failed: exit 9: ...` |
| `N of MAX GPU jobs run (NAMES)` | `2 of 2 GPU jobs run (shot.sh, 00118-trainer-run1)` |
| `VRAM: needs N MiB + H headroom, F of T MiB free (O MiB in other programs, G held by GPU jobs)` | `VRAM: needs 3900 MiB + 500 headroom, 2071 of 9905 MiB free (1934 MiB in other programs, 5900 held by GPU jobs)` |
| `the GPU lock is held from outside by pid N (CMDLINE)` | |
| `CLASS: N of N slots taken (by NAMES; from outside by pid PIDS)` | `suite: 1 of 1 slots taken (from outside by pid 81234)` |
| `CLASS: slot N was taken from outside just now (by pid PID)` | |

A card's own reasons, before the broker's, are in section 7.2.

## 6. Limits and the guard

### 6.1 Scopes and the slice

A scoped job runs in `<unit_prefix>-LEASE.scope`, described `NAME (limit X GiB)` (what a
desktop's out-of-memory alert may show), through `systemd-run --user --scope`, which execs the
command in place: pid, process group, session, descriptors, environment and directory stay the
caller's. `MemoryHigh` is the need (less on standby): past it the kernel reclaims and pushes the job to swap, and it
runs on, slower. `MemoryMax` is the limit: the kernel kills the whole scope there
(`OOMPolicy=kill`). `MemorySwapMax` is the allowance; 0 is refused, as past its need a job with
none hangs instead of ending. `CPUWeight` is 25, 100 or 200 by prio; `CPUQuota` comes from
`--cpu-limit`; `TimeoutStopSec=5`. The slice (config `slice`) holds every scope; `run`, a
dispatcher's start and each settings change set its runtime properties `CPUWeight`, `MemoryHigh`,
`MemoryMax` and `MemorySwapMax` from the `slice_*` settings (gone at a reboot; a failure is said).

### 6.2 The ladder, and changing a running job

A running job's state: `running`; `over need` (RAM and swap past its need); `throttled` (over need,
`memory.pressure` full avg10 at 10 % or more); `frozen`; `stopping`; `starting` (no usage yet);
`reserved` (no scope); `no limits` (the page: a card without a lease). At 97 % of `MemoryMax` (its
private memory) the guard stops the job (`limit`) before the kernel would kill it; a card stays
interrupted, as it would only hit the limit again: raise it (`limits`), then `requeue`. A card that
cannot resume is left running, with a warning every 10 min, and the kernel kills it at `MemoryMax`
unless its limit is raised. A kernel kill (`oom`, from the scope's result) means the job hit its
own limit, and the machine is fine.

On standby, wait for promotion before changing limits. `broker limit LEASE` (the page's Limits...) sets `MemoryHigh`, `MemoryMax`, `MemorySwapMax` and
`CPUQuota` live (`--cpu-limit 0` lifts the cap); a card keeps them for its next attempt. It is
refused without `--yes` (the page's second click) when they would hurt the job at once: a lower
limit it already holds 97 % of, a lower need under what it holds in RAM and swap, a lower
allowance under its swap. The page's Freeze stops a job at once with its memory kept; Thaw resumes
it. `stop`, `interrupt`, `cancel --kill`, `pause --now` and the guard thaw a job before they stop
it, as a frozen scope ignores a stop and a frozen process holds SIGTERM back.

### 6.3 The guard

A transient unit (`controlroom-guard-<ns>`, log `<state>/broker/guard.log`), one at a time,
started on demand by `run`, `lease`, `room on`, a card's start, `up`, and any status
or page look that finds something to guard and no guard: a lease, room, a shed card, a pause with
a live owner. It exits after 60 s with nothing to guard (`CONTROLROOM_GUARD_IDLE_S`). Each second
it ends dead leases and lifts pauses whose owner went, requeues shed cards that have stopped, ends
room at its time, checks standby, stops jobs at their limit and judges emergency memory.

**Standby** is separate from the emergency timer. The guard parks borrowers nearing 85%
of their temporary high (private plus swap), the newest borrowers first on lost backing,
or all borrowers on pressure. It counts frozen pages and swap and acts on the whole wave
in one tick. It restores one eligible job at a time, oldest first, after 5 s of stable
readings. Below 65% a job can resume capped with its margin restored. Otherwise the full
need must fit. This pause (`frozen_by: standby`) never ages into a stop. The guard will
not override a user or Make room freeze.

**Emergency ladder**, one action per 3 s at most:

| MemAvailable | action |
|---|---|
| any, a job frozen for emergency pressure 30 min ago | thawed if MemAvailable is at least `soft_gib`, else stopped (`shed`) |
| room on, below `room_target_gib` | stops the largest job room froze, never a card (`room`) |
| below `hard_gib` | stops the first victim (`shed`); a shed card is requeued once stopped. Nothing to stop: names the largest holders outside the broker (an alert every 10 min) |
| below `soft_gib` | freezes the first unfrozen victim that is neither a card nor on standby |
| at or above `floor_gib` | thaws one job it froze, every 5 s, the last victim first |

**Victims**, first to last: lowest prio, jobs before cards, furthest past their need, newest.
Never the user's own, a card that cannot resume, or a job with no scope yet. Each step stands
alone: a refusal or a slow systemd is logged and the rest goes on. A failed stop leaves no mark,
so the next tick tries again; one not done after 60 s may be tried again.

### 6.4 Make room (`room on|off`)

`room on`, at once: the GPU is paused (owner `room`); nothing new is admitted; every running
scoped job but the user's is frozen; a resumable card is stopped (`pause --now`), one that cannot
resume is frozen and keeps its VRAM (a game then prints `CARD is frozen for you and keeps its VRAM:
N MiB of VRAM free`). The guard retries what would not freeze every 5 s, and while MemAvailable is
under `room_target_gib` stops frozen jobs, largest first, never a card. `room off`, or
`room_hours` later, thaws what room froze and lifts its pause (the card is requeued; a running
game keeps the pause until it ends). Steps go to `<state>/broker/room.json`. Room ends with the
boot.

## 7. The queue

### 7.1 A card's life

States: `waiting` (held: `on_hold`, or since a reboot), `running`, `done`, `failed`, `cancelled`,
`interrupted`. A card is `<state>/queue/ID.json`, mode 0600 (it holds the job's environment),
written atomically and durably under `<state>/queue/.lock`. The dispatcher takes the GPU lock and
forks a wrapper (`gpujob-wrapper`) that leads the job's session, checks the turn once more, claims
the card's lease, runs the command in its scope and writes the result, even if the dispatcher has
died; its log lines start `[gpujob]`. Each rerun adds the run that ended to `attempts`.

### 7.2 The order

A pool's waiting, unheld cards (a held project's last) go by effective class, the
card's prio (0, 1, 2) plus its project's tier, highest first; within it bumped cards first, oldest
bump first; then by fair turn, least service in GPU minutes. `fair.json` keeps, per pool,
`{"projects": {P: usage}, "agents": {P: {A: usage}}, "active": {P: [A]}}`, a project's usage
divided by its weight. The turn goes to the project with the least usage, in it to the agent with
the least, then to that agent's cards, requeued ones first, then by ticket (ties: the earlier
ticket); later turns are simulated by charging each turn's estimate. A start charges the estimate;
the stop corrects it to the minutes run. A project or agent that becomes active again is raised to
the least usage among those that stayed active, less the estimates of their running cards: it
banks no credit while idle, and owes nothing for a card that started before it came. When no card
of the pool stays active, its usages start over.

The head starts once the queue's checks pass, in this order, each shown as `holding: WHY` in
`status`: `running job ID`; `paused: <the pause's first line>`; `the config PATH cannot be used:
...`; `ID waits: project P is on hold (...)`; `ID waits: <the hold hook's reason>`; `ID waits:
RAM: needs ... it can never start ...` (that card is passed over, its note says why, and `limits`
frees it); then the broker's review (section 5).

### 7.3 A card's VRAM

A card is a GPU job like any other (section 5.2): it declares its VRAM (`submit --vram-mib N`,
default the `card` kind's 7000; the card's field is `min_free_mib`) and shares the GPU when that
fits. With the defaults a card and a render (3900) do not fit together on a 10 GB GPU, so they
take turns; a card that declares less can share. While a card is due, the dispatcher reads the GPU
afresh each round (`<state>/queue/gpu.json`); the wrapper reads it once more before the command.

### 7.4 Pauses

The user's pause, `<state>/paused_user.txt` (a file written by hand counts too), holds the queue's
cards on this machine's GPU and nothing else: renders and other `run` jobs go on. `pause` lets the
running card finish (`after_job`); `pause --now` interrupts it. The first line is for people
(`user: paused DATE TIME from WHO, HOW[: NOTE]`), then `mode:`, `since:`, `interrupted: ID`,
`owner: room|LEASE`. A second `pause` is refused, but `--now` upgrades an `after_job` pause, and
one from the command line or the page takes over an owned pause (which then stays until
`unpause`). `unpause` requeues the card the file names (no other), deletes the file and starts a
dispatcher; it is refused while this GPU's card is still being interrupted. A pause owned by room
(or by a lease) lifts when its owner ends and
no game of the user's runs, its card requeued; one from an earlier boot stays for `unpause` or
`resume`.

### 7.5 Interrupted cards, progress, checkpoints

A card is interrupted by `interrupt`, `pause --now`, Make room, the guard (limit or
shed), a reboot, or a wrapper that died. `requeue` or `release` puts it back at its old place,
first among its agent's cards: a `--resumable` card reruns its command with `--resume` appended
(it must pick up from its own checkpoint); any other reruns from scratch after its run dir is
renamed `RUN_DIR.interrupted-YYYYmmdd-HHMMSS` (with no run dir, outputs are overwritten). A
requeue is refused while processes of the job may still live. Requeued with no hand: the card a
lifted pause names (resumable or not), and the cards the guard shed.

Progress is the last JSON line's `step` in the progress file over `--total-steps` (rate: the latest
`steps_per_s`, else from rows' `wall_s`), else the elapsed time against `--est-min`. The checkpoint
shown for an interrupted card (and by `resume`) is the newest entry of its run dir matching
`checkpoint_globs`, hidden names skipped; the queue never uses it.

### 7.6 The dispatcher and lanes

One at a time (it holds `<state>/queue/.dispatch.lock`), as the unit `controlroom-dispatch-<ns>`
(`KillMode=process`, `Nice=0`). `submit`, `wait`, `requeue`, `release`, `lane`, `unpause`, `up`,
`resume`, the page and the guard start one when a card waits for it, at most one per 3 s. It polls
every 2 s and exits after 60 s with nothing to run. While the config cannot be used it starts
nothing, says why once (also on the page) and stays up. Between cards it restarts into new code
when `queue.py`, `broker.py`, `adapters.py`, `config.py` or `projects.py` changed, once the change
is 30 s old and a start check in a child process passes (`gpujob --help`, an import of every
module); a failing version is logged and notified once (installing: section 13). After each card
that ran it trims the config's `prune` directories, oldest files first, from past `max_gib` down
to 80 %. A wrapper that fails 3 times fails its card (126).

A card's lane is none (this machine, or a rented host's worker), `local`, `remote` or `remote:TAG`;
this machine's dispatcher runs none and `local`; each pool has its own usages. The rented hosts'
worker is not part of controlroom (`docs/REMOTE_LANE.md`); its hold hook (`remote.hold_hook`) is
called at each pick, and a reason it returns holds that card.

### 7.7 Reboots and `resume`

Nothing starts at boot. At the next look after a reboot a running card becomes interrupted (`the
machine rebooted while it ran`), a waiting card is held (`held:reboot`), leases and room end, and
the pause file stays. `controlroom resume` prints the plan (interrupted cards with last line,
checkpoint and how each reruns; held ones; outside GPU lock holders; the pause) and asks `[y/N]`.
`y` requeues and releases them (a card changed since the plan is left alone), starts the
dispatcher and, unless `--no-page`, the page on `--port`; anything else changes nothing. Exit 0.

### 7.8 The job's environment and out-of-memory deaths

A card's job gets the submitter's environment without secret-looking names (a word `TOKEN`,
`SECRET`, `PASSWORD`, `PASSWD`, `CREDENTIAL(S)`, `COOKIE`, `AUTH`, `KEY` or `APIKEY` between
underscores or at an end, or a name starting `CLAUDE` or `ANTHROPIC`; listed in `env_dropped`),
over `project_env[PROJECT]`, over `job_env`, under `GPUJOB_ID`, `CONTROLROOM_PROJECT` and
`CONTROLROOM_AGENT`. A `run` job keeps its caller's whole environment plus the project and agent.
Every brokered job gets `BROKER_LEASE`, and `XDG_RUNTIME_DIR` if missing.

A card that exits non-zero, not by a stop, with one of `gpu.oom_marks` in the last 64 KiB of its
log was crowded out if less GPU memory was then free than it declared: it goes back to its place
(attempt `interrupted`). If it died within 60 s of its start
(`CONTROLROOM_EARLY_OOM_S`) with the GPU otherwise free, it reruns once by itself (attempt
`failed`, `early_oom_rerun`). Otherwise it failed.

## 8. Projects

`<state>/projects.json`: `{NAME: {"weight", "tier", "hold": null | {"by", "note", "since"},
"color"}}`. A project is put on file by its first card, lease, note, page view or change,
with the config's colour for it, else the next free palette slot. A hold never touches what
already runs.

| field | values | in the queue | in the broker's line |
|---|---|---|---|
| `weight` | 0.25 to 8, default 1 | usage is divided by it: weight 2 gets twice the GPU minutes | `k / weight`: twice the turns |
| `tier` | -1 background, 0 normal, 1 front | added to each card's prio: a whole class | added to each job's prio |
| `hold` | a note of at most 200 characters, or none | its cards are passed over and wait at the end of their pool, banking no credit | its waiters wait (`project P is on hold ...`) and block nobody |
| `color` | slot 1 to 8 of the page's palette, 0 grey | | |

## 9. The page

### 9.1 Starting it

`controlroom page` starts the server as a transient unit (`controlroom-page-<ns>`) and prints its
address, never the token. `--open` starts it unless it listens, then opens it in the browser
(`xdg-open`) unlocked by a one-time code; `--url` prints `http://127.0.0.1:PORT/#t=TOKEN` while it
listens (the one thing that prints the token); `--stop` stops this state's page units;
`--new-token` locks every browser holding the old token; `--no-notify` keeps alerts on the page;
`--foreground` runs the server in this terminal; `--port N` (default the config's `port`). It fails
(exit 1) when the port is taken, the unit does not listen within 10 s, the token file is unsafe, or
the state lies under `/tmp` or `/var/tmp`, which the unit's private `/tmp` hides (`--foreground`
serves such a state).
The unit has `ProtectSystem=strict`, `ProtectHome=read-only`, `ReadWritePaths=<state>`,
`PrivateTmp=yes`, `NoNewPrivileges=yes`, `RestrictAddressFamilies=AF_UNIX AF_INET AF_NETLINK`, and
logs to `<state>/room/page.log`. Requeueing a non-resumable card whose run dir lies outside the
state therefore needs a terminal (the page says so).

### 9.2 What it shows

The page polls `GET /api/state` every 5 s; the server builds it at most every 4 s and checks for
alerts every 5 s, page or not (with no page open it reads the GPU every 15 s only). Panels:
project chips (`#p=NAME` filters); banners (server error, config trouble, locked, pause, room,
undelivered alert); the machine (GPU, VRAM, memory with Make room, swap, CPU, the first disk);
running jobs with their controls; the queue's tabs (GPU queue, Waiting for room, On hold,
Interrupted); history (the last 40 ended cards and leases: `done`, `failed`, `cancelled`,
`interrupted`, `limit`, `oom`, `shed`, `stopped`, `ended`, with peak); holds; alerts; projects
(GPU queue share since it was last empty); locks and slots (holders, `outside` ones, waiters,
`watch_locks`); agents' notes; outside holders; Machine settings....

### 9.3 Controls

`POST /api/act` with `{"action": ..., ...}`; ids are checked against their format first. A danger
button needs a second click within 4 s.

| action | body | does |
|---|---|---|
| `cancel` | `id` | cancels a waiting card, drops an interrupted one; refused for a running one |
| `kill` | `id`, `confirm` = the id | `cancel --kill` |
| `bump`, `hold`, `release` | `id` | as the commands; `release` may start a dispatcher |
| `lane` | `id`, `lane`: `null`, `local` or `remote` | (no button sends it) |
| `pause`, `unpause`; `room` | `now`: true or false, `note` (cut at 500); `on`: true or false | `pause [--now]`, `unpause`; `room on`, `room off` |
| `settings` | broker settings | all or nothing (section 12) |
| `limit` | `lease`, `ram_gib`, `max_gib`, `swap_gib`, `cpu_limit`, `confirm` = the lease | `broker limit` |
| `freeze`, `thaw`; `stop` | `lease`; `stop` also `confirm` = the lease | freezes or thaws a scoped job; `broker stop` |
| `alert_dismiss`, `alert_clear` | `key`; `alert_clear` takes optional `project` | dismisses one alert, or clears all listed alerts (for `project` and system-wide when given) |
| `alert_hide`, `alert_unhide` | `kind` | hides a kind of alert from the page and desktop notifications, or shows it again |
| `project` | `name`, any of `weight`, `tier`, `hold` (a note, `null` releases), `color` | `controlroom project` |

### 9.4 Security and routes

The server binds 127.0.0.1 only. `Host` must be `127.0.0.1:PORT` or `localhost:PORT` (else 403).
A POST also needs `Origin: http://<Host>`, `Content-Type: application/json`, a JSON object of at
most 4096 bytes and the token in `X-CR-Token` (compared in constant time; a refused one's answer
carries `token_refused` and the page drops its copy). No CORS headers: every other method, OPTIONS
included, gets 405. Every response has `X-Frame-Options: DENY`, `Content-Security-Policy:
default-src 'self'; frame-ancestors 'none'`, `X-Content-Type-Options: nosniff`,
`Referrer-Policy: no-referrer`, `Cache-Control: no-store`. A GET changes no card, lease, pause or
setting, but settles dead ones as every status look does. The token, `<state>/room/token` (0600,
kept across restarts; refused if others can read it), reaches a browser through `--open`: a
one-time code (`POST /api/opencode`) in `http://127.0.0.1:PORT/#c=CODE`, traded for the token
(`POST /api/redeem`) once, within 120 s; the page keeps it in local storage.

Routes: `GET /`, `/app.css`, `/app.js`, `/favicon.svg`, `/api/state` (DESIGN.md section 10),
`/api/log?id=ID&lines=N` (the last N, at most 200, lines of that card's log, from its last
256 KiB); `POST /api/check` (is the token good), `/api/opencode`, `/api/redeem` (`{"code"}`),
`/api/act`. Anything else: 404.

### 9.5 Alerts

The server raises each alert once (its key in `<state>/room/alerts_seen.json`), appends it with its
`kind` to `<state>/room/alerts.jsonl` and lists it for two days; the very first check on a state
only records what is there. All but `info` go to the desktop through the config's `notify` adapter
(urgent ones as critical) unless `--no-notify`; a failed delivery shows on the page.

Dismissals and hidden kinds live in `<state>/room/alerts_state.json`, so they survive restarts and
hold for every browser. Dismissing one alert or clearing all listed alerts removes them from the
page; a repeating alert key (a disk warning after the disk had room again) is listed again at its
newer time. Hiding a kind (`alert_hide`) keeps its alerts off the page and stops desktop
notifications for it too; the pane lists hidden kinds with a `Show` button (`alert_unhide`). Old
rows in `alerts.jsonl` without a stored `kind` have theirs worked out from their `key` (and `title`
for `broker:` rows, falling back to `broker`). The pane collapses to a one-line header when empty
and shows the newest 3 alerts with a `Show all` toggle when more are listed.

| alert | kind | level | when |
|---|---|---|---|
| `NAME failed` | `job_failed` | bad, urgent | a card failed |
| `NAME was interrupted` | `job_interrupted` | bad, urgent | a card was interrupted that nobody asked to stop (a reboot, a dead wrapper) |
| `NAME stopped at its limit`, `NAME killed at its limit`, `NAME stopped: memory was short` | `broker_limit`, `broker_oom`, `broker_shed` | bad | the guard stopped it at its limit; the kernel killed it there; the guard shed it |
| `Memory is short` | `broker_pressure` | bad, urgent | a guard warning: memory is short and nothing brokered is left to stop |
| `NAME is at its memory limit` | `broker_near_limit` | bad, urgent | a guard warning: a card that cannot resume is at its limit and is left running (raise it with `limit`, or the kernel kills it there) |
| `The GPU cannot be read` | `gpu_unreadable` | warn | once per outage |
| `NAME holds VRAM it did not declare` | `undeclared_vram` | warn | undeclared GPU use (section 5.2) |
| `The GPU queue starts nothing` | `queue_trouble` | bad | the dispatcher's config trouble, once per message |
| `MOUNT is almost full`, `Disk space is low on MOUNT` | `disk_bad`, `disk_warn` | bad, urgent; warn | a configured disk under 5 %, 10 % free; again after it had room |
| `The GPU queue ran empty` | `queue_empty` | info | nothing runs or waits any more, with no pause on; never sent |

## 10. Configuration

The state directory is `$CONTROLROOM_STATE`, else `$XDG_STATE_HOME/controlroom`, else
`~/.local/state/controlroom`. The optional config file is `$CONTROLROOM_CONFIG`, else
`$XDG_CONFIG_HOME/controlroom/config.json`, else `~/.config/controlroom/config.json`: a JSON object,
read again when it changes. A key outside this table (`gpu.adaptor` as much as `gpus`), or an
unknown kind field, is an error. `gpu`, `notify` and `remote` are objects merged one level over
their defaults; other keys replace theirs. While
it cannot be used the dispatcher starts nothing, and commands that need it fail with its error.

| key | default | effect |
|---|---|---|
| `port` | `8770` | the page's port |
| `projects_dirs` | `["~/Projects"]` | a job's project is the first directory below one of these |
| `projects` | `{}` | `NAME: {"paths": [dirs], "color": slot}`: directories whose jobs are NAME's (checked first; a path may be a pattern, `~/Projects/kiln-*`, so every matching directory is NAME), and its colour, 1 to 16 (9-16: the eight hues hatched; no project is grey) |
| `gpu.adapter` | `"nvidia"` | `"none"`: no GPU reading; GPU `run` jobs are refused, GPU cards wait (`GPU: no GPU adapter is configured`) |
| `gpu.oom_marks` | `RESOURCE_EXHAUSTED`, `CUDA_ERROR_OUT_OF_MEMORY`, `CUDA out of memory` | what an out-of-memory death looks like in a card's log |
| `notify.adapter`, `notify.app_name` | `"notify-send"`, `"controlroom"` | desktop notifications; `"none"` sends none |
| `unit_prefix`, `slice` | `"controlroom"`, `"controlroom.slice"` | units `<prefix>-dispatch-*`, `-guard-*`, `-page-*` and scopes `<prefix>-LEASE.scope`; their slice (the real state only) |
| `kinds`, `classes` | `{}` | section 4 |
| `watch_locks` | `[]` | `[{"path", "label"}]`: other tools' lock files the page shows |
| `disks` | `["/"]` | the page's disk tile (the first) and disk alerts |
| `job_env`, `project_env` | `{}` | variables for every card's job, and `PROJECT: {...}` for one project's, unless the submitter's environment has them |
| `checkpoint_globs` | `resume/step_*`, `checkpoints/*`, `*.ckpt`, `*.pt`, `*.eqx` | section 7.5 |
| `prune` | `[]` | `[{"path", "max_gib"}]`: trimmed after each card (section 7.6) |
| `remote.pythonpath`, `remote.hold_hook` | `[]`, `null` | the remote lane's hold hook (REMOTE_LANE.md); one that does not import or fails holds every card |

Variables: `CONTROLROOM_STATE`, `CONTROLROOM_CONFIG`, `CONTROLROOM_PROJECT`, `CONTROLROOM_AGENT`
(above); the timings `CONTROLROOM_POLL` (2 s), `CONTROLROOM_IDLE_S` (60),
`CONTROLROOM_EARLY_OOM_S` (60), `CONTROLROOM_BROKER_POLL` (1 s), `CONTROLROOM_GUARD_IDLE_S` (60),
each where its section says; `GPUJOB_ID` and `BROKER_LEASE`, set in jobs (section 7.8).

**A scratch state** is a `$CONTROLROOM_STATE` other than the default. Only there do the test
variables count: `CONTROLROOM_BOOT_ID` (a fake boot id), `CONTROLROOM_MEMINFO` (a stand-in
`/proc/meminfo`), `CONTROLROOM_NOTIFY` (the notifier; by default each notification is a line in
`<state>/notify.log`, never the desktop), `CONTROLROOM_SLICE` (else `controlroomscratch.slice`,
whose limits are never set). Unit and scope names carry `s<6 hex digits of the path's hash>-` after
the prefix; units also inherit the broker's timings and `PATH`.

## 11. Files

```
<state>/
  paused_user.txt   the user's pause      projects.json, .projects.lock   the projects
  notify.log        scratch state only: notifications kept instead of shown
  queue/            ID.json (a card, 0600), .lock, .ticket, .dispatch.lock, .dispatch.spawned,
                    dispatcher.json (pid, since, unit, status, trouble), fair.json (usages per
                    pool), gpu.json (the dispatcher's last GPU reading), notes.jsonl
  queue/logs/       ID.log (unless --log), LOG.N (a failed attempt's), dispatcher.log
  queue/notes/      AGENT@PROJECT.json: an agent's latest note
  broker/           leases/LEASE.json, settings.json (once changed), history.jsonl (ended leases
                    and the guard's warnings; cut to 200 rows past 1 MiB), room.json (Make
                    room's state and steps), requeue.json (cards shed this boot), guard.log,
                    gpu_reading.json (the latest GPU reading, shared), .lock, .gpu.lock,
                    .ticket, .guard.lock, .guard.spawned, .standby-v2 (guard heartbeat)
                    .cpu-window (recent host and per-scope CPU counters; expires after 3 s)
  locks/            gpu.lock, CLASS.N.lock
  room/             token (0600), page.log, alerts.jsonl, alerts_seen.json, alerts_state.json,
                    .alerts.lock
```

## 12. Settings

The broker's, kept in `<state>/broker/settings.json` once changed:

| setting | default | bounds | meaning |
|---|---|---|---|
| `floor_gib` | 10 | 4 to 32 | admission keeps MemAvailable, after promises, above this |
| `soft_gib`, `hard_gib` | 8, 6 | | below them the guard freezes, then stops, the next victim |
| `slice_high_gib` | 48 | 8 to 64, at most `slice_max_gib` | the slice's `MemoryHigh` |
| `slice_max_gib` | 52 | 8 to 64 | the slice's `MemoryMax`; also caps one job's need |
| `slice_swap_gib` | 24 | 1 to 128 | the slice's `MemorySwapMax` |
| `slice_cpu_weight` | 50 | 10 to 1000 | the slice's `CPUWeight`, against the desktop's 100 |
| `cpu_budget` | 30 | 4 to 96 | base thread budget |
| `overbook_pct` | 50 | 0 to 50 | extra threads as a percentage of the budget; maximum share of warm unused RAM promises to lend. Zero stops new loans. |
| `vram_headroom_mib` | 500 | 0 to 4096 | kept free beside a GPU job's need, of the memory programs can have (the reading's total leaves out the driver's own) |
| `room_target_gib` | 16 | 6 to 48, at least `floor_gib` | the MemAvailable Make room works for |
| `room_hours` | 6 | 0.25 to 24 | room ends by itself after this |
| `gpu_max_jobs` | 2 | 1 to 4 | GPU jobs at once, cards included |

The lines must keep 4 < `hard_gib` < `soft_gib` < `floor_gib` (by the code's note, Claude Code
reaps background shells below 4 GiB). Change them with `broker settings --floor-gib 12` (the rest
stay) or the page's Machine settings.... A change is checked, applied to the slice, then saved,
all or nothing: numbers out of bounds or refused by systemd are never kept.

## 13. Upgrading a live install

The checkout is the running tool: every `broker`, `gpujob` and `controlroom` call imports it, so a
merge changes what the next call runs. Processes already running keep the code they started with
until they end or are restarted: the guard, the page, the dispatcher, and every `broker run` that
waits in the line or supervises a job. So a change must read the state the old code wrote, and go
on writing every field the old code reads until those processes are gone (a reboot ends them all).

1. Never develop in the live checkout. Work in a separate git worktree and test on a scratch state
   (`CONTROLROOM_STATE`).
2. Install by one fast-forward: `git -C CHECKOUT merge --ff-only BRANCH`.
3. Restart what holds the old code. Running jobs are untouched (a job lives in its own scope and
   its supervisor is not restarted) and waiters keep their place:
   - the guard: `systemctl --user stop 'controlroom-guard-*.service'`, then `controlroom up` (the
     kernel's limits hold meanwhile);
   - the page: `controlroom page --stop`, then `controlroom page`;
   - the dispatcher restarts itself between cards, once the new files have stood 30 s and pass its
     start check (its log, `<state>/queue/logs/dispatcher.log`, says "changed; restarting").
4. Check: `controlroom status` and `broker status` (the same jobs and waiters as before),
   `systemctl --user list-units 'controlroom-*'` (a new guard, a new page), the page itself.
5. A `broker run` that was already waiting keeps the old rules until it starts. If a rule it waits
   on is gone, end its lease (`broker end LEASE`): its caller gets exit 75 and calls again.
6. Before rollback, stop new lending with `controlroom settings --overbook-pct 0` and
   leave the guard running until `broker status --json` shows no active `standby_mib`.
   An older guard cannot promote or thaw standby jobs. Restore the previous release
   using your normal deployment procedure, then repeat step 3.

## 14. Troubleshooting

| symptom | what to look at |
|---|---|
| a job waits `VRAM: needs ...` while the GPU looks free | the reason's `held by GPU jobs`: running GPU jobs hold their declared VRAM before they use it, for their whole life, and the waiter needs `vram_headroom_mib` beside its own. With the defaults a card (7000 MiB) and a render (3900) never fit together: they take turns. `controlroom broker status` has the GPU line |
| `suite: 1 of 1 slots taken (from outside by pid N)` | an external `flock` on the slot file: `ps -o pid,lstart,args -p N`; it frees when that process and its children end |
| `run` exits 75 | it waited `--wait-s` (default 1200 s) and never started: its last `[broker] ... waiting` line says why |
| a card stays interrupted | nothing requeues a card stopped by `interrupt`, at its limit, or by a reboot: `controlroom requeue ID` (after a limit stop, raise it with `limits` first) |
| the queue is paused and nobody knows why | `controlroom status`'s `pause:` line and the first line of `<state>/paused_user.txt` (who, when, how, note); `owner:` names room or the lease that owns it. `controlroom unpause` lifts it |
| the page says Locked | run `controlroom page --open` once for that browser; after `--new-token`, for every browser. With site storage blocked the key lasts one page view |
| `dispatcher: none` with cards waiting | `controlroom up`; after a reboot, `controlroom resume`. Its log: `<state>/queue/logs/dispatcher.log` |
| `the config ... cannot be used: ...` | fix the file (`controlroom where config`); the dispatcher goes on by itself, and running jobs run on |
| a job `stopped at its N GiB limit (peak ...)` | it reached 97 % of its limit: rerun with a higher `--ram-gib`/`--max-gib`, or for a card `limits ID`, then `requeue ID` |
| `this shell is outside the user manager ...` (exit 70) | an ssh or tty login, or cron, cannot put a job in a user scope: run it from a desktop terminal or as a user unit (`systemd-run --user`) |
