# controlroom: design of record

How do several coding agents decide what can safely start on one workstation? The queue
picks the next long GPU job fairly. The broker decides whether that job, a build or a
render fits alongside the work already running. A local page reads the same state and
explains each wait.

Start with [GPU accounting](#5-gpu-accounting), [project fairness](#7-projects-and-fairness)
or [sharing idle resources](#bounded-overbooking). For commands see the
[agent quickstart](AGENTS_QUICKSTART.md) and [reference](REFERENCE.md).

## 1. Layout

```
bin/controlroom          the front door          -> controlroom.cli.main
bin/gpujob               queue entry point       -> controlroom.queue.main
bin/broker               broker entry point      -> controlroom.broker.main
src/controlroom/
  config.py              state dir (XDG), machine config, the kinds and classes tables
  projects.py            projects: who a job belongs to, weight, tier, hold, colour
  adapters.py            everything machine-specific: NVIDIA, notify-send, systemd, cgroups
  queue.py               the job queue
  broker.py              the resource broker
  timing.py              local CPU measurements and timing-job admission headroom
  resume.py              pick-up after a reboot
  room.py                the page's state, alerts, controls, token, launcher
  server.py              the HTTP server: routes and request checks
  cli.py                 `controlroom <command>`
  web/                   index.html, app.css, app.js: no build step, no external request
tests/  docs/  skills/
```

Standard library only. The system python runs it. Nothing starts at boot: every long-lived
process (dispatcher, guard, page) is a transient user unit started by a command.

## 2. State and configuration

State directory: `$CONTROLROOM_STATE`, else `$XDG_STATE_HOME/controlroom`, else
`~/.local/state/controlroom`. A state dir named by `$CONTROLROOM_STATE` that is not the default one
is a **scratch state**: only there do the test variables count (stand-in boot id, meminfo, slice,
short polls), and there no desktop notification is ever sent (see adapters).

```
<state>/queue/<id>.json        one card per queued job, mode 0600
<state>/queue/{logs/,notes/,fair.json,gpu.json,dispatcher.json,.lock,.ticket,...}
<state>/broker/leases/<id>.json, settings.json, history.jsonl, room.json, guard.log, .lock, ...
<state>/paused_user.txt        the user's pause of the GPU queue
<state>/locks/gpu.lock         the GPU lock: queued cards and external `flock` runners take turns
<state>/locks/<class>.<n>.lock one file per class slot (section 6)
<state>/projects.json          per-project weight, tier, hold, colour (changed from the page)
<state>/room/{token,page.log,alerts.jsonl,alerts_seen.json,alerts_state.json}
```

Machine configuration: `$CONTROLROOM_CONFIG`, else `$XDG_CONFIG_HOME/controlroom/config.json`
(optional; `config.DEFAULTS` holds every key). Nothing about this machine is in the code: the
config names the projects' directories, the adapters, extra kinds, class slots, lock files to
watch, disks to show, per-project job environment, directories to prune, checkpoint globs and
the remote hook.

## 3. What a job is

Two ways in, one accounting:

- `controlroom run [options] -- CMD`: wait in the broker's line for room, run in a cgroup scope
  under kernel limits, exit with the command's code. Dies with the caller. For CPU suites, builds,
  renders, editors, sims: anything that should start as soon as it fits.
- `controlroom submit [options] -- CMD`: a **card**, persistent on disk, survives reboots, runs in
  fair turn order, one card at a time on this machine's GPU. For training and other long GPU jobs.
  When its turn comes the broker admits it like any other job.

Every card, lease, pause, hold and note carries `project` and `agent`. The project comes from
`--project`, else `$CONTROLROOM_PROJECT`, else the working directory (`projects.project_of`). The
agent comes from `--agent`, else `$CONTROLROOM_AGENT`; `submit` and `note` require one.

Job environment contract: `GPUJOB_ID=<card id>` in a card's job, `BROKER_LEASE=<lease id>` in
every brokered job (a nested `run` execs directly), plus `CONTROLROOM_PROJECT` and
`CONTROLROOM_AGENT`.

Exit codes: a card's `submit`/`wait` gives the command's own code, 75 interrupted, 125 cancelled,
126 not started, 128+n on a signal; `run` gives the command's own, 75 waited `--wait-s` and never
started, 64 bad usage or a need that can never fit, 70 the broker failed.

## 4. Kinds (config.KINDS, overridable in the config)

MiB and threads. `gpu`: the job touches the GPU. `cls`: the class whose slot it takes.

| kind | need/limit/swap GiB | cpus | vram | gpu | notes |
|---|---|---|---|---|---|
| `script` | 4 / 8 / 2 | 4 | 0 | no | the default |
| `small` | 4 / 6 / 2 | 1 | 0 | no | class `small` (2 slots), nice 19: a quick CPU job |
| `suite` | 12 / 18 / 6 | 4 | 0 | no | class `suite` (1 slot), nice 15: a big test suite or CPU run |
| `build` | 5 / 8 / 3 | 8 | 0 | no | a compile |
| `headless` | 3 / 4.5 / 1.5 | 4 | 0 | no | an engine or sim with no GPU |
| `commandlet` | 5 / 8 / 2.5 | 6 | 0 | no | a headless game-engine commandlet (no GPU) |
| `bake` | 6 / 9 / 3 | 8 | 0 | no | an asset bake |
| `render` | 5 / 8 / 2.5 | 6 | 3900 | yes | an offscreen render |
| `editor` | 12 / 18 / 4 | 12 | 3900 | yes | class `editor` (1 slot): a full game-engine GPU editor |
| `card` | 17 / 26 / 8 | 6 | 7000 | yes | a queued job (`submit --vram-mib` overrides); never named on a command line |
| `game` | none | - | measured | yes | the user's own: never waits, never limited, never shed |

Headless commandlets (`commandlet`, 0 MiB VRAM) and full GPU editors (`editor`, 3900 MiB VRAM,
1-slot class) are separate kinds rather than one catch-all kind so a GPU-using editor cannot be
admitted with 0 declared VRAM beside other GPU jobs. Any job that takes VRAM it did not declare is
measured and counted all the same (section 5).

Any job may pass `--vram-mib N` (N > 0 makes it a GPU job), `--gpu` (then a VRAM need above 0 is
required: refused otherwise, exit 64), `--nice N`, `--no-standby` (full RAM and protected CPU headroom).

## 5. GPU accounting

A GPU job cannot be judged safely by VRAM declaration alone or by instantaneous measurement alone,
and every GPU job must count under one rule regardless of whether it came from `run` or `submit`.
The admission rule (`broker.review`, for every GPU waiter, a card like any other through
`card_why`):

```
g        = the device reading (adapters.gpu_reading): used, processes, and total = the
           device's memory less what the driver keeps for itself (~335 of 10240 MiB on a 10 GB card)
R        = the running GPU leases: declared (gpu) or measured (>= 64 MiB found in its scope)
meas(l)  = MiB of the GPU's processes that live in l's scope (no scope: below its owner process)
held(l)  = max(l.vram_mib, meas(l))            # for the job's whole life
other    = max(0, g.used - sum(meas(l)))       # the desktop, games, browsers
free     = g.total - other - sum(held(l) for l in R)
```

A GPU waiter `c` waits when:
1. the GPU cannot be read (`GPU: <error>`): fail closed, and an alert;
2. `gpu_max_jobs` (setting, default 2) GPU jobs already run, whatever their kind (a game too);
3. `c.vram_mib + vram_headroom_mib > free` (setting, default 500);
4. its class has no free slot: one GPU editor runs at a time (class `editor`, section 6).

A job that declared no GPU but is measured holding VRAM (>= 64 MiB) becomes a GPU job from then on:
it is marked `gpu_undeclared`, counts in `R`, and raises one alert naming it. It is not stopped.

Design choices:

- **The larger of declared and measured, plus headroom.** Nothing enforces VRAM between ordinary
  processes on one GPU (Slurm's shards and MPS, Kubernetes time-slicing: none fences memory), and
  frameworks hold more than they need (JAX preallocates 75 % unless told not to, PyTorch keeps
  freed memory). So neither number alone is safe: the declaration covers a job before it has
  loaded, the measurement covers one that grew.
- **Whole-device memory is the base.** `nvidia-smi`'s per-process list misses other PID namespaces
  and lists some graphics clients without memory. What cannot be tied to a job stays in `other`,
  which still counts against `free`: an error can double count, never under count.
- **500 MiB of headroom, of memory programs can really have.** The reading's `total` already leaves
  out the driver's own reservation (~335 MiB on a 10 GB card), so 500 MiB is genuine margin and two
  default renders still fit beside a 1.5 GiB desktop (9905 - 1500 - 2 x 3900 = 605). It is a
  tunable setting (`vram_headroom_mib`).
- **One GPU editor at a time, by rule and not by arithmetic.** Two editors declare 7.8 GiB and
  would pass the VRAM check beside a small desktop, yet what an editor holds depends on what is
  opened in it afterwards. The class makes the machine's rule explicit; a config for a larger card
  can raise `classes.editor.slots`.
- **One rule for every job, cards included.** Training is a GPU job like any other: with the
  defaults a 7000 MiB card and a 3900 MiB render do not fit together on a 10 GB card, so they take
  turns by the same arithmetic; a card that declares less shares. The queue still runs one card at
  a time on this machine's GPU, on purpose.
- **A frozen or suspended job keeps its VRAM**, so it stays counted until it ends.
- **A full display GPU can freeze the whole desktop session** rather than fail one program when the
  workstation drives its monitors from the same GPU. Hence fail closed on an unreadable GPU and
  headroom beside every GPU job. There is no alert for a nearly full device: game-engine and ML
  workloads often fill available VRAM by design, so a high-VRAM alert fires on normal work.

## 6. Classes and slot locks

A class is a named set of slots (config `classes`; defaults `suite: 1`, `small: 2`,
`editor: 1`). A job of a kind with `cls` waits for a free slot: `"suite: 1 of 1 slots taken (by
<name>)"`. Each slot is a lock file `<state>/locks/<class>.<n>.lock`; the job holds a `flock` on
it for its life (the descriptor is inherited by the job, so the lock lives as long as any of its
processes). A slot whose file is flocked from outside the tool is taken too, and the reason names
the holder's pid. Kinds carry `nice` (and `affinity`, from the config) applied to the command.

## 7. Projects and fairness

`<state>/projects.json`: `{name: {"weight": 1.0, "tier": 0, "hold": null|{by, note, since}, "color": slot}}`. The colour is a slot (1-16: 8 validated hues solid, then the same 8 hatched) of the page's categorical palette, taken in order.
Weight 0.25-8; tier -1 background, 0 normal, +1 front. Changed by `controlroom project` and from
the page. A project never seen before gets the defaults and the next colour of the palette.

**The queue (cards).** Order of the waiting, unheld cards of one pool:
1. effective class `prio + tier`, highest first;
2. within it, bumped cards first, oldest bump first;
3. then fair turn by least service: the project with the least usage, in it the agent with the
   least usage, then that agent's cards, requeued ones first, then by ticket. After each pick the
   simulation adds `est_min / weight` to the project and `est_min` to the agent, and picks again.

`fair.json` holds `{pool: {"projects": {P: usage}, "agents": {P: {A: usage}}, "active": {P: [A]}}}`
in minutes (a project's divided by its weight); `active` is who had an active card (running, or
waiting and neither held nor of a held project) when the usages were last brought up to date. A
start charges the estimate; the stop corrects it to the actual time. A project (or an agent in
its project) that becomes active again is raised to the least usage among those that stayed
active, less the estimates of their cards still running (charged, not yet served): it banks no
credit while it had nothing queued, and it owes nothing for a card that started before it came,
so one card submitted during another project's long run is next, not after that project's next
card. When no card of the pool stays active, its usages start over (nobody carries a debt over
an idle spell). Changing a weight takes effect at the next pick. No tags are kept on cards.

Why least service with a reset, and no decay half-life as Slurm or HTCondor have: on one
workstation the queue runs empty often, which forgives everything; while it stays busy, a
project that had a burst is behind only until the others have had the same service, which is
the point. A start charges the estimate at once (so a burst cannot outrun the bookkeeping) and
the stop bills the time actually used (so a padded estimate costs nothing in the end).

**The broker's line (`run` waiters, and the card whose turn it is).** `(-(prio + tier), k /
weight, requested)`, `k` being the waiter's index among its own project's waiters: round robin
across projects, so a project that queues fifty jobs cannot push another's one job behind them.
A waiter short of RAM holds back every later one; short of CPU, the later ones with threads; short
of the GPU, the later GPU jobs. It keeps a place only for what could start it: none in RAM or
threads while the GPU or its slot holds it back, none on the GPU when only other programs' memory
(a game, the desktop) does. The card's place keeps later renders from starving it.

**A project on hold** starts nothing new: its cards are passed over and its `run` waiters wait,
each with "project P is on hold (by X: note)". What already runs is left alone.

### Bounded overbooking

A build that reserved 12 GiB but currently holds 1 GiB may need the rest later. Count
the whole promise in status and in the normal admission check. Let ordinary CPU jobs
use some slack only when both the live readings and past runs allow it. Never lend a
GPU job's reservation, a queued card's, a game’s, or an unscoped reservation. A new
job cannot lend at launch, and a borrower cannot lend while on standby.

**Threads.** With one-minute load below 60% of the configured budget, permit up to
`overbook_pct` extra percent (default and maximum 50%). Rounded-up load plus cold
threads and starts in this pass must still fit the budget. A cold job is less than
60 seconds old or not positively measured as ordinary work. When load rises, the
extra seats disappear; the kernel time-slices work already running.

**Timing jobs.** `run --no-standby` always reserves its full RAM and CPU request. Locally,
the guard samples `cpu.stat` for each scope and busy CPU ticks from `/proc/stat`. Five
consecutive intervals make a window. Every reader also checks for bursts since publication.
Missing scopes, cold starts (under 60 s), protected work, GPU jobs, cards, and unscoped
reservations keep their full thread charge. An ordinary CPU scope is idle only if its peak
stays at or below 10% of its declaration (minimum threshold 0.25 thread) throughout.

Beside a timing job, or when considering one, use the larger of rounded-up one-minute load
and measured peak busy threads. Call this B, the idle declarations I and hardware threads H.
Reclaim at most I − B − 1 promises, never more than `cpu_budget × overbook_pct / 100`, and
none at B ≥ 60% of H. Independently require non-idle promises plus B, one spare thread,
the new work and the SMT allowance to fit H. Count each start immediately. A missing or
stale window, a stopped guard or zero overbooking restores configured promise accounting.
Status keeps showing original promises; the wait reason says how many threads fit now.

The broker asks Linux for a separate [core-scheduling cookie](https://docs.kernel.org/admin-guide/hw-vuln/core-scheduling.html)
for each local timing job. Children inherit it. For a pre-upgrade timing job it puts the
cookie on new neighbours instead. On SMT reserve one sibling per recently active protected
thread plus one, capped at the declaration; reserve all siblings before measurement.
If the kernel lacks core scheduling, do not reclaim idle CPU on SMT. Sibling isolation is
not exclusive CPU time: the scheduler can still time-slice a core.

When a wide waiter lacks only CPU under this measured rule, let one smaller request that
fits use the gap. Check the head again on every pass; a younger running CPU job closes
the gap to further bypasses. This never skips a RAM, GPU or class constraint.

**RAM.** The line is still decided under one lock, with GPU and class checks unchanged.
Several loans can coexist. Ordinary CPU and RAM lending require a recent guard heartbeat,
working slice limits and healthy pressure readings. No new loans during Make room, a
freeze, or a stop. No RAM standby alongside a timing job.

1. Take the smaller of MemAvailable above the floor and room to the slice's actual
   MemoryHigh, counting anonymous, shared and kernel memory. Charge normal jobs their
   remaining need and possible swap-ins. Missing measurements cost the full target.
   Lend at most `overbook_pct` percent of the warm unused promises after protecting
   forecasts. Cap lending at free swap minus 1 GiB, never add swap to available RAM.
2. Require each request to fit individually with 512 MiB to spare. Charge the whole
   cohort its provisional MemoryHighs plus **512 MiB per job**, including scopes still
   starting. Aim for 2 GiB, or more when strictly backed or required by a forecast.
   Require at least 1 GiB, at most half the declaration, and forecast demand at most
   80% of that high. Apply the throttle from exec. Do not lower the hard limit.
3. At 46 GiB available, a 10 GiB floor, 36.5 GiB of idle eligible promises and enough
   slice room and swap, the shared budget is 36 − 36.5 + 18.25 = 17.75 GiB. If CPU
   and slots also fit, seven 8 GiB requests can each start at 2 GiB plus 512 MiB
   cushion (17.5 total), not an eighth.
4. Every guard tick, recompute the budget and reserve another interval of observed
   headroom loss. Park jobs at 85% of the throttle or stalling. Below 256 MiB spare
   per active borrower, park enough of the newest first. On pressure or lost slice
   readings, park all. One systemd call covers the wave. Frozen pages stay charged.
5. After five stable seconds, restore one eligible borrower, oldest first. Below 65%
   of its throttle a job can resume capped once its launch margin returns. A growing
   job needs strict backing before promotion. Set MemoryHigh before thawing. The lease
   records the throttle and who froze it so guard restarts can recover.

[Linux cgroup v2](https://docs.kernel.org/admin-guide/cgroup-v2.html) defines MemoryHigh
as reclaim throttling, not a hard cap. Freezing takes time and does not free resident
pages. No sampling rule can guarantee against simultaneous bursts. Keep the floor, hard
limits and independent emergency guard.

### Learning from completed work

Look at the most recent 200 history rows. Match project, kind and job name, and take
up to eight measured successes in the past 30 days per metric. Skip jobs started on
standby: a throttle could hide their demand. With fewer than three samples, use live
checks alone. These estimates can withhold credit but never increase it.

- Reserve the largest measured scope peak plus 25%. A recent memory failure protects
  at least the full request until expiry or eight newer successes.
- Sample one-minute machine load every ten seconds after warm-up. Use the 75th
  percentile of recent run maxima as a lower bound on load for lending. This measures
  how busy the machine was, not CPU time attributable to a job.

## 8. Pauses and holds

- The user's pause of the GPU queue (`pause [--now] [--note]`, `unpause`): writes
  `<state>/paused_user.txt` (with optional owner lease); lifting the pause requeues the job it
  interrupted. It holds the queue's cards only.
- A reservation (`lease --ttl-min M | --owner-pid PID`): resources held with no process, with
  `--note` (for example, an interactive editor session or a GPU hold). Shown under holds with its
  owner.
- A card hold (`hold`/`release`), holds since a reboot, and Make room (`room on|off`).
- A project hold: section 7.

## 9. Configuration hooks and extension points

Project-specific concerns stay out of the core code and live in `config.json`:

- **Job environment and cache pruning:** `job_env` and `project_env` set default variables for
  queued cards (such as a compilation cache directory), and `prune` names directories the
  dispatcher trims after each card (oldest files first, to 80 % of `max_gib`).
- **Checkpoint discovery:** `checkpoint_globs` names the patterns shown as the newest checkpoint
  for an interrupted card in its run directory.
- **Remote GPU lanes:** the core keeps `lane`, `host`, the two fairness pools and the worker
  interface (`docs/REMOTE_LANE.md`); `remote.hold_hook` names an optional function that may hold a
  local card (for example, while remote outputs are still syncing).
- **One admission rule for every GPU job:** there are no render windows or exclusive GPU flags; a
  job that needs the GPU alone declares enough VRAM to leave no room beside it, and a reservation
  (`lease`) holds room ahead of an interactive session.

## 10. The page's state: `GET /api/state` (API 1)

Built by `room.Collector`, rendered by `web/app.js`. Times are epoch seconds, memory is MiB.

```
{ "api": 1, "started": t, "time": t, "host": "name", "error": null,
  "machine": {
    "gpu": {"name", "util", "temp_c", "power_w", "power_limit_w", "vram_total", "vram_used",
            "vram_other", "vram_held", "headroom", "max_jobs", "error": null,
            "by_project": {P: mib},
            "processes": [{"pid", "name", "mib", "job": id|null, "project": P|null}]},
    "ram":  {"total", "available", "jobs", "by_project": {P: mib}, "promised",
             "floor", "soft", "hard", "reaper"},
    "swap": {"total", "used"},
    "cpu":  {"threads", "busy": float|null, "load", "promised", "budget", "by_project": {P: threads}},
    "disk": [{"mount", "total_gib", "free_gib"}],
    "others": [{"name", "mib"}] },
  "projects": [{"name", "color", "weight", "tier", "hold": {by, note, since}|null,
                "running", "waiting", "queued_min", "usage_min", "share": 0..1}],
  "running": [{"id", "type": "card"|"run"|"game", "name", "project", "agent", "kind",
               "state": "running"|"starting"|"over need"|"throttled"|"frozen"|"stopping"|"no limits",
               "started", "gpu": bool, "resumable": bool, "prio",
               "progress": {"frac", "step", "total", "rate", "eta_s", "source"}|null,
               "ram": {"used", "need", "max", "swap_used", "swap", "peak"},
               "vram": {"used", "declared", "undeclared": bool}|null,
               "cpu": {"used", "cpus", "limit"},
               "last_line": str|null, "note": str|null, "lease": id|null, "card": id|null,
               "frozen_by": str|null, "host": str|null}],
  "queue": {"next": id|null, "holding": str|null, "dispatcher": {...}|null, "queued_min",
            "trouble": str|null,   # a broken config file: the queue starts nothing until it loads
            "waiting": [{"pos", "id", "name", "project", "agent", "prio", "eff_prio", "est_min",
                         "starts_at": t|null, "why": str|null, "bumped": bool, "lane",
                         "vram_mib", "ram_mib", "resumable", "queued": t}],
            "held": [{...card fields, "held_by": "hold"|"reboot", "note"}],
            "interrupted": [{...card fields, "last_line", "checkpoint", "requeue": str}]},
  "line": [{"id", "name", "project", "agent", "kind", "prio", "ram_mib", "cpus", "vram_mib",
            "requested", "why"}],
  "pause": {"on": bool, "mode", "since", "by", "note", "owner", "stale": bool,
            "interrupted": {"id", "state"}|null, "running": id|null,
            "resume_refused": str|null, "interrupt_refused": str|null},
  "room": {"on": bool, "since", "until", "steps": [str]},
  "holds": [{"type": "pause"|"reservation"|"room"|"project"|"card", "id", "title",
             "project", "agent", "note", "since", "until": t|null, "detail"}],
  "locks": [{"name", "type": "class"|"gpu"|"file", "slots", "path",
             "holders": [{"slot", "job": id|null, "name", "project", "agent", "pid", "outside": bool, "since"}],
             "waiters": [{"name", "project", "pid"}]}],
  "notes": [{"project", "agent", "text", "time"}],
  "alerts": [{"key", "kind", "time", "level": "bad"|"warn"|"info", "title", "text", "project": P|null}],
  "alerts_hidden": [kind], "alert_kinds": {kind: label},
  "alert_error": str|null, "notify": bool,
  "history": [{"id", "type": "card"|"run"|"reservation", "name", "project", "agent",
               "kind", "outcome": "done"|"failed"|"cancelled"|"interrupted"|"limit"|"oom"|"shed"|"stopped"|"ended",
               "code", "started", "ended", "text", "peak_mib"}],
  "settings": {...broker settings}, "kinds": {...}, "classes": {...} }
```

Other routes: `GET /` and the three static files; `GET /api/log?id=<card id>&lines=N` (the tail of
a card's log, read-only); `POST /api/check`, `/api/opencode`, `/api/redeem`, `/api/act`.

Controls (`POST /api/act`, body `{"action": ..., ...}`): `cancel`, `kill` (confirm = the id),
`bump`, `hold`, `release`, `lane`, `pause` (`now`, `note`), `unpause`, `room` (`on`), `settings`,
`limit`, `freeze`, `thaw`, `stop` (confirm = the lease), `alert_dismiss` (`key`), `alert_clear`
(optional `project`), `alert_hide` (`kind`), `alert_unhide` (`kind`), and `project` (`name`, any of
`weight`, `tier`, `hold`: note or null, `color`).

Security: binds 127.0.0.1 only; the Host header must name
it; a POST needs the page's own Origin, a JSON body of at most 4 KiB and the token in
`X-CR-Token`, compared in constant time; `redeem` trades a one-time code (good once, 2 min) for
the token; no CORS headers, OPTIONS gets 405; responses may not be framed; ids are checked against
their format before anything is touched; the unit is sandboxed (`ProtectSystem=strict`,
`ProtectHome=read-only`, `ReadWritePaths=<state>`, `PrivateTmp`, `NoNewPrivileges`,
`RestrictAddressFamilies=AF_UNIX AF_INET AF_NETLINK`); the token file is 0600 and never printed
except by `page --url`; the page's Content-Security-Policy is `default-src 'self'`.
