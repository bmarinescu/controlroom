# controlroom

**Run several coding agents on one Linux workstation without giving each one the whole machine.**

One agent starts a build, another runs tests, and a third wants the GPU for training. Give
them the same command-line tool. They can work in parallel when there's room, wait with a
specific reason when there isn't, and see what the other projects are running.

```sh
controlroom run --kind build --name compiler -- cmake --build build -j 8
controlroom run --kind suite --no-standby -- pytest tests/timing
controlroom status
```

[Try it](#try-it) · [Connect your agents](#tell-your-agents) · [How scheduling works](#how-it-decides) · [Reference](docs/REFERENCE.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/screenshots/dark.png">
  <img alt="The controlroom page: GPU, VRAM, memory and CPU tiles, four running jobs from four projects with their limits and progress, alerts, and each project's share" src="docs/screenshots/light.png">
</picture>

## What changes when agents share a queue

- **A build can use RAM a test reserved but isn't using.** Several CPU jobs can start on
  standby at once. The broker learns from past peaks and checks live pressure. If demand
  rises, the guard can pause borrowers and resume the same processes. Tests with deadlines
  can opt out.
- **A short GPU job can get a turn between training runs.** `submit` stores long jobs on disk
  and shares GPU time across projects and agents. `run` is for work you want to wait for now.
  Both count VRAM, including what the desktop uses.
- **You can see why a command is waiting.** The terminal and local dashboard show which
  resource or slot is short. Use the page to hold a project, reorder the GPU queue or make
  room for your own work.

**Requirements:** Linux, a systemd user session with cgroup v2, and Python 3.12+. GPU
scheduling needs NVIDIA's `nvidia-smi`; CPU-only setups are supported. No Python runtime
dependencies outside the standard library, no build step, no service to install at boot.

## Try it

### See two agents share one slot

Clone once. In **both terminals**, enter the checkout and use the same scratch state.
It has its own queue and sends no desktop notifications.

```sh
git clone https://github.com/bmarinescu/controlroom.git  # once
cd controlroom
export CONTROLROOM_STATE="$PWD/.scratch/quickstart"
```

In the first terminal, take the default test-suite slot for 30 seconds:

```sh
bin/controlroom run --kind suite -- sleep 30
```

In the second, run this while the first is still busy:

```sh
bin/controlroom run --kind suite -- echo "my turn"
```

The second command reports `suite: 1 of 1 slots taken (by sleep)`. It can name other
shortages too. Once the slot and resources are available, it prints `my turn` and exits.
No retry loop, and no lock file for either agent to manage.

`bin/controlroom kinds` lists the job sizes and slots. A `suite` requests 12 GiB and four
threads by default. Override the numbers with `--ram-gib`, `--cpus` or `--vram-mib`.
Check the [defaults](#configure) before running on a smaller machine.

### Queue a GPU job

With an NVIDIA GPU, try a short placeholder that **reserves** GPU space without using it:

```sh
bin/controlroom submit --agent trainer --project birdsong --name smoke --est-min 1 --detach -- sleep 30
bin/controlroom status
```

`submit` prints a job ID. Use `bin/controlroom wait ID` to get its exit code. For real
training, replace `sleep 30` with your command and give a realistic estimate. Add
`--resumable` only if the program can load a checkpoint when passed `--resume`.

### Open the dashboard

```sh
bin/controlroom page --open
bin/controlroom page --stop    # when you're done
```

Just browsing? `tests/demo/serve_demo.py 8791` serves an example with fictional jobs at
[localhost:8791](http://127.0.0.1:8791/#t=demo). It does not read your queue.

**To use it for real**, let the trial finish, `unset CONTROLROOM_STATE` in both terminals,
and add the checkout's `bin/` to the `PATH` your agents inherit. All projects must use the
same state directory (default: `~/.local/state/controlroom`). Keep scratch states out of
`/tmp`: the page's sandbox has a private temporary directory.

## Tell your agents

Any agent that runs shell commands can use controlroom. Put this in each project's
`AGENTS.md` or `CLAUDE.md`:

```markdown
## Heavy jobs go through controlroom

This machine is shared with other agents and projects. Heavy jobs go through `controlroom`,
never as bare commands.

- Heavy means: GPU use beyond a few-second probe, more than 2 GiB of RAM, or more than
  4 threads for over a minute (test suites, compiles, training, renders). Anything smaller: just run it.
- Work you wait for: `controlroom run --kind KIND -- CMD...`. `controlroom kinds` lists the kinds
  (`small`, `suite`, `build`, `render`, ...). Say what differs with `--ram-gib`, `--cpus`,
  `--vram-mib`; anything that opens the GPU declares its VRAM.
- Use a stable `--name` for repeated work. For a test with wall-clock deadlines, add
  `--no-standby` to the outermost `run`. Otherwise, a RAM standby pause is normal: let it resume.
- Long GPU jobs: `controlroom submit --agent ROLE --name NAME --est-min MINUTES [--resumable] -- CMD...`
- A `[broker] ... waiting` line means the job is waiting for room; it is not an error. Exit 75
  means it did not run, or was interrupted: try again later.
- Never work around a wait (a bare command, a smaller kind, declaring less than you use), and
  never pause, cancel or stop work that is not yours.
- `controlroom status` shows what runs, what waits and why.
```

See [the agent quickstart](docs/AGENTS_QUICKSTART.md) for job sizes, wait reasons and exit codes.

### As an Agent Skill

The [controlroom skill](skills/controlroom/SKILL.md) teaches agents when to queue work,
how to declare resources and what to do if a job waits. **The plugin supplies instructions,
not the executable.** Put `controlroom` on your agents' `PATH` first. In Claude Code:

```text
/plugin marketplace add bmarinescu/controlroom
/plugin install controlroom@controlroom
```

Another agent that supports Agent Skills, or that can be pointed at a file, can read `skills/controlroom/SKILL.md` directly.

## How it decides

**Memory and CPU.** The broker checks each job against available RAM, existing promises,
a free-memory floor and a thread budget. Quiet CPUs can share threads. For local CPU jobs
with spare memory, the broker also checks recent runs of the same name, kind and project.
It reserves space for expected peaks before lending idle RAM.

**Standby in practice.** Suppose 46 GiB is available, the floor is 10 GiB and warm builds
have 36.5 GiB reserved but unused. Strict admission would make every new build wait.
With healthy readings and enough CPU and slice capacity, six 8 GiB builds can instead
start with a temporary 2 GiB memory throttle each. They keep their normal hard limits.
If the budget shrinks, the guard parks the newest borrowers first. Frozen jobs still hold
memory. Recovery admits one eligible job at a time after five stable seconds.

**Timing tests.** Use `run --no-standby` for jobs with deadlines. They keep their full
reservation, and controlroom asks Linux to keep unrelated work off sibling hardware
threads. A service that reserved eight threads but barely uses one needn't block your
next build: the guard checks recent CPU use and leaves headroom for the timing job.
This doesn't guarantee exclusive CPU time or stop emergency measures.
`controlroom settings --overbook-pct 0` disables **new** loans. [See the safety checks](docs/DESIGN.md#bounded-overbooking).

**GPU.** No VRAM loans. Each GPU job counts at the larger of its declaration and its
measured usage. By default, at most two GPU jobs run, with 500 MiB kept free. A job that
declares no GPU but uses at least 64 MiB of VRAM is flagged and counted from then on.

**Why a job waits.** The reason, with its numbers, is printed in the terminal and listed on the page:

![The page's "Waiting for room" tab: one job waits for VRAM, one for the test-suite slot, one for CPU threads, each with the numbers](docs/screenshots/waiting.png)

**Whose turn it is.** The GPU queue serves the project that has had the least GPU time for its weight, then the agent with the least within that project. The `run` line rotates across projects, so a project that queues fifty builds cannot push another project's one test run behind them. You set a project's weight and tier (background, normal, front) or put it on hold from the page or with `controlroom project`:

![The GPU queue: five jobs from three projects in turn order, a front-tier project's evals first, each with its estimate and expected start](docs/screenshots/fairness.png)

**Memory emergencies.** The guard checks once a second in addition to the kernel's cgroup
limits. Below 8 GiB available by default it freezes eligible jobs. Below 6 GiB it can stop
work, lowest priority first. It warns instead of stopping a queued job that cannot resume.
These emergency actions are separate from a standby pause. [Guard details](docs/REFERENCE.md#63-the-guard).

**After a reboot.** Nothing starts at boot. The queue is on disk: `controlroom resume` shows what the reboot interrupted and what was still queued, asks once, and puts it back in line. A `--resumable` job is run again with `--resume` added to its command and continues from its own checkpoint; any other starts over. `run` jobs end with whoever started them.

## Limits

- **It is cooperative.** Only jobs started through `controlroom` are limited. An agent that was never told about it, or ignores it, can still take the machine down. What such programs use is at least seen: their memory and VRAM count when a job asks for room.
- **VRAM is counted, not fenced.** The kernel has no VRAM limit to set. A job that takes more than it declared is counted at what it holds and flagged; nothing stops it from taking it.
- **One machine, one NVIDIA GPU.** Only the first GPU that `nvidia-smi` reports is read. On a machine without one, set `"gpu": {"adapter": "none"}` in the config: `run` works, GPU jobs are refused.
- **A desktop session.** Jobs get their limits from your systemd user manager, so `run` refuses to start from a plain SSH or tty login or from cron. Start it from a desktop terminal or a user unit (`systemd-run --user`).
- **Not a security boundary.** The page listens on 127.0.0.1 only and its controls need a token, which keeps other sites and browser tabs out. Any program running as you can still read the state and run the commands.
- **The defaults fit one machine.** They assume 64 GiB of RAM, 24 threads and a 10 GiB GPU. Change them under **Machine settings** on the page, or in the config.

## Configure

For a different machine, start with `bin/controlroom settings` or **Machine settings** on the
page. Set the memory floor, slice limits and CPU budget before choosing job sizes.

The optional machine config is `~/.config/controlroom/config.json` (or `$CONTROLROOM_CONFIG`). It can change a kind or add one; sizes are in MiB:

```json
{
  "projects_dirs": ["~/Projects"],
  "gpu": { "adapter": "nvidia" },
  "kinds": {
    "build": { "ram": 4096, "max": 6144, "cpus": 6 }
  }
}
```

A job's project is the first directory below one of `projects_dirs` on the path it runs in (`~/Projects/kiln/build` belongs to `kiln`), unless `--project` or `$CONTROLROOM_PROJECT` names one.

## More

- [docs/AGENTS_QUICKSTART.md](docs/AGENTS_QUICKSTART.md): the two pages an agent reads
- [docs/REFERENCE.md](docs/REFERENCE.md): every command, option, setting and state file
- [docs/DESIGN.md](docs/DESIGN.md): the admission rules, fairness, the memory guard and the page's state

Tests need only `pytest`. Each runs on a scratch state in a temporary directory; none touches the GPU, the desktop or a real queue:

```sh
uv venv .venv && uv pip install --python .venv/bin/python pytest
.venv/bin/python -m pytest -q
```

MIT licence: see [LICENSE](LICENSE).
