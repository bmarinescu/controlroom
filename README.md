# controlroom

One workstation, many AI agents, one GPU. Heavy jobs wait for room instead of crashing each other.

A job queue, kernel RAM/CPU limits and a local dashboard. Python standard library only.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/screenshots/dark.png">
  <img alt="The controlroom page: GPU, VRAM, memory and CPU tiles, four running jobs from four projects with their limits and progress, alerts, and each project's share" src="docs/screenshots/light.png">
</picture>

**Needs:** Linux with a systemd user session and cgroups v2, Python 3.12+, and `nvidia-smi` for GPU jobs (a machine without an NVIDIA GPU can still use the RAM and CPU side). Not for macOS or Windows.

## The problem

You let several coding agents work in several repositories on one machine. Each is careful on its own; none knows about the others.

- Three of them start a test suite and a C++ build in the same minute. Memory runs out, the desktop freezes, and the kernel kills your editor.
- A training run and an offscreen render both open the one GPU. One of them dies with CUDA out-of-memory an hour in.
- Five sessions are busy and you cannot tell what is running, what is waiting, or which one took 40 GiB.

A cluster scheduler is too much for one desk, and a lock file knows nothing about RAM, VRAM or whose turn it is.

## What you get

- **A line for work that should start now** (`controlroom run`). A test suite, a build or a render starts when its RAM, CPU threads and VRAM fit beside what already runs, and then runs under kernel limits on memory, swap and CPU. Until it fits, it waits and says why.
- **A queue for long GPU jobs** (`controlroom submit`). Training runs and evals wait on disk and take fair turns across projects. You can pause the queue, reorder it, and pick it up again after a reboot.
- **A page** (`controlroom page`). One local dashboard for the whole machine: what runs, what waits and why, which project had how much, with controls to freeze, stop, hold and reorder.

There is no build step, no Python dependency and no daemon to install. Two helper processes start when there is work and exit after a minute without any; the page runs when you start it.

## Try it

Nothing to install: run it from the checkout. A scratch state keeps the trial apart from any real use and sends no desktop notifications.

```sh
git clone https://github.com/bmarinescu/controlroom.git
cd controlroom
export CONTROLROOM_STATE="$HOME/controlroom-try"
```

**A job that waits for room.** In one terminal, hold the machine's one test-suite slot for half a minute:

```sh
bin/controlroom run --kind suite -- sleep 30
```

In a second terminal (same `cd` and `export`), ask for the same while the first still runs:

```sh
bin/controlroom run --kind suite -- echo "my turn"
```

```text
[broker] echo: waiting 0 s: RAM: needs 12 GiB, 11.1 GiB free above the 10 GiB floor (33.1 available, 12 promised); suite: 1 of 1 slots taken (by sleep)
[...]
[broker] echo: started as 000002-echo: need 12 GiB, limit 18 GiB, swap 6 GiB, suite slot 0
my turn
```

`--kind` is a named job size. A `suite` declares 12 GiB of RAM and 4 threads, is stopped at 18 GiB, and runs one at a time. The second job waited for two reasons and printed both: the slot was taken, and on the busy machine this was recorded on, another 12 GiB did not fit above the 10 GiB that are kept free. `bin/controlroom kinds` lists the sizes; `--ram-gib`, `--cpus` and `--vram-mib` say what differs for one job. In real use the command after `--` is your `pytest tests/ -n 4` or `cmake --build`.

**A queued GPU job.** `submit` puts a job in the GPU queue and, with `--detach`, returns at once:

```sh
bin/controlroom submit --agent trainer --project birdsong --name birdsong_v4 --est-min 10 --detach -- sleep 600
bin/controlroom status
```

```text
gpujob: queued 00001-trainer-birdsong_v4
gpujob: detached; `gpujob wait 00001-trainer-birdsong_v4` for its exit code
```

From `status`, ten seconds later (some lines left out):

```text
GPU: 00001-trainer-birdsong_v4 (birdsong/trainer) running 0m09s; 2%, ETA 10 min (estimate)
queue: 0 waiting for this machine's GPU, 0.0 h estimated

RAM   31.3 of 62.7 GiB available, 17 promised; floor 10, soft 8, hard 6, reaper 4
swap  14.7 of 69 GiB used
CPU   load 22.9, 6 of 30 promised
GPU   1172 of 9873 MiB in use, 1172 by other programs; 7000 held by GPU jobs (each the larger of its declared and its measured); at most 2 GPU jobs, 500 MiB headroom
[...]
  000001-00001-trainer-birdsong_v4     running    uses 0 of 17 GiB, limit 26; birdsong/trainer, VRAM 0 of 7000 MiB
```

The job declared the default 7000 MiB of VRAM and 17 GiB of RAM, so that much is held for it, whatever a `sleep` really uses. A real one is the same line around your own command, for example `--est-min 90 --resumable -- python train.py`. `gpujob` in the output is an alias: `bin/gpujob wait ID` and `bin/controlroom wait ID` are the same command.

**The page.**

```sh
bin/controlroom page --open        # http://127.0.0.1:8770 in your browser, controls unlocked
```

To look around the page with made-up data instead, touching nothing on your machine:

```sh
tests/demo/serve_demo.py 8791      # then open http://127.0.0.1:8791/#t=demo
```

**Clean up.**

```sh
bin/controlroom cancel --kill 00001-trainer-birdsong_v4
bin/controlroom page --stop
rm -r "$HOME/controlroom-try"
```

Keep a scratch state out of `/tmp`: the page's server runs sandboxed with a private `/tmp` and could not read it. For real use, leave `CONTROLROOM_STATE` unset (the state is then `~/.local/state/controlroom`) and put `bin/` on your `PATH`.

## Tell your agents

An agent uses only what it is told about. Put `bin/` on the `PATH` your agents get, then paste this into each project's `AGENTS.md` or `CLAUDE.md`:

```markdown
## Heavy jobs go through controlroom

This machine is shared with other agents and projects. Heavy jobs go through `controlroom`,
never as bare commands.

- Heavy means: GPU use beyond a few-second probe, more than 2 GiB of RAM, or more than
  4 threads for over a minute (test suites, compiles, training, renders). Anything smaller: just run it.
- Work you wait for: `controlroom run --kind KIND -- CMD...`. `controlroom kinds` lists the kinds
  (`small`, `suite`, `build`, `render`, ...). Say what differs with `--ram-gib`, `--cpus`,
  `--vram-mib`; anything that opens the GPU declares its VRAM.
- Long GPU jobs: `controlroom submit --agent ROLE --name NAME --est-min MINUTES [--resumable] -- CMD...`
- A `[broker] ... waiting` line means the job is waiting for room; it is not an error. Exit 75
  means it did not run, or was interrupted: try again later.
- Never work around a wait (a bare command, a smaller kind, declaring less than you use), and
  never pause, cancel or stop work that is not yours.
- `controlroom status` shows what runs, what waits and why.
```

It works with any agent that can run a shell command. The longer version, with the table of kinds and every exit code, is [docs/AGENTS_QUICKSTART.md](docs/AGENTS_QUICKSTART.md).

### As an Agent Skill

The same rules ship as a skill, [skills/controlroom/SKILL.md](skills/controlroom/SKILL.md), which an agent loads when it is about to run something heavy. In Claude Code, install it as a plugin:

```text
/plugin marketplace add bmarinescu/controlroom
/plugin install controlroom@controlroom
```

Another agent that supports Agent Skills, or that can be pointed at a file, can read `skills/controlroom/SKILL.md` directly.

## How it decides

**What is counted.** Every job declares what it needs, through its kind or its options. It starts when all of this holds: its RAM fits above a floor of memory that is kept free (10 GiB by default), its threads fit the CPU budget, its kind's slot is free (one big test suite at a time, for example) and, for a GPU job, at most two run and its VRAM plus 500 MiB of headroom fits beside the other jobs and whatever the desktop holds. A GPU job's VRAM counts as the larger of what it declared and what `nvidia-smi` measures. A job that declared no GPU and is found holding 64 MiB or more counts as a GPU job from then on, and is flagged on the page.

**Why a job waits.** The reason, with its numbers, is printed in the terminal and listed on the page:

![The page's "Waiting for room" tab: one job waits for VRAM, one for the test-suite slot, one for CPU threads, each with the numbers](docs/screenshots/waiting.png)

**Whose turn it is.** The GPU queue serves the project that has had the least GPU time for its weight, then the agent with the least within that project. The `run` line goes round the projects in the same way, so a project that queues fifty builds cannot push another project's one test run behind them. You set a project's weight and tier (background, normal, front) or put it on hold from the page or with `controlroom project`:

![The GPU queue: five jobs from three projects in turn order, a front-tier project's evals first, each with its estimate and expected start](docs/screenshots/fairness.png)

**When memory runs short.** Each job runs in its own cgroup under kernel limits, so a job that outgrows its limit is stopped alone; a guard does it at 97 % of the limit, before the kernel has to. The guard also checks the machine's available memory every second. Below 8 GiB it freezes `run` jobs. Below 6 GiB it stops jobs in a fixed order: lowest priority first, `run` jobs before queued ones, then the one furthest past what it declared, then the newest. It never stops a queued job that cannot resume; you get an alert instead. **Make room** on the page does this on request, for when you want the machine yourself: it pauses the queue, admits nothing new, freezes what runs, and stops jobs, largest first, until 16 GiB are available.

**After a reboot.** Nothing starts at boot. The queue is on disk: `controlroom resume` shows what the reboot interrupted and what was still queued, asks once, and puts it back in line. A `--resumable` job is run again with `--resume` added to its command and continues from its own checkpoint; any other starts over. `run` jobs end with whoever started them.

## Limits

- **It is cooperative.** Only jobs started through `controlroom` are limited. An agent that was never told about it, or ignores it, can still take the machine down. What such programs use is at least seen: their memory and VRAM count when a job asks for room.
- **VRAM is counted, not fenced.** The kernel has no VRAM limit to set. A job that takes more than it declared is counted at what it holds and flagged; nothing stops it from taking it.
- **One machine, one NVIDIA GPU.** Only the first GPU that `nvidia-smi` reports is read. On a machine without one, set `"gpu": {"adapter": "none"}` in the config: `run` works, GPU jobs are refused.
- **A desktop session.** Jobs get their limits from your systemd user manager, so `run` refuses to start from a plain SSH or tty login or from cron. Start it from a desktop terminal or a user unit (`systemd-run --user`).
- **Not a security boundary.** The page listens on 127.0.0.1 only and its controls need a token, which keeps other sites and browser tabs out. Any program running as you can still read the state and run the commands.
- **The defaults fit one machine.** They assume 64 GiB of RAM, 24 threads and a 10 GiB GPU. Change them under **Machine settings** on the page, or in the config.
- **Not a cluster scheduler.** If you have a cluster, use one.

## Configure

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
