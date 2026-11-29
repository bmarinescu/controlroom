# The remote lane: what the core keeps, and what a worker must do

controlroom's queue has two pools of GPUs: this machine's (`local`) and external or rented GPU
hosts (`remote`). The core manages lanes, card state and per-pool fairness; it does not know how a
remote host is rented, reached, synced or paid for. A project or machine that uses remote GPUs
supplies its own worker behind the interface below. Without a remote worker running, cards placed
in a remote lane will stay waiting indefinitely.

## What the core keeps

- A card's `lane`: none or `local` (this machine's GPU may run it), `remote` (any remote host),
  `remote:<tag>` (a host matching that name or GPU tag, e.g. `remote:a100`). `submit --lane` and
  `lane ID LANE|none` set it; the page shows it as a tag on the card (its API has a `lane` action
  for none, `local` and `remote`). `queue.runs_here(card)` says whether this machine's dispatcher
  may run it.
- A card's `host`: set by a worker while a remote host runs it. `queue.pool(card)` is `remote`
  while `host` is set, else `local`.
- Two pools, each with its own fairness usages in `fair.json`, so minutes on remote hosts never
  count against a project's share of this machine's GPU.
- The hold hook: `config.remote.hold_hook`, `"package.module:function"`, imported after
  `config.remote.pythonpath` is appended to `sys.path`, called at every pick as
  `f(paths, card, all_cards) -> str | None`: by the dispatcher under the queue's lock, and without
  it by `wait`, the snapshot and the page, so it must be quick and write nothing. What it returns,
  unless `None`, holds that local card and is shown as its reason (for example, keeping a local job
  from reading a run directory whose outputs are still syncing back from a remote host). A hook
  that does not import, or raises, holds **every** local card with the trouble as the reason, and
  the dispatcher goes on: failing open could start a job on half-synced inputs.
- The snapshot: `snap["pools"]["remote"]`, rows' `lane` and `host`; the page shows a remote card
  as running `"on <host>"` and estimates no start time for cards waiting for a remote host.

## What a worker calls (`from controlroom import queue as G`)

All state changes happen under `with G.locked(p):`, on cards read with `G.read_card` / `G.cards`
and written with `G.update` (never a direct file write of its own).

| the worker's step | calls |
|---|---|
| find the state | `p = G.default_paths()` (a `config.Paths`: `p.queue`, `p.logs`, `p.notes`, ...) |
| which card next | `G.waiting_order(p, G.cards(p))`, filtered by `G.pool(card) == "remote"` and its own tag match; order by `-G.eff_prio(card, projects.read(p))` |
| take a card | `G.update(p, id, state="running", host=<name>, started=<time>, ...)`, then `G._fair_started(p, card)` under the lock, once the card is `running` with its host set |
| progress on the page | the card's `progress_file`/`total_steps` as for a local card: `G.progress(card)`, `G.last_line(card)` |
| the card ends | `G.update(...)` to its final state, then `G._fair_stopped(p, card, ended)` under the lock, with `card["started"]` still set |
| give a card back unstarted | `G.update(...)` back to `waiting`; neither fairness call |
| requeue after a lost host | `G.requeue(p, id)` (it brings fairness up to date itself), then `G.ensure_dispatcher(p)` if the card may run here |
| housekeeping | `G.clean(p)`, `G.alive`, `G.proc_start`, `G.boot_id`, `G.poll_s`, `G.Stop`, `G.STOP_SIGNALS`, `G._raise`, `G.KILL_GRACE_S`, `G.WRAPPER_TAG`, `G.write_json`, `G.write_atomic`, `G.slug` |
| start a long-lived unit | `adapters.spawn_unit(adapters.unit("remote"), argv, log, cwd)` and `adapters.unit_env()` |

Note on fairness timing: between a worker taking a card and the remote launch completing, an
uncharged card slightly lowers a newcomer project's starting usage in the remote pool. Charging at
take time (calling `_fair_started` there) closes that gap; a card given back unstarted then needs
`_fair_stopped(p, card, card["started"])` to refund it.

## Configuring and testing a remote worker

1. Put controlroom's `src/` on `sys.path` (or install it in the worker's environment) and import
   `controlroom.queue`, `controlroom.projects` and `controlroom.adapters`.
2. If local jobs must wait on remote syncs or other external checks, configure the hold hook in
   `~/.config/controlroom/config.json`:
   ```json
   {
     "remote": {
       "pythonpath": ["~/Projects/birdsong/src"],
       "hold_hook": "birdsong.cloud:local_hold"
     }
   }
   ```
   `controlroom status` reports any import or runtime error from the hook as the reason local cards
   wait, so verify it before sending the first remote card.
3. Run worker tests against a scratch controlroom state by setting `CONTROLROOM_STATE` to a
   temporary directory.
