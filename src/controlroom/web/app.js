// The control room's page (docs/DESIGN.md, section 10). Vanilla JS, no build step, no external
// request. It polls GET /api/state while it is visible and draws each panel again only when that
// panel's markup changed. Every control is a POST with the token in X-CR-Token; the token lives in
// this origin's localStorage and never in a cookie or (after the first moment) the address bar.
// The page is served with Content-Security-Policy: default-src 'self', so markup carries no inline
// style: sizes ride on data-g / data-l attributes and are applied through the CSSOM (geometry()).
'use strict';

(() => {
const API = 1;
const POLL_MS = 5000;
const TOKEN_KEY = 'cr-token';
const REFUSED_KEY = 'cr-token-refused';
const THEME_KEY = 'cr-theme';
const SURE_MS = 4000;
const $ = (id) => document.getElementById(id);

const S = {
  data: null, error: null, heard: 0, token: null, unlocked: false, lockWhy: 'checking the key…',
  checkedFor: null, filter: null, tab: 'queue', logs: {}, sure: null, sureTimer: null,
  moreHistory: false, moreAlerts: false, cache: {}, colors: {}, theme: 'auto', kept: true,
};

// --- small things ---------------------------------------------------------------------------

const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => (
  { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const now = () => (S.data ? S.data.time + (Date.now() - S.heard) / 1000 : Date.now() / 1000);
const two = (n) => String(n).padStart(2, '0');
const nf = new Intl.NumberFormat('en-US');
const num = (n) => nf.format(Math.round(n));

function gib(mib) {
  const g = mib / 1024;
  return g >= 100 ? g.toFixed(0) : g.toFixed(1);
}
function size(gibs) {
  return gibs >= 1024 ? `${(gibs / 1024).toFixed(1)} TiB` : `${Math.round(gibs)} GiB`;
}
function clock(t) {
  const d = new Date(t * 1000);
  const hm = `${two(d.getHours())}:${two(d.getMinutes())}`;
  const today = new Date(now() * 1000);
  if (d.toDateString() === today.toDateString()) return hm;
  return `${d.toLocaleDateString('en-GB', { day: 'numeric', month: 'short' })} ${hm}`;
}
function span(s) {
  s = Math.max(0, s);
  if (s < 60) return `${Math.round(s)} s`;
  const m = Math.round(s / 60);
  if (m < 60) return `${m} min`;
  const h = Math.floor(m / 60);
  if (h < 48) return m % 60 ? `${h} h ${two(m % 60)} min` : `${h} h`;
  return `${Math.floor(h / 24)} d ${h % 24} h`;
}
const ago = (t) => (now() - t < 45 ? 'just now' : `${span(now() - t)} ago`);
const mins = (m) => span(m * 60);

const ICON = {
  pause: '<path d="M4.5 3h2.4v10H4.5zM9.1 3h2.4v10H9.1z"/>',
  play: '<path d="M4.5 2.8v10.4L13 8z"/>',
  check: '<path d="M6.4 11.6 3 8.2l1.3-1.3 2.1 2.1 5.3-5.3L13 5z"/>',
  x: '<path d="m4.2 3 3.8 3.8L11.8 3 13 4.2 9.2 8l3.8 3.8-1.2 1.2L8 9.2 4.2 13 3 11.8 6.8 8 3 4.2z"/>',
  alert: '<path d="M8 1.8 15 14H1zm-.8 4.4v3.9h1.6V6.2zm0 5v1.6h1.6v-1.6z"/>',
  info: '<path d="M8 1.5a6.5 6.5 0 1 0 0 13 6.5 6.5 0 0 0 0-13zm-.8 3h1.6v1.6H7.2zm0 2.8h1.6v4.2H7.2z"/>',
  snow: '<path d="M7.3 1.5h1.4v3.1l2-1.2.7 1.2L8.7 6.2v1.1l1-.6 2.7-1.5.7 1.2-2 1.2 2 1.1-.7 1.2L9.7 8.7l-1-.6v1.2l2.7 1.5-.7 1.2-2-1.1v3.1H7.3v-3.1l-2 1.1-.7-1.2 2.7-1.5V8.1l-1 .6-2.7 1.5-.7-1.2 2-1.1-2-1.2.7-1.2 2.7 1.5 1 .6V6.2L4.6 4.6l.7-1.2 2 1.2z"/>',
  clock: '<path d="M8 1.5a6.5 6.5 0 1 0 0 13 6.5 6.5 0 0 0 0-13zm-.7 2.7h1.4v3.5l2.6 1.5-.7 1.2-3.3-1.9z"/>',
  lock: '<path d="M8 1.5a3.2 3.2 0 0 0-3.2 3.2v1.8H3.5v8h9v-8h-1.3V4.7A3.2 3.2 0 0 0 8 1.5zm-1.7 3.2a1.7 1.7 0 0 1 3.4 0v1.8H6.3z"/>',
  unlock: '<path d="M8 1.5a3.2 3.2 0 0 0-3.2 3.2h1.5a1.7 1.7 0 0 1 3.4 0v1.8H3.5v8h9v-8h-1.3V4.7A3.2 3.2 0 0 0 8 1.5z"/>',
  hand: '<path d="M4 2.5h2.2v11H4zM9.8 2.5H12v11H9.8z" opacity=".55"/><path d="M2 7.2h12v1.6H2z"/>',
  stack: '<path d="M2 3.2h12v2.2H2zm0 3.7h12v2.2H2zm0 3.7h12v2.2H2z"/>',
  sun: '<path d="M8 4.6a3.4 3.4 0 1 0 0 6.8 3.4 3.4 0 0 0 0-6.8zM7.3 1h1.4v2.2H7.3zm0 11.8h1.4V15H7.3zM1 7.3h2.2v1.4H1zm11.8 0H15v1.4h-2.2zM3 2 4.6 3.6l-1 1L2 3zm9.4 9.4 1.6 1.6-1 1-1.6-1.6zM13 2l1 1-1.6 1.6-1-1zM3.6 11.4l1 1L3 14l-1-1z"/>',
  moon: '<path d="M9.6 1.6A6.5 6.5 0 1 0 14.4 9 5.2 5.2 0 0 1 9.6 1.6z"/>',
  auto: '<path d="M8 1.5a6.5 6.5 0 1 0 0 13 6.5 6.5 0 0 0 0-13zm0 1.6v9.8a4.9 4.9 0 0 1 0-9.8z"/>',
  user: '<path d="M8 2a3 3 0 1 0 0 6 3 3 0 0 0 0-6zM2.5 14c.3-3 2.6-4.6 5.5-4.6s5.200 1.6 5.500 4.6z"/>',
  dash: '<path d="M3 7.200h10v1.600H3z"/>',
};
const icon = (name) => `<svg class="ic" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true">${ICON[name]}</svg>`;

const cls = (project) => `c${S.colors[project] ?? 0}`;
const dot = (project) => `<i class="dot ${cls(project)}"></i>`;
function who(project, agent) {
  const a = agent ? `<span class="agent">/ ${esc(agent)}</span>` : '';
  return `<span class="who">${dot(project)}<span>${esc(project || '–')}</span>${a}</span>`;
}
const mine = (row) => !S.filter || row.project === S.filter;
const shortId = (id) => id.split('-')[0];

const STATE_PILL = {
  running: ['good', 'play', 'running'], starting: ['', 'clock', 'starting'],
  'over need': ['warn', 'alert', 'over its need'], throttled: ['serious', 'alert', 'throttled'],
  frozen: ['', 'snow', 'frozen'], stopping: ['', 'clock', 'stopping'],
  'no limits': ['warn', 'alert', 'no limits'], reserved: ['', 'clock', 'reserved'],
};
const OUTCOME_PILL = {
  done: ['good', 'check', 'done'], failed: ['crit', 'x', 'failed'],
  cancelled: ['', 'dash', 'cancelled'], interrupted: ['warn', 'pause', 'interrupted'],
  limit: ['serious', 'alert', 'hit its limit'], oom: ['crit', 'x', 'killed at its limit'],
  shed: ['serious', 'alert', 'shed for memory'], stopped: ['', 'dash', 'stopped'],
  ended: ['', 'dash', 'ended'],
};
function pill(table, key) {
  const [tone, ic, word] = table[key] || ['', 'info', key];
  return `<span class="pill ${tone}">${icon(ic)}${esc(word)}</span>`;
}

// A control's button. Locked: off, with why. danger: the first click arms it, the second sends.
function btn(label, act, args, opt = {}) {
  const key = `${act}:${JSON.stringify(args || {})}`;
  const armed = opt.danger && S.sure === key;
  const off = !S.unlocked || opt.off;
  const title = !S.unlocked ? `locked: ${S.lockWhy}` : (opt.off || opt.title || '');
  const c = ['btn', opt.small === false ? '' : 'sm', opt.ghost ? 'ghost' : '',
    opt.primary ? 'primary' : '', opt.danger ? 'danger' : '', armed ? 'sure' : ''].join(' ');
  const aria = opt.aria ? ` aria-label="${esc(opt.aria)}"` : '';
  return `<button type="button" class="${c}" data-act="${esc(act)}" data-args="${esc(JSON.stringify(args || {}))}"`
    + `${opt.danger ? ' data-danger="1"' : ''}${off ? ' disabled' : ''}${aria} title="${esc(title)}">`
    + `${armed ? 'Sure?' : label}</button>`;
}

// --- panels ---------------------------------------------------------------------------------

function chips(d) {
  const all = `<button class="chip" type="button" data-filter="" aria-pressed="${!S.filter}">All projects</button>`;
  return all + d.projects.map((p) => {
    const n = p.running + p.waiting;
    const held = p.hold ? `<span class="held" title="on hold">${icon('hand')}</span>` : '';
    return `<button class="chip" type="button" data-filter="${esc(p.name)}" aria-pressed="${S.filter === p.name}"`
      + ` title="${p.running} running, ${p.waiting} waiting">${dot(p.name)}${esc(p.name)}`
      + `${n ? `<span class="n">${p.running}·${p.waiting}</span>` : ''}${held}</button>`;
  }).join('');
}

function banners(d) {
  const out = [];
  if (d.error) {
    out.push(`<div class="banner crit"><span class="what">${icon('alert')}The page's server could not build its state</span>`
      + `<span class="more">What is shown is the last good state.</span><pre class="mono">${esc(d.error)}</pre></div>`);
  }
  if (d.queue.trouble) {
    out.push(`<div class="banner crit"><span class="what">${icon('alert')}The queue starts nothing: its configuration is broken</span>`
      + `<span class="more">Fix the file and it goes on by itself.</span><pre class="mono">${esc(d.queue.trouble)}</pre></div>`);
  }
  if (!S.unlocked) {
    out.push(`<div class="banner quiet"><span class="what">${icon('lock')}Controls are locked in this browser</span>`
      + `<span class="more">${esc(S.lockWhy)}. Run <code>controlroom page --open</code> once to unlock it.</span></div>`);
  }
  const pz = d.pause;
  if (pz.on) {
    const mode = { now: 'its job was interrupted', after_job: 'after the current job' }[pz.mode] || 'by hand';
    const note = pz.note ? ` <q>${esc(pz.note)}</q>` : '';
    let more = `by ${esc(pz.by || 'a file written by hand')}, ${mode}, since ${clock(pz.since)}.${note}`;
    if (pz.interrupted) {
      const st = { interrupted: 'resumes on Resume', waiting: 'is requeued already' }[pz.interrupted.state]
        || 'is still being interrupted';
      more += ` Job ${esc(shortId(pz.interrupted.id))} ${st}.`;
    }
    if (pz.running) more += ` Job ${esc(shortId(pz.running))} runs to its end.`;
    if (pz.stale) more += ' It is left from before the last reboot.';
    const acts = [btn(`${icon('play')}Resume the queue`, 'unpause', {}, { small: false, primary: true, off: pz.resume_refused })];
    if (pz.mode === 'after_job' && pz.running) {
      acts.push(btn('Interrupt it now', 'pause', { now: true }, { small: false, danger: true, off: pz.interrupt_refused }));
    }
    out.push(`<div class="banner warn"><span class="what">${icon('pause')}The GPU queue is paused</span>`
      + `<span class="more">${more}</span><span class="acts">${acts.join('')}</span></div>`);
  }
  if (d.room.on) {
    const steps = d.room.steps.length ? ` ${esc(d.room.steps.join('; '))}.` : '';
    out.push(`<div class="banner warn"><span class="what">${icon('user')}Room is made for you</span>`
      + `<span class="more">since ${clock(d.room.since)}; it gives the machine back by ${clock(d.room.until)}.${steps}</span>`
      + `<span class="acts">${btn('Give it back', 'room', { on: false }, { small: false, primary: true })}</span></div>`);
  }
  if (d.alert_error) {
    out.push(`<div class="banner quiet"><span class="what">${icon('alert')}An alert could not be delivered</span>`
      + `<span class="more">${esc(d.alert_error)}</span></div>`);
  }
  return out.join('');
}

function seg(value, c, tip, extra = '') {
  if (!(value > 0)) return '';
  const dim = S.filter && extra !== 'free' && !c.endsWith(cls(S.filter)) ? ' dim' : '';
  return `<i class="seg ${c}${dim}" data-g="${value}" data-tip="${esc(tip)}"></i>`;
}
const freeSeg = (value) => (value > 0 ? `<i data-g="${value}"></i>` : '');
function byProject(d, table, unit, total) {
  return d.projects.filter((p) => table[p.name] > 0).map((p) => seg(table[p.name], cls(p.name),
    `<b>${esc(p.name)}</b> ${unit(table[p.name])} · ${Math.round(100 * table[p.name] / total)}%`)).join('');
}
const sum = (table) => Object.values(table).reduce((a, b) => a + b, 0);

function machine(d) {
  const m = d.machine;
  const g = m.gpu;
  const tiles = [];
  if (g.error) {
    tiles.push(`<div class="tile"><div class="label"><span>GPU</span></div><div class="value">–</div>`
      + `<div class="sub"><span class="pill crit">${icon('alert')}unreadable</span></div><div class="sub" title="${esc(g.error)}">${esc(g.error)}</div></div>`);
    tiles.push(`<div class="tile"><div class="label"><span>VRAM</span></div><div class="value">–</div>`
      + '<div class="sub">GPU jobs wait until it reads again</div></div>');
  } else {
    const hot = g.temp_c >= 85 ? 'crit' : g.temp_c >= 78 ? 'warn' : '';
    const temp = hot ? `<span class="pill ${hot}">${icon('alert')}${Math.round(g.temp_c)} °C</span>` : `<b>${Math.round(g.temp_c)} °C</b>`;
    tiles.push(`<div class="tile"><div class="label"><span>GPU</span><em title="${esc(g.name)}">${esc(g.name.replace(/^NVIDIA (GeForce )?/, ''))}</em></div>`
      + `<div class="value num">${Math.round(g.util)}<small>% busy</small></div>`
      + `<div class="bar" role="img" aria-label="GPU ${Math.round(g.util)}% busy">${seg(g.util, 'sev-ok', `<b>GPU</b> ${Math.round(g.util)}% busy`)}${freeSeg(100 - g.util)}</div>`
      + `<div class="sub">${temp} · <b>${Math.round(g.power_w)} W</b>${g.power_limit_w ? ` of ${Math.round(g.power_limit_w)}` : ''}</div></div>`);
    const used = sum(g.by_project);
    const heldOnly = Math.max(0, g.vram_held - used);
    const free = Math.max(0, g.vram_total - g.vram_other - used - heldOnly);
    const gpuJobs = d.running.filter((j) => j.gpu || (j.vram && j.vram.used)).length;
    tiles.push(`<div class="tile"><div class="label"><span>VRAM</span><em title="At most ${g.max_jobs} GPU jobs run at once">${gpuJobs} GPU job${gpuJobs === 1 ? '' : 's'}</em></div>`
      + `<div class="value num">${gib(g.vram_used)}<small>of ${gib(g.vram_total)} GiB used</small></div>`
      + `<div class="bar" role="img" aria-label="VRAM: ${gib(g.vram_used)} of ${gib(g.vram_total)} GiB used, ${gib(free)} GiB free after what jobs hold">`
      + byProject(d, g.by_project, (v) => `${num(v)} MiB`, g.vram_total)
      + seg(heldOnly, 'held', `<b>Held by jobs, not used yet</b> ${num(heldOnly)} MiB: declared, so nobody else gets it`)
      + seg(g.vram_other, 'other', `<b>Other programs</b> ${num(g.vram_other)} MiB: the desktop, browsers, games`)
      + `${freeSeg(free)}</div>`
      + `<div class="sub"><b>${gib(free)} GiB</b> free after holds · ${gib(g.vram_other)} other</div></div>`);
  }
  const r = m.ram;
  const jobs = sum(r.by_project);
  const rest = Math.max(0, r.total - r.available - jobs);
  const promised = Math.min(r.promised, r.available);
  const low = r.available < r.hard ? 'crit' : r.available < r.floor ? 'warn' : '';
  const lowPill = low ? `<span class="pill ${low}">${icon('alert')}${low === 'crit' ? 'under the hard line' : 'under the floor'}</span> · ` : '';
  const roomBtn = d.room.on ? '' : btn('Make room', 'room', { on: true }, { danger: true, title: 'Freeze the jobs and pause the GPU so the machine is yours' });
  tiles.push(`<div class="tile"><div class="label"><span>Memory</span>${roomBtn}</div>`
    + `<div class="value num">${gib(r.available)}<small>of ${gib(r.total)} GiB available</small></div>`
    + `<div class="bar" role="img" aria-label="Memory: ${gib(r.available)} of ${gib(r.total)} GiB available, jobs hold ${gib(jobs)}">`
    + byProject(d, r.by_project, (v) => `${gib(v)} GiB`, r.total)
    + seg(rest, 'other', `<b>The rest of the machine</b> ${gib(rest)} GiB: desktop, browsers, agents' shells`)
    + seg(promised, 'promised', `<b>Promised</b> ${gib(promised)} GiB: declared by running jobs, not taken yet`)
    + freeSeg(r.available - promised)
    + `<i class="mark" data-l="${100 * (1 - r.floor / r.total)}" data-tip="${esc(`<b>Floor</b> ${gib(r.floor)} GiB: no job is admitted below it`)}"></i>`
    + `<i class="mark hard" data-l="${100 * (1 - r.hard / r.total)}" data-tip="${esc(`<b>Hard line</b> ${gib(r.hard)} GiB: below it the guard stops jobs`)}"></i></div>`
    + `<div class="sub">${lowPill}jobs <b>${gib(jobs)}</b> · promised <b>${gib(r.promised)}</b> · floor ${gib(r.floor)}</div></div>`);
  const sw = m.swap;
  const swFrac = sw.total ? sw.used / sw.total : 0;
  tiles.push(`<div class="tile"><div class="label"><span>Swap</span></div>`
    + `<div class="value num">${gib(sw.used)}<small>of ${gib(sw.total)} GiB used</small></div>`
    + `<div class="bar" role="img" aria-label="Swap ${Math.round(100 * swFrac)}% used">${seg(sw.used, swFrac > 0.6 ? 'sev-crit' : swFrac > 0.25 ? 'sev-warn' : 'sev-ok', `<b>Swap</b> ${gib(sw.used)} GiB used`)}${freeSeg(sw.total - sw.used)}</div>`
    + `<div class="sub">${Math.round(100 * swFrac)}% used</div></div>`);
  const c = m.cpu;
  const cpuJobs = sum(c.by_project);
  const busy = c.busy === null ? null : Math.max(c.busy, cpuJobs);
  const over = c.promised > c.budget;
  tiles.push(`<div class="tile"><div class="label"><span>CPU</span><em>${c.threads} threads</em></div>`
    + `<div class="value num">${busy === null ? '–' : busy.toFixed(1)}<small>threads busy</small></div>`
    + `<div class="bar" role="img" aria-label="CPU: ${busy === null ? 'not measured yet' : `${busy.toFixed(1)} of ${c.threads} threads busy`}">`
    + byProject(d, c.by_project, (v) => `${v.toFixed(1)} threads`, c.threads)
    + (busy === null ? '' : seg(busy - cpuJobs, 'other', `<b>The rest of the machine</b> ${(busy - cpuJobs).toFixed(1)} threads`))
    + `${freeSeg(c.threads - (busy ?? cpuJobs))}</div>`
    + `<div class="sub">load <b>${c.load.toFixed(1)}</b> · ${over ? `<span class="st">${icon('alert')}</span>` : ''}<b>${c.promised}</b> of ${c.budget} promised</div></div>`);
  const k = m.disk[0];
  const usedFrac = 1 - k.free_gib / k.total_gib;
  const sev = usedFrac >= 0.95 ? 'crit' : usedFrac >= 0.9 ? 'warn' : '';
  const more = m.disk.slice(1).map((x) => `${esc(x.mount)} ${size(x.free_gib)} free`).join(' · ');
  tiles.push(`<div class="tile"><div class="label"><span>Disk</span><em>${esc(k.mount)}</em></div>`
    + `<div class="value num">${Math.round(k.free_gib)}<small>GiB free of ${size(k.total_gib)}</small></div>`
    + `<div class="bar" role="img" aria-label="Disk ${Math.round(100 * usedFrac)}% full">${seg(usedFrac, sev ? `sev-${sev}` : 'sev-ok', `<b>${esc(k.mount)}</b> ${Math.round(100 * usedFrac)}% full`)}${freeSeg(1 - usedFrac)}</div>`
    + `<div class="sub">${sev ? `<span class="pill ${sev}">${icon('alert')}${Math.round(100 * usedFrac)}% full</span>` : `${Math.round(100 * usedFrac)}% full`}${more ? ` · ${more}` : ''}</div></div>`);
  return tiles.join('');
}

// One resource of a job: its use against what it declared, as a thin bar and the two numbers.
function meter(label, used, of, unit, frac, warn) {
  if (used === null) return `<span class="meter"><span class="k">${label}</span><span></span><span class="v"><small>– of ${of} ${unit}</small></span></span>`;
  const f = Math.max(0, Math.min(1, frac));
  return `<span class="meter"><span class="k">${label}</span>`
    + `<span class="bar thin"><i class="seg ${warn ? 'sev-warn' : 'sev-ok'}" data-g="${f}"></i><i data-g="${1 - f}"></i></span>`
    + `<span class="v">${used}<small>/${of} ${unit}</small></span></span>`;
}

function jobCard(j) {
  const p = j.progress;
  let prog = '';
  if (p && p.frac !== null) {
    const bits = [];
    if (p.step !== null && p.total) bits.push(`${num(p.step)} / ${num(p.total)}`);
    if (p.rate) bits.push(`${p.rate >= 10 ? p.rate.toFixed(0) : p.rate.toFixed(1)}/s`);
    if (p.eta_s !== null) bits.push(`${p.source === 'estimate' ? 'est. ' : ''}~${clock(now() + p.eta_s)}, ${span(p.eta_s)} left`);
    prog = `<div class="prog"><span class="bar ${cls(j.project)}"><i class="seg ${cls(j.project)}" data-g="${p.frac}"></i><i data-g="${1 - p.frac}"></i></span>`
      + `<span class="pct">${Math.round(100 * p.frac)}%</span><span class="eta" title="${p.source === 'estimate' ? 'From its elapsed time against its estimate' : 'From its progress file'}">${bits.join(' · ')}</span></div>`;
  }
  const m = [];
  if (j.ram.need) {
    const u = j.ram.used;
    m.push(meter('RAM', u === null ? null : gib(u), gib(j.ram.need), 'GiB', u === null ? 0 : u / j.ram.need, u > j.ram.need));
  } else if (j.ram.used !== null) {
    m.push(`<span class="meter"><span class="k">RAM</span><span></span><span class="v">${gib(j.ram.used)}<small> GiB, no limit</small></span></span>`);
  }
  if (j.vram) {
    const u = j.vram.used || 0;
    const over = j.vram.undeclared || u > j.vram.declared;
    m.push(meter('VRAM', gib(u), gib(j.vram.declared), 'GiB', j.vram.declared ? u / j.vram.declared : 1, over));
  }
  if (j.cpu.used !== null && j.cpu.cpus) {
    m.push(meter('CPU', j.cpu.used.toFixed(1), j.cpu.cpus, 'thr', j.cpu.used / j.cpu.cpus, false));
  }
  const tags = [`<span class="tag">${esc(j.kind)}</span>`];
  if (j.host) tags.push(`<span class="tag">on ${esc(j.host)}</span>`);
  const flag = j.vram && j.vram.undeclared ? `<span class="pill warn" title="It declared no GPU but holds VRAM">${icon('alert')}undeclared VRAM</span>` : '';
  const acts = [];
  const open = j.card && S.logs[j.card];
  if (j.card) acts.push(`<button type="button" class="btn sm" data-log="${esc(j.card)}" aria-expanded="${!!open}">${open ? 'Hide log' : 'Log'}</button>`);
  if (j.lease && j.type !== 'game') {
    acts.push(btn('Limits…', 'dlg-limit', { lease: j.lease }));
    acts.push(j.state === 'frozen' ? btn('Thaw', 'thaw', { lease: j.lease }) : btn('Freeze', 'freeze', { lease: j.lease }));
    acts.push(btn(j.card ? 'Interrupt' : 'Stop', 'stop', { lease: j.lease, confirm: j.lease }, { danger: true, title: j.card ? 'Stop it, leaving it interrupted: a requeue reruns it' : 'SIGTERM, then SIGKILL after 5 s' }));
  }
  if (j.card) acts.push(btn('Kill', 'kill', { id: j.card, confirm: j.card }, { danger: true, title: 'Cancel it: SIGTERM to its group, SIGKILL after 30 s' }));
  const line = j.last_line ? `<span class="lastline" title="${esc(j.last_line)}">› ${esc(j.last_line)}</span>`
    : j.note ? `<span class="lastline note">${esc(j.note)}</span>` : '<span class="lastline"></span>';
  const frozen = j.frozen_by ? ` title="frozen by ${esc(j.frozen_by)}"` : '';
  const log = open ? `<pre class="log" data-logbox="${esc(j.card)}">${esc(S.logs[j.card].text)}</pre>` : '';
  return `<article class="job ${cls(j.project)}"><div class="l1"><span class="title" title="${esc(j.id)}">${esc(j.name)}</span>`
    + `<span class="right">${flag}<span${frozen}>${pill(STATE_PILL, j.state)}</span></span></div>`
    + `<div class="l2">${who(j.project, j.agent)}${tags.join('')}<span>${esc(shortId(j.id))} · started ${clock(j.started)} · ${span(now() - j.started)}</span></div>${prog}`
    + `<div class="meters">${m.join('')}</div>`
    + `<div class="l4">${line}<span class="acts">${acts.join('')}</span></div>${log}</article>`;
}

function running(d) {
  const rows = d.running.filter(mine).sort((a, b) => (b.gpu - a.gpu) || (b.started - a.started));
  const body = rows.length ? `<div class="jobs">${rows.map(jobCard).join('')}</div>`
    : `<p class="empty">Nothing runs${S.filter ? ` for ${esc(S.filter)}` : ''}.</p>`;
  const gpu = rows.filter((j) => j.gpu).length;
  return `<header><h2>Running now</h2><span class="count">${rows.length}</span>`
    + `<span class="sub">${gpu} on the GPU · ${rows.length - gpu} on CPU</span></header><div class="body">${body}</div>`;
}

function cardFlags(c) {
  const f = [];
  if (c.bumped) f.push('<span class="tag" title="Bumped to the front of its class">bumped</span>');
  if (c.prio === 2 && !c.bumped) f.push('<span class="tag">high</span>');
  if (c.prio === 0) f.push('<span class="tag">low</span>');
  if (c.eff_prio > c.prio) f.push('<span class="tag" title="Its project is in front">front</span>');
  if (c.eff_prio < c.prio) f.push('<span class="tag" title="Its project is in the background">background</span>');
  if (c.lane) f.push(`<span class="tag">${esc(c.lane)}</span>`);
  if (!c.resumable) f.push('<span class="tag" title="It restarts from scratch if it is interrupted">no resume</span>');
  return f.length ? `<span class="flags">${f.join('')}</span>` : '';
}
const nameCell = (c, small) => `<td class="name"><span class="t tagged" title="${esc(c.id)}"><span class="n">${esc(c.name)}</span>${cardFlags(c)}</span>`
  + `<small>${small}</small></td>`;

function queueTab(d) {
  const q = d.queue;
  const rows = q.waiting.filter(mine);
  if (!rows.length) return '<div class="body"><p class="empty">No job waits for the GPU.</p></div>';
  const body = rows.map((c) => {
    const first = c.id === q.next;
    const starts = c.starts_at ? `${clock(c.starts_at)}<small>in ${span(c.starts_at - now())}</small>` : '<small>–</small>';
    return `<tr class="${first ? 'first' : ''}"><td class="pos num">${c.pos}</td>`
      + nameCell(c, `${esc(shortId(c.id))} · queued ${ago(c.queued)}${c.why && !first ? ` · ${esc(c.why)}` : ''}`)
      + `<td class="whoc">${who(c.project, c.agent)}</td><td class="r num hide-sm">${mins(c.est_min)}</td><td class="when">${starts}</td>`
      + `<td class="acts-cell"><span class="acts">${btn('Bump', 'bump', { id: c.id }, { off: c.bumped ? 'bumped already' : '' })}`
      + `${btn('Hold', 'hold', { id: c.id })}${btn('Cancel', 'cancel', { id: c.id }, { danger: true })}</span></td></tr>`;
  }).join('');
  const head = q.waiting.find((c) => c.id === q.next);
  const why = q.holding || (head && head.why);
  const strip = head && why ? `<div class="strip">${icon('clock')}<span><b>${esc(head.name)}</b> is next and waits: ${esc(why)}</span></div>` : '';
  return `${strip}<div class="tablewrap"><table class="t-queue"><thead><tr><th>#</th><th>Job</th><th>Project / agent</th><th class="r hide-sm">Estimate</th><th>Starts</th><th></th></tr></thead><tbody>${body}</tbody></table></div>`;
}
function lineTab(d) {
  const rows = d.line.filter(mine);
  if (!rows.length) return '<div class="body"><p class="empty">Nothing waits for room.</p></div>';
  const body = rows.map((w) => {
    const needs = [`${gib(w.ram_mib)} GiB`, `${w.cpus} thr`];
    if (w.vram_mib) needs.push(`${gib(w.vram_mib)} GiB VRAM`);
    return `<tr><td class="name"><span class="t" title="${esc(w.id)}">${esc(w.name)}</span><small>${esc(w.kind)} · ${needs.join(' · ')} · waiting ${span(now() - w.requested)}</small></td>`
      + `<td class="whoc">${who(w.project, w.agent)}</td><td class="why">${esc(w.why)}</td>`
      + `<td class="acts-cell">${btn('End', 'stop', { lease: w.id, confirm: w.id }, { danger: true, title: 'Take it out of the line' })}</td></tr>`;
  }).join('');
  return `<div class="tablewrap"><table class="t-stack"><thead><tr><th>Job</th><th>Project / agent</th><th>Waits for</th><th></th></tr></thead><tbody>${body}</tbody></table></div>`;
}
function heldTab(d) {
  const rows = d.queue.held.filter(mine);
  if (!rows.length) return '<div class="body"><p class="empty">No job is on hold.</p></div>';
  const body = rows.map((c) => {
    const by = { hold: 'on hold', reboot: 'held since the reboot' }[c.held_by];
    const release = btn('Release', 'release', { id: c.id });
    return `<tr>${nameCell(c, `${esc(shortId(c.id))} · ${mins(c.est_min)} · queued ${ago(c.queued)}`)}<td class="whoc">${who(c.project, c.agent)}</td>`
      + `<td class="why"><span class="pill">${icon('hand')}${by}</span> ${esc(c.note || '')}</td>`
      + `<td class="acts-cell"><span class="acts">${release}${btn('Cancel', 'cancel', { id: c.id }, { danger: true })}</span></td></tr>`;
  }).join('');
  return `<div class="tablewrap"><table class="t-stack"><thead><tr><th>Job</th><th>Project / agent</th><th>Why</th><th></th></tr></thead><tbody>${body}</tbody></table></div>`;
}
function interruptedTab(d) {
  const rows = d.queue.interrupted.filter(mine);
  if (!rows.length) return '<div class="body"><p class="empty">No job is interrupted.</p></div>';
  const body = rows.map((c) => `<tr>${nameCell(c, `${esc(shortId(c.id))} · ${esc(c.note || '')}`)}<td class="whoc">${who(c.project, c.agent)}</td>`
    + `<td class="why">${esc(c.requeue)}${c.checkpoint ? ` <code>${esc(c.checkpoint)}</code>` : ''}`
    + `${c.last_line ? `<br><span class="lastline" title="${esc(c.last_line)}">› ${esc(c.last_line)}</span>` : ''}</td>`
    + `<td class="acts-cell"><span class="acts">${btn('Requeue', 'release', { id: c.id })}${btn('Drop', 'cancel', { id: c.id }, { danger: true })}</span></td></tr>`).join('');
  return `<div class="tablewrap"><table class="t-stack"><thead><tr><th>Job</th><th>Project / agent</th><th>What a requeue does</th><th></th></tr></thead><tbody>${body}</tbody></table></div>`;
}

function queue(d) {
  const q = d.queue;
  const n = { queue: q.waiting.filter(mine).length, line: d.line.filter(mine).length,
    held: q.held.filter(mine).length, interrupted: q.interrupted.filter(mine).length };
  const names = { queue: 'GPU queue', line: 'Waiting for room', held: 'On hold', interrupted: 'Interrupted' };
  const tabs = Object.keys(names).map((k) => `<button type="button" class="tab" role="tab" data-tab="${k}" aria-selected="${S.tab === k}">${names[k]}<span class="count">${n[k]}</span></button>`).join('');
  const queued = q.waiting.filter(mine).reduce((a, c) => a + c.est_min, 0);
  const pauseBtn = d.pause.on ? '' : btn(`${icon('pause')}Pause the queue…`, 'dlg-pause', {});
  const body = { queue: queueTab, line: lineTab, held: heldTab, interrupted: interruptedTab }[S.tab](d);
  const disp = q.dispatcher ? '' : (q.waiting.length ? ' · no dispatcher runs' : '');
  return `<header><h2>Queue</h2><span class="sub">${n.queue ? `${mins(queued)} of GPU work ahead` : 'empty'}${disp}</span>`
    + `<span class="acts">${pauseBtn}</span></header><div class="tabs" role="tablist">${tabs}</div>${body}`;
}

function history(d) {
  const all = d.history.filter(mine);
  const rows = S.moreHistory ? all : all.slice(0, 8);
  if (!all.length) return '<header><h2>History</h2></header><div class="body"><p class="empty">Nothing has finished yet.</p></div>';
  const body = rows.map((h) => {
    const took = h.started && h.ended > h.started ? span(h.ended - h.started) : '–';
    const detail = [esc(shortId(h.id)), esc(h.kind), `<span class="only-sm">took ${took}</span>`];
    if (h.text) detail.push(esc(h.text));
    if (h.peak_mib) detail.push(`peak ${gib(h.peak_mib)} GiB`);
    return `<tr><td class="pillc">${pill(OUTCOME_PILL, h.outcome)}</td><td class="name"><span class="t" title="${esc(h.id)}">${esc(h.name)}</span><small>${detail.join('<i class="sep"> · </i>')}</small></td>`
      + `<td class="hide-sm">${who(h.project, h.agent)}</td><td class="r num hide-sm">${took}</td><td class="when">${clock(h.ended)}<small>${ago(h.ended)}</small></td></tr>`;
  }).join('');
  const more = all.length > 8 ? `<button type="button" class="btn sm" data-more="1">${S.moreHistory ? 'Show fewer' : `Show all ${all.length}`}</button>` : '';
  return `<header><h2>History</h2><span class="count">${all.length}</span><span class="acts">${more}</span></header>`
    + `<div class="tablewrap"><table class="t-hist"><thead><tr><th>Outcome</th><th>Job</th><th class="hide-sm">Project / agent</th><th class="r hide-sm">Took</th><th>Ended</th></tr></thead><tbody>${body}</tbody></table></div>`;
}

const HOLD_ICON = { pause: 'pause', reservation: 'clock', room: 'user', project: 'hand', card: 'hand' };
function holds(d) {
  const rows = d.holds.filter(mine);
  if (!rows.length) {
    const none = S.filter ? `Nothing of ${esc(S.filter)} is held, and it holds nothing.` : 'Nothing is held.';
    return `<header><h2>Holds</h2></header><div class="body"><p class="empty">${none}</p></div>`;
  }
  const items = rows.map((h) => {
    const act = { pause: () => btn('Resume', 'unpause', {}, { off: d.pause.resume_refused }),
      reservation: () => btn('End', 'stop', { lease: h.id, confirm: h.id }, { danger: true }),
      room: () => btn('Give it back', 'room', { on: false }),
      project: () => btn('Release', 'project', { name: h.id, hold: null }),
      card: () => btn('Release', 'release', { id: h.id }) }[h.type]();
    const ends = h.until ? `ends ~${clock(h.until)} (in ${span(h.until - now())})` : 'until it is lifted';
    return `<div class="item"><span class="ico">${icon(HOLD_ICON[h.type])}</span>`
      + `<div class="head"><b>${esc(h.title)}</b>${who(h.project, h.agent)}</div><div class="side">${act}</div>`
      + `<div class="text">${h.note ? `<q>${esc(h.note)}</q>` : ''}${h.note && h.detail ? ' · ' : ''}${esc(h.detail || '')}</div>`
      + `<div class="meta">since ${clock(h.since)} (${span(now() - h.since)}) · ${ends}</div></div>`;
  }).join('');
  return `<header><h2>Holds</h2><span class="count">${rows.length}</span></header><div class="body"><div class="list">${items}</div></div>`;
}

const ALERT_PREVIEW = 3;
function alerts(d) {
  const rows = d.alerts.filter((a) => !S.filter || a.project === S.filter || a.project === null);
  const hidden = d.alerts_hidden || [];
  const kindLabel = (k) => (d.alert_kinds && d.alert_kinds[k]) || k;
  const notifyOff = d.notify ? '' : 'desktop off';
  const hiddenBar = hidden.length ? `<div class="alert-hidden"><span class="hlabel">Hidden:</span>`
    + hidden.map((k) => {
      const lbl = kindLabel(k);
      return `<span class="hidden-item"><span>${esc(lbl)}</span>`
        + `${btn('Show', 'alert_unhide', { kind: k }, { title: `Show "${lbl}" alerts again (page and desktop)` })}</span>`;
    }).join('') + '</div>' : '';
  if (!rows.length) {
    const sub = ['none in 2 d', notifyOff].filter(Boolean).join(' · ');
    return `<header><h2>Alerts</h2><span class="sub">${sub}</span></header>${hiddenBar}`;
  }
  const shown = S.moreAlerts ? rows : rows.slice(0, ALERT_PREVIEW);
  const items = shown.map((a) => {
    const lv = { bad: ['bad', 'x', 'Failure'], warn: ['warn', 'alert', 'Warning'], info: ['', 'info', 'Note'] }[a.level];
    const lbl = kindLabel(a.kind);
    const hideBtn = btn('Hide this kind', 'alert_hide', { kind: a.kind },
      { ghost: true, title: `Hide "${lbl}" alerts from now on (page and desktop)` });
    const dismissBtn = btn('Dismiss', 'alert_dismiss', { key: a.key },
      { ghost: true, title: 'Dismiss this alert' });
    return `<div class="item"><span class="ico ${lv[0]}" title="${lv[2]}">${icon(lv[1])}</span>`
      + `<div class="head"><b>${esc(a.title)}</b>${a.project ? who(a.project, null) : ''}</div>`
      + `<div class="text">${esc(a.text)}</div>`
      + `<div class="alert-foot"><span class="ago">${ago(a.time)}</span>`
      + `<span class="acts">${hideBtn}${dismissBtn}</span></div></div>`;
  }).join('');
  const more = rows.length > ALERT_PREVIEW
    ? `<button type="button" class="btn sm" data-more-alerts="1">${S.moreAlerts ? 'Show fewer' : `Show all ${rows.length}`}</button>` : '';
  const clear = btn('Clear all', 'alert_clear', S.filter ? { project: S.filter } : {},
    { title: S.filter ? `Dismiss all listed alerts shown for ${S.filter}` : 'Dismiss all listed alerts' });
  const sub = notifyOff ? `<span class="sub">${notifyOff}</span>` : '';
  const listCls = `list alert-list${S.moreAlerts && rows.length > ALERT_PREVIEW ? ' expanded' : ''}`;
  return `<header><h2>Alerts</h2><span class="count">${rows.length}</span>${sub}`
    + `<span class="acts">${more}${clear}</span></header>`
    + `<div class="body"><div class="${listCls}" data-scrollbox="alerts">${items}</div></div>${hiddenBar}`;
}

const TIER = { '-1': 'background', 0: 'normal', 1: 'front' };
function projectControls(p) {
  const w = p.weight;
  const steps = [0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8];
  const at = steps.reduce((best, s, i) => (Math.abs(s - w) < Math.abs(steps[best] - w) ? i : best), 0);
  const off = S.unlocked ? '' : ' disabled';
  const step = (i, label, aria) => `<button type="button" data-act="project" data-args="${esc(JSON.stringify({ name: p.name, weight: steps[i] }))}"${off || (i === at ? ' disabled' : '')} aria-label="${aria}">${label}</button>`;
  const tiers = Object.entries(TIER).map(([v, name]) => `<option value="${v}"${Number(v) === p.tier ? ' selected' : ''}>${name}</option>`).join('');
  const hold = p.hold ? btn('Release', 'project', { name: p.name, hold: null }, { title: `on hold by ${p.hold.by}` })
    : btn('Hold', 'dlg-hold', { name: p.name }, { title: 'Nothing new of this project starts while it is on hold' });
  return `<span class="stepper" title="Its share of the GPU queue's turns">${step(Math.max(0, at - 1), '−', 'less weight')}<span>${w}×</span>${step(Math.min(steps.length - 1, at + 1), '+', 'more weight')}</span>`
    + `<select class="sel" data-tier="${esc(p.name)}"${off} title="A whole priority class up or down" aria-label="Tier of ${esc(p.name)}">${tiers}</select>${hold}`;
}
function projects(d) {
  const used = d.projects.filter((p) => p.share > 0);
  const share = used.length ? `<div class="share" role="img" aria-label="Share of recent GPU queue time: ${used.map((p) => `${p.name} ${Math.round(100 * p.share)}%`).join(', ')}">`
    + used.map((p) => `<div class="part ${cls(p.name)}${p.color % 8 === 4 ? ' dark' : ''}${S.filter && S.filter !== p.name ? ' dim' : ''}" data-g="${p.share}" data-tip="${esc(`<b>${esc(p.name)}</b> ${Math.round(100 * p.share)}% of recent GPU queue time (${mins(p.usage_min)})`)}">${p.share >= 0.09 ? `${Math.round(100 * p.share)}%` : ''}</div>`).join('')
    + '</div><div class="sharecap">Share of the GPU queue\'s time since it was last empty</div>' : '';
  const rows = d.projects.map((p) => {
    const bits = [`${p.running} running`, `${p.waiting} waiting`];
    if (p.queued_min) bits.push(`${mins(p.queued_min)} queued`);
    if (p.hold) bits.push(`on hold by ${esc(p.hold.by)}${p.hold.note ? `: ${esc(p.hold.note)}` : ''}`);
    return `<div class="prow"><div class="pname">${dot(p.name)}<button type="button" data-filter="${esc(p.name)}">${esc(p.name)}</button>`
      + `${p.hold ? `<span class="pill">${icon('hand')}on hold</span>` : ''}</div><div class="pctl">${projectControls(p)}</div>`
      + `<div class="pstat">${bits.join(' · ')}</div></div>`;
  }).join('');
  return `<header><h2>Projects</h2><span class="count">${d.projects.length}</span><span class="sub">weight · tier · hold</span></header><div class="body">${share}${rows}</div>`;
}

function projectHead(d) {
  const p = d.projects.find((x) => x.name === S.filter);
  if (!p) return '';
  const sw = Array.from({ length: 16 }, (_, i) => i + 1).map((n) => `<button type="button" class="swatch c${n}" data-act="project" data-args="${esc(JSON.stringify({ name: p.name, color: n }))}" aria-pressed="${p.color === n}" aria-label="colour ${n}"${S.unlocked ? '' : ' disabled'}></button>`).join('');
  const stat = (k, v) => `<div class="stat"><span>${k}</span><b>${v}</b></div>`;
  return `<div class="big">${dot(p.name)}${esc(p.name)}${p.hold ? `<span class="pill">${icon('hand')}on hold</span>` : ''}</div>`
    + stat('Running', p.running) + stat('Waiting', p.waiting) + stat('Queued', p.queued_min ? mins(p.queued_min) : '–')
    + stat('GPU queue time', mins(p.usage_min)) + stat('Share', `${Math.round(100 * p.share)}%`)
    + `<div class="pctl"><span class="swatches">${sw}</span>${projectControls(p)}<button type="button" class="btn sm" data-filter="">All projects</button></div>`;
}

function locks(d) {
  const rows = d.locks.filter((l) => !S.filter || l.holders.concat(l.waiters).some((h) => h.project === S.filter) || true);
  const items = rows.map((l) => {
    const pips = [];
    for (let i = 0; i < l.slots; i += 1) {
      const h = l.holders[i];
      pips.push(`<i class="${h ? (h.outside ? 'on out' : `on ${cls(h.project)}`) : ''}"></i>`);
    }
    const kind = { class: 'class', gpu: 'queued jobs and flock users take turns', file: 'lock file' }[l.type];
    const hs = l.holders.map((h) => `<div class="holder">${dot(h.project)}<span class="hn" title="${esc(h.job || `pid ${h.pid}`)}">${esc(h.name)}</span>`
      + `${h.outside ? '<span class="tag" title="Taken with flock, outside controlroom">outside</span>' : ''}<span class="ago">${h.since ? span(now() - h.since) : ''}</span></div>`).join('');
    const ws = l.waiters.map((w) => `<div class="holder waits">${dot(w.project)}<span class="hn">waits: ${esc(w.name)}</span></div>`).join('');
    return `<div class="lock"><div class="lh"><b>${esc(l.name)}</b><span class="tag" title="${esc(l.path || '')}">${kind}</span>`
      + `<span class="cap">${l.holders.length} of ${l.slots}</span><span class="slots">${pips.join('')}</span></div>${hs}${ws}</div>`;
  }).join('');
  return `<header><h2>Locks and slots</h2><span class="count">${rows.length}</span></header><div class="body">${items || '<p class="empty">No lock is defined.</p>'}</div>`;
}

function notes(d) {
  const rows = d.notes.filter(mine);
  if (!rows.length) return '<header><h2>Agents\' notes</h2></header><div class="body"><p class="empty">No agent has left a note.</p></div>';
  const items = rows.map((n) => `<div class="item${now() - n.time > 86400 ? ' old' : ''}"><span></span><div class="head">${who(n.project, n.agent)}</div>`
    + `<div class="side">${ago(n.time)}</div><div class="text">${esc(n.text)}</div></div>`).join('');
  return `<header><h2>Agents' notes</h2><span class="count">${rows.length}</span></header><div class="body"><div class="list notes">${items}</div></div>`;
}

function foot(d) {
  const others = d.machine.others.length ? `Largest memory holders outside the tool: ${d.machine.others.slice(0, 3).map((o) => `${esc(o.name)} ${gib(o.mib)} GiB`).join(', ')}` : '';
  return `<span>${others}</span><span>Server up since ${clock(d.started)}</span>`
    + `<span><button type="button" class="btn sm" data-act="dlg-settings" data-args="{}"${S.unlocked ? '' : ' disabled'}>Machine settings…</button></span>`;
}

// --- drawing --------------------------------------------------------------------------------

function geometry(root) {
  root.querySelectorAll('[data-g]').forEach((el) => { el.style.flex = `${el.dataset.g} 1 0`; });
  root.querySelectorAll('[data-l]').forEach((el) => { el.style.left = `calc(${el.dataset.l}% - 1px)`; });
}
function put(id, html) {
  if (S.cache[id] === html) return;
  S.cache[id] = html;
  const el = $(id);
  const boxes = {};
  el.querySelectorAll('[data-logbox]').forEach((b) => { boxes[b.dataset.logbox] = b.scrollTop; });
  const scrolls = {};
  el.querySelectorAll('[data-scrollbox]').forEach((b) => { scrolls[b.dataset.scrollbox] = b.scrollTop; });
  el.innerHTML = html;
  geometry(el);
  el.querySelectorAll('[data-logbox]').forEach((b) => {
    b.scrollTop = b.dataset.logbox in boxes ? boxes[b.dataset.logbox] : b.scrollHeight;
  });
  el.querySelectorAll('[data-scrollbox]').forEach((b) => {
    if (b.dataset.scrollbox in scrolls) b.scrollTop = scrolls[b.dataset.scrollbox];
  });
}

function render() {
  const d = S.data;
  if (!d) return;
  if (d.api !== API) {
    put('banners', `<div class="banner crit"><span class="what">${icon('alert')}This page and its server do not match</span>`
      + '<span class="more">Restart the server: <code>controlroom page --stop; controlroom page</code>, then reload.</span></div>');
    return;
  }
  S.colors = Object.fromEntries(d.projects.map((p) => [p.name, p.color]));
  if (S.filter && !(S.filter in S.colors)) S.filter = null;
  $('host').textContent = d.host;
  put('chips', chips(d));
  put('banners', banners(d));
  put('machine', machine(d));
  $('project').hidden = !S.filter;
  put('project', S.filter ? projectHead(d) : '');
  put('running', running(d));
  put('queue', queue(d));
  put('history', history(d));
  put('holds', holds(d));
  put('alerts', alerts(d));
  put('projects', projects(d));
  put('locks', locks(d));
  put('notes', notes(d));
  put('foot', foot(d));
  lockButton();
}

function fresh() {
  const el = $('fresh');
  if (!S.heard) { el.textContent = S.error ? 'no answer from the server' : 'loading…'; el.className = `fresh ${S.error ? 'dead' : 'stale'}`; return; }
  const s = (Date.now() - S.heard) / 1000;
  el.className = `fresh ${S.error ? 'dead' : s > 3 * POLL_MS / 1000 ? 'stale' : ''}`;
  el.textContent = S.error ? `no answer for ${span(s)}` : s < 8 ? 'live' : `updated ${span(s)} ago`;
}
function lockButton() {
  const b = $('lock');
  b.innerHTML = S.unlocked ? `${icon('unlock')}<span class="hide-sm">Unlocked</span>` : `${icon('lock')}<span class="hide-sm">Locked</span>`;
  b.title = S.unlocked ? `This browser holds the key${S.kept ? '' : ' for this page view only (site storage is blocked)'}. Click to forget it.`
    : `${S.lockWhy}. Run: controlroom page --open`;
  $('theme').innerHTML = icon({ auto: 'auto', light: 'sun', dark: 'moon' }[S.theme]);
  $('theme').title = `Theme: ${S.theme}`;
}

// --- the server -----------------------------------------------------------------------------

async function post(path, body) {
  const r = await fetch(path, { method: 'POST', cache: 'no-store',
    headers: { 'Content-Type': 'application/json', 'X-CR-Token': S.token || '' },
    body: JSON.stringify(body || {}) });
  let j = {};
  try { j = await r.json(); } catch (e) { j = { ok: false, error: `the server answered ${r.status}` }; }
  return j;
}
function toast(text, bad) {
  const t = $('toast');
  t.textContent = text;
  t.className = `toast${bad ? ' bad' : ''}`;
  t.hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => { t.hidden = true; }, bad ? 9000 : 4000);
}
function store(key, value) {
  try {
    if (value === null) localStorage.removeItem(key); else localStorage.setItem(key, value);
    return true;
  } catch (e) { return false; }
}
function stored(key) {
  try { return localStorage.getItem(key); } catch (e) { return null; }
}
function lock(why, refused) {
  S.token = null; S.unlocked = false; S.lockWhy = why;
  store(TOKEN_KEY, null);
  if (refused) store(REFUSED_KEY, '1');
  S.cache = {};
  render();
}
async function check() {
  if (!S.token) {
    S.unlocked = false;
    S.lockWhy = stored(REFUSED_KEY) ? 'its key was refused and dropped (the token was replaced)' : 'this browser holds no key';
    return;
  }
  let j;
  try { j = await post('/api/check', {}); } catch (e) { S.unlocked = false; S.lockWhy = 'the server could not be asked'; return; }
  if (j.ok) { S.unlocked = true; store(REFUSED_KEY, null); } else lock('its key was refused and dropped (the token was replaced)', true);
}
async function act(action, args) {
  let j;
  try { j = await post('/api/act', { action, ...args }); } catch (e) { toast('The server did not answer.', true); return false; }
  if (j.token_refused) { lock('its key was refused and dropped (the token was replaced)', true); toast('This browser\'s key was refused.', true); return false; }
  toast(j.ok ? j.text : j.error, !j.ok);
  await poll();
  return j.ok;
}
async function poll() {
  try {
    const r = await fetch('/api/state', { cache: 'no-store' });
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    const d = await r.json();
    const restarted = S.checkedFor !== d.started;
    S.data = d; S.heard = Date.now(); S.error = null;
    if (restarted) { S.checkedFor = d.started; await check(); S.cache = {}; }
    await logs();
    render();
  } catch (e) {
    S.error = String(e);
  }
  fresh();
}
async function logs() {
  const alive = new Set(S.data.running.map((j) => j.card).filter(Boolean));
  await Promise.all(Object.keys(S.logs).map(async (id) => {
    if (!alive.has(id)) { delete S.logs[id]; return; }
    const r = await fetch(`/api/log?id=${encodeURIComponent(id)}&lines=60`, { cache: 'no-store' });
    const j = await r.json();
    S.logs[id] = { text: j.ok ? j.lines.join('\n') : j.error };
  }));
}

// --- dialogs --------------------------------------------------------------------------------

function dialog(html, submit) {
  const dlg = $('dlg');
  dlg.innerHTML = `<form method="dialog">${html}<p class="err" hidden></p></form>`;
  const form = dlg.querySelector('form');
  form.addEventListener('submit', async (e) => {
    if (e.submitter && e.submitter.value === 'cancel') return;
    e.preventDefault();
    const err = submit(new FormData(form));
    if (typeof err === 'string') { form.querySelector('.err').textContent = err; form.querySelector('.err').hidden = false; return; }
    dlg.close();
    const [action, args] = err;
    await act(action, args);
  });
  dlg.showModal();
}
const dlgRow = (label) => `<div class="row"><button class="btn" value="cancel" formnovalidate>Cancel</button><button class="btn primary" value="ok">${label}</button></div>`;
const DIALOGS = {
  'dlg-pause': () => {
    const run = S.data.running.find((j) => j.card && !j.host);
    const what = run ? (run.resumable ? `${esc(run.name)} resumes from its newest checkpoint on Resume.` : `${esc(run.name)} cannot resume: it restarts from scratch on Resume.`) : 'No queued job runs on this GPU right now.';
    dialog(`<h3>Pause the GPU queue</h3><p>No queued job starts until you resume it. Jobs that wait for room (renders, suites, builds) are not affected.</p>`
      + `<label class="opt"><input type="radio" name="mode" value="now" checked><b>Now</b><small>Interrupt the running job. ${what}</small></label>`
      + '<label class="opt"><input type="radio" name="mode" value="after"><b>After the current job</b><small>Let it run to its end, then start nothing.</small></label>'
      + `<label>Note, shown to every agent<input type="text" name="note" maxlength="200" placeholder="why, and until when"></label>${dlgRow('Pause')}`,
    (f) => ['pause', { now: f.get('mode') === 'now', note: f.get('note') }]);
  },
  'dlg-hold': (args) => {
    dialog(`<h3>Put ${esc(args.name)} on hold</h3><p>Nothing new of this project starts: its queued jobs are passed over and its jobs waiting for room keep waiting. What already runs is left alone.</p>`
      + `<label>Note, shown to its agents<input type="text" name="note" maxlength="200" placeholder="why, and until when"></label>${dlgRow('Hold')}`,
    (f) => ['project', { name: args.name, hold: f.get('note') }]);
  },
  'dlg-limit': (args) => {
    const j = S.data.running.find((x) => x.lease === args.lease);
    const g = (mib) => (mib / 1024).toFixed(1).replace(/\.0$/, '');
    dialog(`<h3>Limits of ${esc(j.name)}</h3><p>Applied live. Past its need a job spills to its swap allowance and slows; at its limit it is stopped.</p>`
      + `<div class="grid2"><label>Need, GiB<input type="number" name="ram_gib" step="0.5" min="0.5" value="${g(j.ram.need)}"></label>`
      + `<label>Limit, GiB<input type="number" name="max_gib" step="0.5" min="0.5" value="${g(j.ram.max)}"></label>`
      + `<label>Swap allowance, GiB<input type="number" name="swap_gib" step="0.5" min="0.5" value="${g(j.ram.swap)}"></label>`
      + `<label>CPU cap, threads (empty: none)<input type="number" name="cpu_limit" step="0.5" min="0.5" value="${j.cpu.limit ?? ''}"></label></div>`
      + `<label class="opt"><input type="checkbox" name="confirm"><b>Apply even below what it holds now</b><small>That would slow or stop it at once.</small></label>${dlgRow('Apply')}`,
    (f) => {
      const body = { lease: args.lease };
      for (const k of ['ram_gib', 'max_gib', 'swap_gib', 'cpu_limit']) if (f.get(k) !== '') body[k] = Number(f.get(k));
      if (f.get('confirm')) body.confirm = args.lease;
      return ['limit', body];
    });
  },
  'dlg-settings': () => {
    const st = S.data.settings;
    const label = { floor_gib: 'Floor: no job is admitted below, GiB', soft_gib: 'Soft line: freeze below, GiB', hard_gib: 'Hard line: stop below, GiB',
      cpu_budget: 'Base CPU thread budget', overbook_pct: 'Extra CPU and share of idle RAM promises, % (0–50)',
      vram_headroom_mib: 'VRAM headroom beside a job, MiB', gpu_max_jobs: 'GPU jobs at once',
      slice_high_gib: 'All jobs together slow at, GiB', slice_max_gib: 'All jobs together, at most, GiB', slice_swap_gib: 'All jobs\' swap, GiB',
      slice_cpu_weight: 'CPU weight against the desktop\'s 100', room_target_gib: 'Make room works for, GiB available', room_hours: 'Room ends by itself after, hours' };
    const fields = Object.keys(label).filter((k) => k in st).map((k) => `<label>${label[k]}<input type="number" name="${k}" step="any" value="${st[k]}"></label>`).join('');
    dialog(`<h3>Machine settings</h3><p>Checked, applied, then saved: numbers out of bounds are refused and nothing is kept.</p><div class="grid2">${fields}</div>${dlgRow('Save')}`,
      (f) => {
        const changes = {};
        for (const [k, v] of f.entries()) if (v !== '' && Number(v) !== st[k]) changes[k] = Number(v);
        return Object.keys(changes).length ? ['settings', changes] : 'Nothing was changed.';
      });
  },
};

// --- events ---------------------------------------------------------------------------------

function setFilter(name) {
  S.filter = name || null;
  S.cache = {};
  const h = S.filter ? `#p=${encodeURIComponent(S.filter)}` : location.pathname + location.search;
  window.history.replaceState(null, '', h);
  render();
}
document.addEventListener('click', async (e) => {
  const f = e.target.closest('[data-filter]');
  if (f) { setFilter(f.dataset.filter === S.filter ? '' : f.dataset.filter); return; }
  const tab = e.target.closest('[data-tab]');
  if (tab) { S.tab = tab.dataset.tab; render(); return; }
  if (e.target.closest('[data-more]')) { S.moreHistory = !S.moreHistory; render(); return; }
  if (e.target.closest('[data-more-alerts]')) { S.moreAlerts = !S.moreAlerts; render(); return; }
  const lg = e.target.closest('[data-log]');
  if (lg) {
    const id = lg.dataset.log;
    if (S.logs[id]) delete S.logs[id]; else S.logs[id] = { text: 'reading…' };
    await logs(); render(); return;
  }
  const b = e.target.closest('[data-act]');
  if (!b || b.disabled) return;
  const action = b.dataset.act;
  const args = JSON.parse(b.dataset.args);
  if (action in DIALOGS) { DIALOGS[action](args); return; }
  if (b.dataset.danger) {
    const key = `${action}:${b.dataset.args}`;
    if (S.sure !== key) {
      S.sure = key;
      clearTimeout(S.sureTimer);
      S.sureTimer = setTimeout(() => { S.sure = null; render(); }, SURE_MS);
      render();
      return;
    }
    S.sure = null;
  }
  b.disabled = true;
  await act(action, args);
});
document.addEventListener('change', (e) => {
  const t = e.target.closest('[data-tier]');
  if (t) act('project', { name: t.dataset.tier, tier: Number(t.value) });
});
document.addEventListener('mouseover', (e) => {
  const el = e.target.closest('[data-tip]');
  const tip = $('tip');
  if (!el) { tip.hidden = true; return; }
  tip.innerHTML = el.dataset.tip;
  tip.hidden = false;
  const r = el.getBoundingClientRect();
  const w = tip.offsetWidth;
  tip.style.left = `${Math.max(6, Math.min(window.innerWidth - w - 6, r.left + r.width / 2 - w / 2))}px`;
  tip.style.top = `${r.bottom + 8 + tip.offsetHeight > window.innerHeight ? r.top - tip.offsetHeight - 8 : r.bottom + 8}px`;
});
$('lock').addEventListener('click', () => {
  if (S.unlocked) { lock('you made this browser forget its key', false); toast('This browser forgot its key.'); }
  else toast('Run: controlroom page --open', false);
});
$('theme').addEventListener('click', () => {
  S.theme = { auto: 'light', light: 'dark', dark: 'auto' }[S.theme];
  store(THEME_KEY, S.theme);
  theme();
  lockButton();
});
window.addEventListener('storage', (e) => {
  if (e.key === TOKEN_KEY) { S.token = e.newValue; S.checkedFor = null; poll(); }
});
document.addEventListener('visibilitychange', () => { if (!document.hidden) poll(); });

function theme() {
  if (S.theme === 'auto') document.documentElement.removeAttribute('data-theme');
  else document.documentElement.setAttribute('data-theme', S.theme);
}

// The key arrives in the fragment, which no browser sends to a server: #t=<token> (the --url
// link) or #c=<one-time code> (--open). It is taken out of the address bar and this history entry
// at once. #p=<project> opens that project's view.
async function arrive() {
  const q = new URLSearchParams(location.search);
  S.theme = q.get('theme') || stored(THEME_KEY) || 'auto';
  theme();
  const parts = Object.fromEntries(location.hash.slice(1).split(/[&/]/).filter(Boolean).map((kv) => {
    const i = kv.indexOf('=');
    return i < 0 ? [kv, ''] : [kv.slice(0, i), decodeURIComponent(kv.slice(i + 1))];
  }));
  if (parts.p) S.filter = parts.p;
  S.token = stored(TOKEN_KEY);
  if (parts.t || parts.c) {
    window.history.replaceState(null, '', location.pathname + location.search + (parts.p ? `#p=${encodeURIComponent(parts.p)}` : ''));
    let token = parts.t || null;
    if (parts.c) {
      const j = await post('/api/redeem', { code: parts.c });
      token = j.ok ? j.token : null;
      if (!j.ok) S.lockWhy = 'the one-time link did not unlock it: it was used already, or has expired';
    }
    if (token) { S.token = token; S.kept = store(TOKEN_KEY, token); store(REFUSED_KEY, null); }
  }
  lockButton();
  await poll();
  setInterval(() => { if (!document.hidden) poll(); }, POLL_MS);
  setInterval(fresh, 1000);
}
arrive();
})();
