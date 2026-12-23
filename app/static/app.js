"use strict";
/* ReelStudio GUI. Four rules keep the rest simple:
     1. html`...` escapes every ${value}; nothing reaches innerHTML any other way.
     2. Every user action runs through act(): one at a time per control, and a failure is
        always shown as a toast - never an unhandled rejection, never a silent no-op.
     3. Clicks and changes are handled by one listener per panel (data-act="..."), so a
        re-render never has to re-attach handlers.
     4. DOM is only written when it changed (setHtml), so focus, scroll and typing survive
        the background refresh and the live event stream. */

// ---------------------------------------------------------------- helpers
const $ = (s, el = document) => el.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
class Markup { constructor(s) { this.raw = String(s); } }     // only html`` and raw() make one; data never can
const raw = (s) => new Markup(s);
const html = (strings, ...vals) => raw(strings.reduce((out, s, i) => out + s + (i < vals.length
  ? [vals[i]].flat().map((v) => (v === false ? "" : v instanceof Markup ? v.raw : esc(v))).join("") : ""), ""));
function setHtml(el, h) {
  if (el._html === h.raw) return;
  const had = el.contains(document.activeElement) && focusKey(document.activeElement);
  el.innerHTML = el._html = h.raw;
  if (had) {                                     // the keyboard stays where it was, or close to it
    const again = el.querySelector(had);
    (again && !again.disabled ? again : el.querySelector("input:checked, button:not(:disabled)"))?.focus({ preventScroll: true });
  }
}
const focusKey = (el) => (el.id ? `#${CSS.escape(el.id)}` : el.matches("input[value]") ? `input[value="${CSS.escape(el.value)}"]`
  : el.matches("summary") && el.parentElement.dataset.key ? `[data-key="${CSS.escape(el.parentElement.dataset.key)}"] summary`
    : Object.entries(el.dataset).map(([k, v]) => `[data-${k}="${CSS.escape(v)}"]`).join("") || "none");
const put = (el, key, value) => { if (el[key] !== value) el[key] = value; };
const num = (x, fallback = 0) => (typeof x === "number" && Number.isFinite(x) ? x : fallback);
const fileUrl = (slug, p) => `/api/projects/${encodeURIComponent(slug)}/file?path=${encodeURIComponent(p)}`;

async function api(path, body) {
  let r;
  try {
    r = await fetch(path, body === undefined ? {} : {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    });
  } catch { throw new Error("ReelStudio is not answering - is it still running?"); }
  const text = await r.text();
  let data = null;
  try { data = JSON.parse(text); } catch { /* not JSON */ }
  if (!r.ok) {
    const d = data?.detail;
    throw new Error(typeof d === "string" ? d : d ? JSON.stringify(d) : text || r.statusText);
  }
  return data;
}

function toast(msg, error = false) {
  const t = document.createElement("div");
  t.className = error ? "toast error" : "toast"; t.textContent = msg;
  $("#toasts").append(t); setTimeout(() => t.remove(), error ? 7000 : 2600);
}

const inFlight = new WeakSet();
async function act(control, fn) {
  if (inFlight.has(control)) return;            // a double click is one action
  inFlight.add(control);
  try { await fn(); } catch (e) { toast(e.message || String(e), true); } finally { inFlight.delete(control); }
}
const openIn = async (path, body) => {          // where there is no desktop opener, show the path instead
  const r = await api(path, body);
  if (r.ok === false) toast(`open it yourself: ${r.path}`);
};

// ---------------------------------------------------------------- state
let S = { steps: [], projects: [], inbox: [], inbox_info: {}, inbox_waiting: [], settings: {}, upload: {} };
let MODELS = { llm: [], transcribe: [], image: [] };
/* Three levels: a RECORDING (left column) has CLIPS (one topic each), a clip has PLOTS, and every
   rendered plot is an ordinary project of its own, its REEL. `view` says what is on the page, and
   changes only through setView / showPlot: a live update never changes which plot is shown, because
   APPROVE acts on the plot on the page and a reel must not be swapped under the user's finger. */
const view = { rec: null, clip: null, plot: null };   // two slugs and a plot id
let RECS = [];               // the recordings, newest first
let REC = null, CLIP = null; // the answers about view.rec and view.clip (readRec, readClip)
let problem = null;          // why the recording or clip on the page could not be loaded
const DET = {};              // slug -> {state, logs, caption}: everything loaded so far, so switching plots is instant
const DRAFTS = {};           // slug -> caption text typed and not saved yet
const PICKED = {};           // clip slug -> the plot the user chose on this page
const BUSY = ["running", "queued", "stopping"];
const label = (status) => ({ held: "not rendered", split: "clips found", plotted: "planned" })[status] || String(status || "").replace("_", " ");
const chip = (status) => html`<em class="chip ${status}">${label(status).toUpperCase()}</em>`;
const enc = encodeURIComponent;
const str = (x) => (typeof x === "string" ? x.trim() : "");
const list = (x) => (Array.isArray(x) ? x.filter((v) => v && typeof v === "object") : []);

function readRec(d) {                            // titles and reasons are model output: trust the shape of nothing
  return { ...d, clips: list(d?.clips).map((c, i) => ({ ...c, index: Number.isInteger(c.index) ? c.index : i, title: str(c.title) || `clip ${i + 1}`,
    slug: str(c.slug) || null, pieces: Array.isArray(c.pieces) ? c.pieces.filter((p) => Array.isArray(p) && p.length === 2) : [] })) };
}
function readClip(d) {
  return { ...d, legacy_reel: str(d?.legacy_reel) || null, plots: list(d?.plots).filter((p) => Number.isInteger(p.id)).map((p) => ({ ...p, n: p.id + 1,     // n: the number in the reel's folder name and in the logs
   
    title: str(p.title), goal: str(p.goal), why: str(p.why), reel: str(p.reel) || null, status: str(p.status), weak: p.weak === true,
    hook: { kind: str(p.hook?.kind), text: str(p.hook?.text), seconds: num(p.hook?.seconds) }, ending: str(p.ending?.text), cta: str(p.cta),
    middle: list(p.middle).map((m) => ({ point: str(m.point), text: str(m.text) })).filter((m) => m.point || m.text),
    weak_reason: str(p.weak_reason), note: str(p.note), suggested_line: str(p.suggested_line), seconds: num(p.pace?.seconds) || num(p.seconds) })) };
}
const thePlot = () => CLIP?.plots.find((p) => p.id === view.plot) || null;
const theReel = () => (CLIP?.plots.length ? thePlot()?.reel ?? null : CLIP?.legacy_reel ?? null);   // the slug every button acts on
const shownSlug = () => theReel() || view.clip || view.rec;
const many = () => (CLIP?.plots.length ?? 0) > 1;
const project = (slug) => S.projects.find((p) => p.slug === slug);

const asked = {}; let ticket = 0;                // the newest answer per thing wins, whatever order they arrive in
function fresh(key) { const t = ++ticket; return () => t >= (asked[key] || 0) && (asked[key] = t, true); }

async function loadState(details = true) {
  const newest = fresh("state");
  const [s, r] = await Promise.all([api("/api/state"), api("/api/recordings")]);
  if (!newest()) return;
  S = s; RECS = list(r?.recordings).filter((x) => str(x.slug));
  if (!RECS.some((x) => x.slug === view.rec)) setView(RECS[0]?.slug ?? null);
  buildSteps(); renderLists();
  await loadView(details);
}
/* The recording on the page, then its clip, then the projects behind them. details: also read the
   shown project's caption and logs again (the 5-second poll only does when its state moved on). */
let seen = "";
async function loadView(details = true) {
  const { rec } = view;
  try {
    if (rec) {
      const newest = fresh("rec"), r = await api(`/api/recordings/${enc(rec)}`);
      if (view.rec !== rec) return;              // the user moved on while we waited
      if (newest()) REC = readRec(r);
      const only = REC?.clips.length === 1 ? REC.clips[0].slug : null;
      if (view.clip && !REC?.clips.some((c) => c.slug === view.clip)) openClip(null);
      if (!view.clip && only) openClip(only);    // one clip: nothing to choose, go straight to it
    }
    const { clip } = view;
    if (clip) {
      const newest = fresh("clip"), c = await api(`/api/clips/${enc(clip)}/plots`);
      if (view.clip !== clip) return;
      if (newest()) { CLIP = readClip(c); pinPlot(); }
    }
    problem = null;
    // the 5-second poll found nothing new: leave the page alone (a selection, an open menu)
    const now = JSON.stringify([REC, CLIP, S.settings, S.projects.map((p) => [p.slug, p.status, p.updated])]);
    if (!details && now === seen) return;
    seen = now;
    const slugs = [...new Set([shownSlug(), view.clip || view.rec].filter(Boolean))];
    await Promise.all(slugs.map((s) => loadDetail(s, details)));
  } catch (e) {
    if (view.rec !== rec) return;
    problem = e.message || String(e); seen = ""; // said on the page; what was already loaded stays
  }
  renderAll();
  for (const p of CLIP?.plots || []) if (p.reel) loadDetail(p.reel, false).catch(() => {});     // so switching is instant
}
async function loadDetail(slug, again = true) {
  const known = DET[slug];
  if (known && !again && known.state?.updated === project(slug)?.updated) return;
  const newest = fresh(`detail:${slug}`), d = await api(`/api/projects/${enc(slug)}`);
  if (d?.state) sameReel(slug, d.state);
  if (newest() && d?.state) DET[slug] = { state: d.state, logs: d.logs || {}, caption: typeof d.caption === "string" ? d.caption : "" };
}
/* A clip that is planned again uses its reels' names again. Text typed for the old plot is not for the new one. */
function sameReel(slug, state) {
  if (DET[slug] && DET[slug].state.created !== state.created) delete DRAFTS[slug];
}
/* Which plot is on the page: the one that already is; when the clip is opened, the user's last
   choice, or else the first plot with a video. */
function pinPlot() {
  const plots = CLIP.plots, has = (id) => plots.some((p) => p.id === id);
  if (has(view.plot)) return;
  view.plot = [PICKED[view.clip], CLIP.selected].find(has)
    ?? (plots.find((p) => p.has_video) || plots.find((p) => p.status !== "held") || plots[0])?.id ?? null;
}
function setView(rec) {
  if (rec === view.rec) return false;
  Object.assign(view, { rec, clip: null, plot: null }); REC = CLIP = problem = null;
  return true;
}
function openClip(slug) {
  if (slug === view.clip) return;
  Object.assign(view, { clip: slug, plot: null }); CLIP = problem = null;
}
const narrow = matchMedia("(max-width: 760px)");
/* After a choice: on a phone the result is below the list, so go to it; and a button that is gone
   from the page because it was pressed hands the keyboard on to the way back. */
function arrive(focus) {
  if (narrow.matches) $("#projHead").scrollIntoView({ block: "start" });
  if (document.activeElement === document.body) $(focus)?.focus({ preventScroll: true });
}
async function select(rec) {
  // the recording that is already open: back to its clips
  if (!setView(rec)) { if (REC?.clips.length > 1) openClip(null); }
  renderLists(); renderAll();
  await loadView();
  arrive("#crumbs button");
}
async function goClip(slug) { openClip(slug); renderAll(); await loadView(); arrive("#crumbs button"); }
async function goClips() {
  const from = view.clip;
  openClip(null); renderAll(); await loadView();
  arrive(`#reviewBody [data-act=goto][data-slug="${CSS.escape(from)}"]`);
}
function showPlot(id) {                          // instant: what is loaded is drawn now, then checked with the server
  const plot = CLIP?.plots.find((p) => p.id === id);
  if (!plot || id === view.plot) return;
  view.plot = PICKED[view.clip] = id;
  renderAll(); rememberPlot(view.clip, id);
  if (plot.reel) loadDetail(plot.reel).then(renderAll).catch((e) => toast(e.message, true));
}
let remembering = Promise.resolve();             // one after the other: the last choice is the one that is kept
const rememberPlot = (clip, plot_id) => {
  remembering = remembering.then(() => api(`/api/clips/${enc(clip)}/plot`, { plot_id })).catch((e) => toast(`this choice was not remembered: ${e.message}`, true));
};
function renderAll() { renderHead(); S.steps.forEach(renderStep); renderReview(); }

// ---------------------------------------------------------------- left column
function projTitle(st) {
  if (st?.title) return st.title.split(":").pop().trim() || st.title;
  return String(st?.slug ?? "").replace(/^\d{4}-\d{2}-\d{2}[-_]/, "").replace(/-/g, " ");
}
function projDate(st, weekday = "short") {
  const d = new Date(num(st.created) * 1000);
  return d.toLocaleDateString([], { ...(weekday && { weekday }), year: "numeric", month: "short", day: "numeric" }).toUpperCase();
}
/* The STOP button beside the status of anything that is running or queued. It stops every project
   it stands for: one plot, a clip with its plots, or a whole recording. Waiting projects stop on one
   click; a running one asks first (STOP? for 3 s) because the step in progress is thrown away.
   STOPPING… stays until the server says it has let go (status "stopped"). A key is the slugs
   joined by "/" (no folder name has one); STOP[key] is "confirm", STOP[slug] "stopping", and the
   button's text is drawn from them, so a re-render of the list in between changes nothing. */
const STOP = {}, STOP_CONFIRM_MS = 3000;
const recOf = (p) => { const clip = project(p.plot_of) || p; return project(clip.parent)?.slug || clip.slug; };
const busyIn = (test) => S.projects.filter((p) => BUSY.includes(p.status) && test(p));
const busyRec = (slug) => busyIn((p) => recOf(p) === slug);
const busyClip = (slug) => busyIn((p) => p.slug === slug || p.plot_of === slug);
const stopping = (p) => p.status === "stopping" || STOP[p.slug] === "stopping";
const stopPhase = (ps) => (ps.every(stopping) ? "stopping" : STOP[ps.map((p) => p.slug).join("/")] === "confirm" ? "confirm" : "");
function stopBtn(ps, name) {
  if (!ps.length) return false;
  const phase = stopPhase(ps), all = ps.length > 1 && ` all ${ps.length} jobs of`;
  return html`<button class="btn small stop ${phase}" data-stop="${ps.map((p) => p.slug).join("/")}"
  aria-label="${phase === "confirm" ? "Really stop" : "Stop"}${all} ${name}" title="${ps.length > 1 ? `stop all ${ps.length} jobs of this one` : ps[0].status === "queued" ? "take it out of the queue" : "stop this run - the step in progress is thrown away"}"
  ${raw(phase === "stopping" ? "disabled" : "")}>${{ stopping: "STOPPING…", confirm: "STOP?" }[phase] || "STOP"}</button>`;
}
const drawStops = () => { renderLists(); renderHead(); renderReview(); };
async function stopClick(key) {
  const ps = key.split("/").map(project).filter((p) => p && BUSY.includes(p.status) && !stopping(p));
  if (!ps.length) return;
  if (ps.some((p) => p.status === "running") && STOP[key] !== "confirm") {
    STOP[key] = "confirm"; drawStops();
    setTimeout(() => { if (STOP[key] === "confirm") { delete STOP[key]; drawStops(); } }, STOP_CONFIRM_MS);
    return;
  }
  delete STOP[key];
  // the waiting ones first: stopping the running one would start the next of them
  ps.sort((a, b) => (a.status === "running") - (b.status === "running"));
  for (const p of ps) STOP[p.slug] = "stopping";
  drawStops();
  try {
    let r = null;
    for (const p of ps) r = await api(`/api/projects/${enc(p.slug)}/stop`, {});
    toast(r.status === "stopping" ? "stopping — the current step is letting go" : ps.length > 1 ? `stopped ${ps.length} jobs`
      : r.was === "queued" ? "taken out of the queue" : "stopped");
  } finally { for (const p of ps) delete STOP[p.slug]; await loadState().catch(() => {}); }
}
const onStop = (e) => {
  const ctl = e.target.closest("[data-stop]");
  if (!ctl) return false;
  e.stopPropagation(); act(ctl, () => stopClick(ctl.dataset.stop));
  return true;
};

function renderLists() {
  // an Insta360 recording is one line for all of its files (VID [+VID] [+LRV]); the badge says which
  const info = (f) => (S.inbox_info || {})[f], waiting = Array.isArray(S.inbox_waiting) ? S.inbox_waiting : [];
  setHtml($("#inbox"), S.inbox.length || waiting.length ? html`${S.inbox.map((f) => html`<li><span title="${info(f) ? info(f).files.join("\n") : f}">${f}${
        info(f) ? html` <em class="tag360">${info(f).badge}</em>` : false}</span>
      <button class="btn small" data-run="${f}" aria-label="Run ${f}">RUN</button></li>`)}${waiting.map((w) => html`<li class="waiting">
      <span title="${w.why}">${w.name} <em class="tag360">${w.why}</em></span></li>`)}`
    : html`<li class="empty"><span class="hint">empty — record something</span></li>`);
  setHtml($("#recordings"), RECS.length ? html`${RECS.map((r) => html`<li>
      <button class="proj ${r.slug === view.rec && "sel"}" data-slug="${r.slug}" aria-current="${r.slug === view.rec}" title="${r.source_name || r.slug}">
        <span class="name">${projTitle(r)}</span><small class="t">${projDate(r, false)}${num(r.clip_count) > 1 && html`<br>${r.clip_count} CLIPS`}</small>
        ${chip(r.status)}</button>${stopBtn(busyRec(r.slug), projTitle(r))}</li>`)}`
    : html`<li class="empty"><span class="hint">no recordings yet</span></li>`);
}

// ---------------------------------------------------------------- pipeline
const THINK_DEFAULT = { split: false, plot: true, overlay_plan: true, overlay_check: false, post_caption: false };
const thinkOf = (step) => (S.settings.think || {})[step] ?? THINK_DEFAULT[step] ?? true;
const card = (step) => document.querySelector(`#pipeline .step[data-step="${CSS.escape(step)}"]`);
const modelName = (m) => m.replace("llamacpp:", "llama.cpp · ").replace("claude:", "Claude · ");

const theState = () => DET[shownSlug()]?.state || project(shownSlug());
/* A step is made once for the clip and shared by all of its plots, up to and including PLOT; from
   there on every plot has its own. This is the project a step card shows, or null (a plot that
   is not rendered has no steps of its own). */
const isShared = (step) => S.steps.findIndex((s) => s.name === step) <= S.steps.findIndex((s) => s.name === "plot");
const stepOwner = (step) => (!view.clip ? view.rec : !CLIP?.plots.length ? theReel() || view.clip : isShared(step) ? view.clip : theReel());
const stepTitle = (name) => String(S.steps.find((x) => x.name === name)?.title || name || "").toUpperCase();
const failedStep = (st) => S.steps.find((s) => ["error", "running"].includes(st?.steps?.[s.name]?.status))?.name || null;

function renderHead() {
  const head = $("#projHead"), st = theState(), plot = thePlot(), slug = shownSlug();
  head.dataset.slug = st ? slug : "";
  if (!view.rec) return setHtml(head, html`<h1>NO RECORDING<span class="red">?</span></h1><p class="mono">&gt; pick a recording or press RUN ALL _</p>`);
  const rec = RECS.find((r) => r.slug === view.rec) || {}, about = project(view.clip) || (view.clip && st) || rec;
  const status = plot?.status === "held" ? "held" : view.clip ? st?.status : rec.status;
  const busy = view.clip ? busyIn((p) => p.slug === slug) : busyRec(view.rec);
  setHtml(head, html`<h1>${projTitle(about.title || about.slug ? about : rec)}<span class="red">${status === "awaiting_review" ? "!" : status === "error" ? "?" : "."}</span></h1>
    <p class="date">${projDate(rec)}</p>
    <p class="mono">&gt; ${about.source_name || rec.source_name}${many() && ` · PLOT ${plot?.n} OF ${CLIP.plots.length}`} · ${label(status)}${view.clip && st?.current_step && ` · ${st.current_step}`} _
      ${stopBtn(busy, projTitle(about))}
      <button class="btn small fold-all" data-act="fold-all">${openSet().size ? "COLLAPSE ALL ▲" : "EXPAND ALL ▼"}</button></p>
    ${status === "error" && st?.note && html`<p class="mono why">&gt; stopped: ${st.note}</p>`}
    ${status === "stopped" && st?.status === "stopped" && html`<p class="mono why">&gt; stopped by you${st.stopped_step && ` at ${stepTitle(st.stopped_step)}`} _
      <button class="btn small" data-act="resume" data-step="${st.stopped_step || "ingest"}" title="run again from the step it was stopped at">RESUME ▶</button></p>`}`);
}

function buildSteps() {                          // the cards are built once; renderStep only updates them
  const box = $("#pipeline"), names = S.steps.map((s) => s.name).join();
  if (box.dataset.steps === names) return;
  box.dataset.steps = names;
  const part = (id) => Object.assign(document.createElement("p"), { className: "pipe-part", id, hidden: true });
  const cards = S.steps.map((s, i) => {
    const el = $("#stepTpl").content.firstElementChild.cloneNode(true);
    el.dataset.step = s.name;
    el.classList.toggle("folded", !isOpen(s.name));      // from the first paint, not when the project's data arrives
    $(".num", el).textContent = String(i + 1).padStart(2, "0");
    $(".name", el).textContent = s.title.toUpperCase();
    $(".fold", el).setAttribute("aria-label", `${s.title}: show or hide details`);
    $(".model", el).setAttribute("aria-label", `${s.title}: model`);
    if (!s.kind) $(".model", el).remove();
    if (s.kind !== "llm" && s.kind !== "vision") $(".think", el).remove();
    return el;
  });
  const own = S.steps.findIndex((s) => !isShared(s.name));
  box.replaceChildren(part("partShared"), ...cards.slice(0, own), part("partPlot"), ...cards.slice(own));
}

function renderStep(s, i) {
  const el = card(s.name);
  if (!el) return;
  if (i === 0) {                                 // which cards belong to every plot, and which to the one on the page
    $("#partShared").hidden = $("#partPlot").hidden = !many();
    $("#partShared").textContent = `SHARED BY ALL ${CLIP?.plots.length} PLOTS`;
    $("#partPlot").textContent = `PLOT ${thePlot()?.n} ONLY${theReel() ? "" : " · NOT RENDERED"}`;
  }
  const owner = stepOwner(s.name), st = owner && (DET[owner]?.state || project(owner)), d = st?.steps?.[s.name] || {};
  if (el.dataset.owner !== String(owner)) { el.dataset.owner = owner; $(".activity", el).textContent = ""; }     // another project's words
  let status = d.status || "pending";
  // a reel from before plots existed was never planned: that is not work still to do
  const older = s.name === "plot" && !d.status && (CLIP?.legacy === true || st?.kind === "source") && !BUSY.includes(st?.status);
  if (older) status = "skipped";
  // a step can only be running while its project is running (stale state after a stop/crash)
  if (status === "running" && !["running", "stopping"].includes(st?.status)) status = "error";
  const open = isOpen(s.name);
  el.className = `step ${status}${open ? "" : " folded"}`;
  $(".fold", el).setAttribute("aria-expanded", String(open));
  el.dataset.started = d.started || "";
  $(".status", el).textContent = older ? "NOT USED" : statusText(status, d);
  const activity = $(".activity", el);
  if (status !== "running") activity.textContent = status === "error" ? (d.error || "") : status === "stopped" ? "stopped by you" : "";
  else if (!activity.textContent) activity.textContent = d.activity || "";
  // what did not go the way it should (work the graphics card was to do ran on the CPU): stays on the card
  let warn = $(".warnings", el);
  if (!warn) activity.after(warn = Object.assign(document.createElement("div"), { className: "warnings" }));
  warn.replaceChildren(...(d.warnings || []).map((w) => Object.assign(document.createElement("p"), { textContent: `WARNING: ${w}`, title: w })));
  $(".bar > div", el).style.width = `${Math.round((status === "done" ? 1 : num(d.progress)) * 100)}%`;
  $(".bar", el).classList.toggle("busy", status === "running" && !(d.progress > 0.01));
  const think = $(".think input", el);
  if (think) think.checked = thinkOf(s.name);
  const sel = $(".model", el);
  if (sel && document.activeElement !== sel) {
    const current = S.settings.steps?.[s.name], known = MODELS[s.kind] || [];
    const list = current && !known.includes(current) ? [current, ...known] : known;
    setHtml(sel, html`${list.map((m) => html`<option value="${m}">${modelName(m)}${!known.includes(m) && " (offline)"}</option>`)}`);
    sel.value = current ?? "";
  }
  $(".rerun", el).disabled = !st || BUSY.includes(st.status);
  $(".rerun", el).title = many() && st ? (isShared(s.name) ? "runs again for the whole clip: every plot is made new" : `runs again for plot ${thePlot().n} only`) : "";
  setHtml($(".arts", el), html`${(st ? d.artifacts || [] : []).map((a) => {
    const url = fileUrl(st.slug, a.path);
    return /\.(png|jpe?g)$/i.test(a.path)
      ? html`<a href="${url}" target="_blank" rel="noopener" title="${a.label}"><img loading="lazy" src="${url}&t=${d.ended || ""}" alt="${a.label}"></a>`
      : html`<a href="${url}" target="_blank" rel="noopener">${a.label}</a>`;
  })}`);
  const log = $(".log", el), text = DET[owner]?.logs[s.name] || "";
  if (log.textContent !== text) { log.textContent = text; log.scrollTop = log.scrollHeight; }
  if (status === "running" || status === "error") log.classList.remove("collapsed");
  else if (!log.dataset.touched) log.classList.add("collapsed");
}

function appendLog(slug, step, line) {           // a log line touches its own <pre> and nothing else
  const { logs } = DET[slug];
  logs[step] = (logs[step] || "") + line + "\n";
  if (stepOwner(step) !== slug) return;
  const log = card(step)?.querySelector(".log");
  if (!log) return;
  if (log.firstChild) log.firstChild.appendData(line + "\n"); else log.textContent = line + "\n";
  log.scrollTop = log.scrollHeight;
}

$("#pipeline").addEventListener("click", (e) => {
  const ctl = e.target.closest("[data-act]"), el = e.target.closest(".step");
  if (!ctl || !el) return;
  const step = el.dataset.step, title = S.steps.find((x) => x.name === step)?.title || step;
  if (ctl.dataset.act === "fold") setOpen(step, el.classList.contains("folded"));
  if (ctl.dataset.act === "log") { const l = $(".log", el); l.classList.toggle("collapsed"); l.dataset.touched = "1"; }
  if (ctl.dataset.act === "live") act(ctl, () => openLive(step));
  if (ctl.dataset.act === "rerun") act(ctl, async () => {
    // the server plans an older reel anew when it is re-run from ASSEMBLE or before
    const anew = CLIP?.legacy && S.steps.findIndex((x) => x.name === step) <= S.steps.findIndex((x) => x.name === "assemble");
    if (anew && theState()?.steps?.render?.status === "done"
      && !confirm(`This reel was made before plots existed. Re-running from ${title} plans it again with plots; they replace the reel you see now. Go on?`)) return;
    await api(`/api/projects/${enc(stepOwner(step))}/rerun`, { step }); toast(`re-running from ${title}`);
  });
});
$("#pipeline").addEventListener("change", (e) => {
  const el = e.target.closest(".step"), step = el?.dataset.step;
  const s = S.steps.find((x) => x.name === step);
  if (!s) return;
  if (e.target.matches(".model")) act(e.target, async () => {
    const model = e.target.value;
    try { await api("/api/settings/step", { step, model }); } catch (err) { e.target.value = S.settings.steps?.[step] ?? ""; throw err; }
    (S.settings.steps ||= {})[step] = model; toast(`${s.title}: ${model}`);
  });
  if (e.target.matches(".think input")) act(e.target, async () => {
    const think = e.target.checked;
    try { await api("/api/settings/think", { step, think }); } catch (err) { e.target.checked = thinkOf(step); throw err; }
    (S.settings.think ||= {})[step] = think; toast(`${s.title}: thinking ${think ? "on" : "off"}`);
  });
});
$("#projHead").addEventListener("click", (e) => {
  if (onStop(e)) return;
  if (e.target.closest("[data-act=fold-all]")) toggleAll();
  const again = e.target.closest("[data-act=resume]"), slug = e.currentTarget.dataset.slug;
  if (again && slug) act(again, async () => {
    await api(`/api/projects/${encodeURIComponent(slug)}/rerun`, { step: again.dataset.step }); toast("queued again");
  });
});

// ---------------------------------------------------------------- step timers + folding
function fmtSecs(t) { t = Math.max(0, Math.round(t)); return t < 60 ? `${t}s` : `${Math.floor(t / 60)}m ${String(t % 60).padStart(2, "0")}s`; }
function statusText(status, d) {
  if (status === "running" && d.started) return `RUNNING ${fmtSecs(Date.now() / 1000 - d.started)}`;
  if (d.started && d.ended) return `${status.toUpperCase()} ${fmtSecs(d.ended - d.started)}`;
  return status.toUpperCase();
}
setInterval(() => {   // tick the clock on running steps every second
  document.querySelectorAll(".step.running").forEach((el) => {
    if (el.dataset.started) $(".status", el).textContent = `RUNNING ${fmtSecs(Date.now() / 1000 - Number(el.dataset.started))}`;
  });
}, 1000);
const FOLD_KEY = "reelstudio.open";
function openSet() {                             // whatever is in storage, only known step names count
  let v = null;
  try { v = JSON.parse(localStorage.getItem(FOLD_KEY) || "[]"); } catch { /* corrupt: start folded */ }
  const known = new Set(S.steps.map((x) => x.name));
  return new Set(Array.isArray(v) ? v.filter((x) => known.has(x)) : []);
}
function saveOpen(names) {
  try { localStorage.setItem(FOLD_KEY, JSON.stringify([...names])); } catch { /* storage full or blocked */ }
  S.steps.forEach((s) => {
    const el = card(s.name), open = names.has(s.name);
    el?.classList.toggle("folded", !open);
    el?.querySelector(".fold").setAttribute("aria-expanded", String(open));
  });
  renderHead();
}
const isOpen = (name) => openSet().has(name);
function setOpen(name, open) { const s = openSet(); if (open) s.add(name); else s.delete(name); saveOpen(s); }
function toggleAll() { saveOpen(new Set(openSet().size ? [] : S.steps.map((x) => x.name))); }

// ---------------------------------------------------------------- review
const artifact = (st, step, file) => (st.steps?.[step]?.artifacts || []).find((x) => String(x.path).endsWith(file))?.path;
/* undefined = the step has not produced the file yet; null = it is there but unreadable */
async function loadJson(st, step, file) {
  const path = artifact(st, step, file);
  if (!path) return undefined;
  try { return await api(fileUrl(st.slug, path)); } catch { return null; }
}
const KINDS = ["content", "filler", "pause"];
function readCuts(c) {                           // cuts.json is edited by hand: trust nothing in it
  if (!c || !Array.isArray(c.removed) || typeof c.source_duration !== "number" || typeof c.kept_duration !== "number") return null;
  const removed = c.removed.filter((r) => r && typeof r.start === "number" && typeof r.end === "number")
    .map((r) => ({ ...r, kind: KINDS.includes(r.kind) ? r.kind : "content" }));
  return removed.length === c.removed.length ? { D: c.source_duration || 1, kept: c.kept_duration, removed } : null;
}
async function loadCuts(st) {                    // cuts.json of the shown reel, read again when the cut step ran again
  const key = `${st.slug}:${st.steps?.cut?.ended}`;
  if (CUTS[st.slug]?.key === key) return;
  const newest = fresh(`cuts:${st.slug}`), data = await loadJson(st, "cut", "cuts.json");
  if (newest()) { CUTS[st.slug] = { key, data }; if (theReel() === st.slug) renderReview(); }
}
const CUTS = {};

/* Everything here is drawn in one go from the same (CLIP, view.plot): the video, the buttons and the
   caption can never belong to two different plots. Every part is its own element and is written
   only when IT changed, so a new status or a sibling plot's progress does not restart the video. */
function renderReview() {
  const body = $("#reviewBody");
  renderCrumbs();
  const reel = theReel(), kind = !view.rec ? "none" : view.clip ? "clip" : "rec";
  if (body.dataset.kind !== kind) {
    body.dataset.kind = kind; body._html = null;
    body.className = kind === "clip" ? "win-body review" : "win-body";
    body.replaceChildren(...(kind === "clip" ? [$("#clipTpl").content.firstElementChild.cloneNode(true)] : []));
  }
  if (kind === "none") return setHtml(body, html`<p class="hint">&gt; the finished reel shows up here _</p>`);
  if (kind === "rec") return setHtml(body, clipsHtml());
  const st = reel && DET[reel]?.state, plot = thePlot();
  put(body.firstElementChild.dataset, "for", reel || view.clip);       // the project every button in here acts on
  setHtml($("#rvShown"), shownHtml(plot));
  setHtml($("#rvPlayer"), playerHtml(reel, st, plot));
  setHtml($("#rvActions"), actionsHtml(reel, st, plot));
  setHtml($("#rvPlots"), plotsHtml());
  drawCaption(reel, plot);
  setHtml($("#rvCuts"), html`${st && CUTS[reel] && cutsHtml(st, plot)}`);
  if (st) loadCuts(st);
}

/* The caption box is one element for all plots; what is in it belongs to box.dataset.slug. Text
   typed and not saved is kept per reel (DRAFTS) and is there again when its plot is. */
function drawCaption(reel, plot) {
  const box = $("#caption"), known = reel && DET[reel];
  put($("#rvCaption"), "hidden", !known);
  if (!known) { box.dataset.slug = box.value = ""; return; }
  const text = DRAFTS[reel] ?? known.caption;
  if (box.dataset.slug !== reel || box.value !== text) { box.value = text; box.dataset.slug = reel; }
  put($("#captionLabel"), "textContent", many() ? `Caption of plot ${plot.n}` : "Caption");
  put($("#captionDraft"), "hidden", !(reel in DRAFTS));
}
$("#reviewBody").addEventListener("input", (e) => {
  const { slug } = e.target.dataset;
  if (e.target.id !== "caption" || !slug) return;
  const known = DET[slug]?.caption ?? "";
  if (e.target.value === known) delete DRAFTS[slug]; else DRAFTS[slug] = e.target.value;
  $("#captionDraft").hidden = !(slug in DRAFTS);
});

function renderCrumbs() {
  const nav = $("#crumbs"), rec = RECS.find((r) => r.slug === view.rec), made = REC?.clips.filter((c) => c.slug) || [];
  nav.hidden = !rec;
  if (!rec) return;
  const back = view.clip && REC?.clips.length > 1;
  nav.classList.toggle("narrow-only", !back);    // on a wide screen the recordings are right there on the left
  setHtml(nav, html`<button class="btn small narrow-only" data-go="recordings">← RECORDINGS</button>
    ${back && html`<button class="btn small" data-go="clips" title="${projTitle(rec)}">← ALL CLIPS</button>
    <span class="here">CLIP ${made.findIndex((c) => c.slug === view.clip) + 1} OF ${made.length}</span>`}`);
}
$("#crumbs").addEventListener("click", (e) => {
  const ctl = e.target.closest("[data-go]");
  if (!ctl) return;
  if (ctl.dataset.go === "clips") return act(ctl, goClips);
  $("#recordings").closest(".win").scrollIntoView({ block: "start" });
  $("#recordings .proj.sel")?.focus({ preventScroll: true });
});

/* What stands in for a video or a list that is not there: why, and the button that helps. */
function waitingHtml(st, what) {
  const step = st?.status === "stopped" ? st.stopped_step : failedStep(st), at = step ? ` at ${stepTitle(step)}` : "";
  const again = (text) => html`<div class="row"><button class="btn small" data-act="rerun" data-slug="${st.slug}" data-step="${step || "ingest"}">${text}</button></div>`;
  const note = str(st?.steps?.[step]?.error) || str(st?.note);
  if (st?.status === "running") return html`<p class="state busy">&gt; ${what} — working on ${stepTitle(st.current_step) || "it"} _</p>`;
  if (st?.status === "queued") return html`<p class="state">&gt; ${what} — waiting in the queue _</p>`;
  if (st?.status === "stopping") return html`<p class="state">&gt; ${what} — stopping _</p>`;
  if (st?.status === "stopped") return html`<div class="state"><p>&gt; ${what} — stopped by you${at} _</p>${again("RESUME ▶")}</div>`;
  if (st?.status === "error") return html`<div class="state bad"><p>&gt; ${what} — it failed${at}${note && `: ${note}`} _</p>${again("TRY AGAIN ↻")}</div>`;
  return html`<p class="state">&gt; ${what}${st?.status === "rejected" ? " — rejected" : " — watch the pipeline"} _</p>`;
}
const failedHtml = () => html`<div class="state bad"><p>&gt; could not load this: ${problem} _</p><div class="row"><button class="btn small" data-act="reload">TRY AGAIN ↻</button></div></div>`;

const shownHtml = (plot) => html`${many() && html`<p class="shown"><b>SHOWING PLOT ${plot.n}</b><span>${plot.title}</span></p>`}`;
function playerHtml(reel, st, plot) {
  if (!CLIP) return problem ? failedHtml() : html`<p class="state">&gt; loading… _</p>`;
  if (plot?.status === "held") return html`<div class="state novideo"><p>&gt; ${many() ? `plot ${plot.n}` : "this clip"} has no video: its ending is weak, so it was not rendered${plot.weak_reason && `. ${plot.weak_reason}`} _</p>
    <div class="row"><button class="btn small red" data-act="render-plot" data-plot="${plot.id}">RENDER ANYWAY ▶</button></div></div>`;
  if (!reel) return waitingHtml(plot ? { status: plot.status } : DET[view.clip]?.state, plot ? "not rendered yet" : "no plots yet");
  if (!st) return problem ? failedHtml() : html`<p class="state">&gt; loading… _</p>`;
  if (st.steps?.render?.status !== "done") return waitingHtml(st, "not rendered yet");
  return html`<video controls playsinline preload="metadata" aria-label="${many() ? `plot ${plot.n}` : "the reel"}" src="${fileUrl(reel, `render/${reel}.mp4`)}&t=${st.steps.render.ended}"></video>`;
}
function actionsHtml(reel, st, plot) {
  const folder = (slug) => html`<button class="btn" id="openFolder" data-act="open" data-slug="${slug}" data-what="project_folder">OPEN FOLDER</button>`;
  if (!CLIP) return html``;
  // nothing planned: the recording itself can be put aside (a plot that is only held needs no rejecting)
  if (!reel || !st) return html`<div class="row">${!reel && !plot && !busyClip(view.clip).length && html`<button class="btn ghost" id="reject" data-act="reject" data-slug="${view.clip}">REJECT</button>`}${folder(reel || view.clip)}</div>`;
  const rendered = st.steps?.render?.status === "done", busy = BUSY.includes(st.status), it = many() && ` PLOT ${plot.n}`;
  return html`<div class="row">
      ${st.status === "approved"
        ? html`<button class="btn" id="unapprove" data-act="unapprove" data-slug="${reel}" title="take it off the post planner and back to review">UNAPPROVE${it} ↺</button>`
        : html`<button class="btn red" id="approve" data-act="approve" data-slug="${reel}" ${raw(rendered && !busy ? "" : "disabled")}>APPROVE${it} ✓</button>`}
      <button class="btn ghost" id="reject" data-act="reject" data-slug="${reel}">REJECT${it}</button>
      <button class="btn" id="openKd" data-act="open" data-slug="${reel}" data-what="kdenlive">OPEN${it} IN KDENLIVE</button>
      ${folder(reel)}
      ${rendered && html`<a class="btn" id="download" download href="/api/projects/${enc(reel)}/download" title="save this reel on this device">DOWNLOAD${it} ⤓</a>`}
    </div>`;
}

// ---- the plots of a clip: what is different between them reads at full strength, what is the same is grey
const GOALS = { journey: "FOLLOW MY JOURNEY", learn: "LEARN", try: "TRY SOMETHING" };
const quote = (t) => (t ? `“${t}”` : "—");
const openPlans = new Set();                     // "clip/id" of the plots whose full plan is unfolded
function plotsHtml() {
  if (!CLIP) return html``;
  const { plots } = CLIP, busy = busyClip(view.clip).length > 0;
  if (!plots.length) return html`${CLIP.legacy && html`<p class="hint">&gt; made before plots existed${DET[theReel()]?.state.steps?.render?.status === "done" && ": this reel has one version"}. RE-RUN FROM HERE on PLOT makes plots for it _</p>`}`;
  const same = (of) => many() && plots.every((p) => of(p).toLowerCase() === of(plots[0]).toLowerCase()) && "same";
  const goal = same((p) => p.goal), hook = same((p) => p.hook.text), end = same((p) => p.ending), length = same((p) => String(Math.round(p.seconds)));
  const middle = (p) => p.middle.map((m) => m.point || m.text).join(" → ");
  const approved = plots.some((p) => p.status === "approved");
  return html`<h2>${many() ? "Plots" : "Plot"} ${many() && html`<span class="red">${plots.length} versions</span>`}</h2>
    ${many() && html`<p class="hint">&gt; pick one to watch it: each plot is its own video, nothing is made again _</p>`}
    ${plots.every((p) => p.status === "held") && html`<p class="allweak"><b>NO VIDEO YET.</b> ${many() ? "Every plot has a weak ending" : "The plot has a weak ending"}, so nothing was rendered. Record a suggested line and run the new take, or render one anyway.</p>`}
    <div class="plots" role="radiogroup" aria-label="Plots of this clip">${plots.map((p) => {
      const on = p.id === view.plot, key = `${view.clip}/${p.id}`, job = p.reel && busyIn((x) => x.slug === p.reel);
      return html`<article class="plot ${on && "sel"} ${p.weak && "weak"}" data-plot="${p.id}">
        <label><input type="radio" name="plot" value="${p.id}" ${raw(on ? "checked" : "")}>
          <span class="top"><b class="no">PLOT ${p.n}</b><span class="goal ${goal}">${GOALS[p.goal] || p.goal.toUpperCase()}</span><span class="len ${length}">${Math.round(p.seconds)}s</span></span>
          <span class="t">${p.title}</span></label>
        <div class="tags">${chip(p.status)}${p.weak && html`<em class="chip weakmark">WEAK ENDING</em>`}${p.reel in DRAFTS && html`<em class="chip">CAPTION NOT SAVED</em>`}${job && stopBtn(job, `plot ${p.n}`)}</div>
        <dl><dt>HOOK</dt><dd class="${hook}">${quote(p.hook.text)} <small>${p.hook.kind}${p.hook.seconds > 0 && ` · ${p.hook.seconds.toFixed(0)}s`}${p.hook.kind === "preview" && " · plays in full later"}</small></dd>
          ${p.middle.length > 0 && html`<dt>MIDDLE</dt><dd class="${same(middle)}">${middle(p)}</dd>`}
          <dt>ENDING</dt><dd class="${end}">${quote(p.ending)}</dd>
          ${p.cta && html`<dt>THEN</dt><dd class="${same((x) => x.cta)}">${quote(p.cta)}</dd>`}</dl>
        ${p.note && html`<p class="note">! ${p.note}</p>`}
        ${p.weak && html`<div class="weakbox"><p><b>WHY WEAK</b> ${p.weak_reason || "the ending does not answer the hook"}</p>
          ${p.suggested_line && html`<p><b>RECORD THIS LINE</b> ${quote(p.suggested_line)} <button class="btn small" data-act="copy-line" data-plot="${p.id}" aria-label="Copy the line for plot ${p.n}">COPY</button></p>`}
          ${p.status === "held" && html`<button class="btn small red" data-act="render-plot" data-plot="${p.id}" aria-label="Render plot ${p.n} anyway">RENDER ANYWAY ▶</button>`}</div>`}
        <details data-key="${key}" ${raw(openPlans.has(key) ? "open" : "")}><summary aria-label="full plan of plot ${p.n}">full plan</summary>
          ${p.why && html`<p>${p.why}</p>`}
          ${p.middle.some((m) => m.text) && html`<ol>${p.middle.map((m) => html`<li>${m.point && html`<b>${m.point}</b> `}${m.text && quote(m.text)}</li>`)}</ol>`}
          ${p.pace && html`<p>${num(p.pace.cuts_per_10s).toFixed(1)} cuts per 10 s · a shot lasts ${num(p.pace.median_shot).toFixed(1)} s (median)</p>`}</details>
      </article>`;
    })}</div>
    <div class="row"><button class="btn small" data-act="replan" ${raw(approved || busy ? "disabled" : "")}
      title="${approved ? "a plot is approved: unapprove it first" : busy ? "wait until this clip is finished, or stop it" : "plan this clip again; the plots above are replaced"}">PLAN NEW PLOTS ↻</button></div>`;
}

function cutsHtml(st, plot) {
  const json = CUTS[st.slug].data, cuts = readCuts(json), secs = (t) => num(t).toFixed(1);
  const file = artifact(st, "cut", "cuts.json"), step = stepTitle("cut");
  return cuts ? html`<h2>Cuts <span class="red">${cuts.D.toFixed(0)}s → ${cuts.kept.toFixed(0)}s</span></h2>
      <div class="cutbar">${cuts.removed.map((r) => html`<span class="${r.kind}" style="left:${(r.start / cuts.D) * 100}%;width:${Math.max(((r.end - r.start) / cuts.D) * 100, 0.25)}%" title="${secs(r.start)}–${secs(r.end)}s · ${r.reason}${r.text && ` · “${r.text}”`}"></span>`)}</div>
      <div class="legend"><span><b class="content"></b>content</span><span><b class="filler"></b>filler</span><span><b class="pause"></b>pause</span><span>hover for reasons</span></div>
      <ul class="cutlist">${cuts.removed.filter((r) => r.kind === "content").map((r) => html`<li><b>${secs(r.start)}s</b> ${r.reason}<br><span class="hint">“${r.text}”</span></li>`)}</ul>
      <p class="hint">&gt; to override${many() && ` plot ${plot.n}`}: edit <code>${file}</code> (force_keep / llm_removed, set locked:true) and re-run from ${step} _</p>`
    : html`${json !== undefined && html`<p class="hint">&gt; <code>${file}</code> could not be read — fix the file or re-run from ${step} _</p>`}`;
}

// ---- a recording: the clips found in it
const mmss = (t) => `${Math.floor(num(t) / 60)}:${String(Math.floor(num(t) % 60)).padStart(2, "0")}`;
const GROUPS = [["ready to review", ["awaiting_review"]], ["still working", BUSY], ["failed", ["error"]], ["stopped", ["stopped"]],
  ["with weak endings, not rendered", ["held"]], ["approved", ["approved"]], ["rejected", ["rejected"]]];
function clipsHtml() {
  const st = DET[view.rec]?.state || project(view.rec), rec = RECS.find((r) => r.slug === view.rec);
  if (!REC) return problem ? failedHtml() : html`<p class="state">&gt; loading… _</p>`;
  if (!REC.clips.length) return html`<div data-for="${view.rec}">${BUSY.concat("error", "stopped").includes(st?.status) ? waitingHtml(st, "no clips yet")
    : html`<p class="state">&gt; no topic long enough for a reel _</p>`}</div>`;
  // 360 footage has no normalized video (it is never stitched as a whole): its parts are previewed by sound
  const norm = fileUrl(view.rec, artifact(st || {}, "ingest", "normalized.mp4") || artifact(st || {}, "ingest", "sound.m4a") || "missing/normalized.mp4");
  const made = REC.clips.filter((c) => c.slug), left = REC.clips.filter((c) => !c.slug);
  const about = (c) => html`<div class="m">${num(c.raw) > 0 && `${Math.round(num(c.raw))}s raw`}${c.pieces.length > 0 && " · "}${c.pieces.map(([s, e], i) => html`${i > 0 && " + "}<a href="${norm}#t=${num(s).toFixed(1)},${num(e).toFixed(1)}" target="_blank" rel="noopener" title="preview this part">${mmss(s)}–${mmss(e)}</a>`)}</div>`;
  const plots = (c) => num(c.plot_count) > 0 && html`<span>${c.status === "held" ? "weak endings: open it to decide" : `${num(c.ready_count)} of ${c.plot_count} plot${c.plot_count > 1 ? "s" : ""} ready`}</span>`;
  const counts = GROUPS.map(([name, of]) => [made.filter((c) => of.includes(c.status)).length, name]).filter(([n]) => n);
  return html`<div class="rec-view" data-for="${view.rec}"><h2>Clips <span class="red">${made.length} made${num(REC.duration) > 0 && ` from ${mmss(REC.duration)}`}</span></h2>
    ${problem && failedHtml()}
    <p class="counts">${counts.map(([n, name], i) => html`${i > 0 && " · "}<b>${n}</b> ${name}`)}</p>
    <ul class="cliplist">${made.map((c) => html`<li class="clip made" data-open="${c.slug}">
      <div><button class="t" data-act="goto" data-slug="${c.slug}">${projTitle(project(c.slug) || c)} ▸</button>
        <div class="tags">${chip(c.status || "missing")}${plots(c)}${stopBtn(busyClip(c.slug), c.title)}</div>
        ${about(c)}</div></li>`)}</ul>
    ${left.length > 0 && html`<h2>Not made <span class="red">${left.length} more found</span></h2>
    <p class="hint">&gt; tick the ones you want and press MAKE SELECTED _</p>
    <ul class="cliplist">${left.map((c) => html`<li class="clip">
      <label><input type="checkbox" value="${c.index}" aria-label="make clip: ${c.title}">
        <span class="score" title="how strong the topic is, out of 10">${Math.round(num(c.score))}</span></label>
      <div><div class="t">${c.title}</div>${about(c)}<div class="m">${c.reason}</div></div></li>`)}</ul>`}
    <div class="row">${left.length > 0 && html`<button class="btn red" data-act="make-clips">MAKE SELECTED</button>`}
      <button class="btn" id="openFolder" data-act="open" data-what="project_folder">OPEN FOLDER</button></div></div>`;
}

/* The slug an action gets is the one written on the pressed button when it was drawn, together
   with the video and the plot number beside it. */
const plotName = (slug) => { const p = CLIP?.plots.find((x) => x.reel === slug); return many() && p ? `plot ${p.n}` : ""; };
async function saveCaption(slug, quiet) {
  const box = $("#caption"), text = box.dataset.slug === slug ? box.value : DRAFTS[slug] ?? DET[slug]?.caption ?? "";
  await api(`/api/projects/${enc(slug)}/caption`, { text });
  fresh(`detail:${slug}`)();                     // an answer that was already on its way has the old caption
  if (DET[slug]) DET[slug].caption = text;
  if (DRAFTS[slug] === text) delete DRAFTS[slug];
  renderReview();
  if (!quiet) toast(`${plotName(slug)} caption saved`.trim());
}
async function copyText(text) {
  if (navigator.clipboard) return navigator.clipboard.writeText(text);
  const box = Object.assign(document.createElement("textarea"), { value: text });      // plain http on a LAN address has no clipboard API
  document.body.append(box); box.select(); document.execCommand("copy"); box.remove();
}
const REVIEW_ACTIONS = {
  async approve(slug) {
    const name = plotName(slug) || "this reel", other = CLIP?.plots.find((p) => p.status === "approved" && p.reel !== slug);
    if (other && !confirm(`Plot ${other.n} of this clip is already approved. Approve ${name} as well? Both go on the post planner.`)) return;
    await saveCaption(slug, true);
    await api(`/api/projects/${enc(slug)}/approve`, {});
    toast(`${name === "this reel" ? "" : `${name} `}approved → Finished/ and the post planner`);
    await openIn(`/api/projects/${enc(slug)}/open`, { what: "finished_folder" });
  },
  async unapprove(slug) {
    if (!confirm(`Unapprove ${plotName(slug) || "this reel"}? It comes off the post planner and goes back to review.`)) return;
    await api(`/api/projects/${enc(slug)}/unapprove`, {}); toast("unapproved - off the calendar");
  },
  async reject(slug) {
    const name = plotName(slug), note = prompt(`What's wrong${name && ` with ${name}`}? (saved to the project notes)`);
    if (note === null) return;                   // Cancel means cancel
    await api(`/api/projects/${enc(slug)}/reject`, { note }); toast(`${name} rejected`.trim());
  },
  open: (slug, ctl) => openIn(`/api/projects/${enc(slug)}/open`, { what: ctl.dataset.what }),
  "save-caption": () => saveCaption($("#caption").dataset.slug),
  async "copy-caption"() { await copyText($("#caption").value); toast("caption copied"); },
  async "copy-line"(_slug, ctl) { await copyText(CLIP.plots.find((p) => p.id === +ctl.dataset.plot).suggested_line); toast("line copied"); },
  async "render-plot"(_slug, ctl) {
    const p = CLIP.plots.find((x) => x.id === +ctl.dataset.plot);
    await api(`/api/clips/${enc(view.clip)}/plots/${p.id}/render`, {});
    toast(`plot ${p.n} queued`); await loadState();
  },
  async replan() {
    if (!confirm("Plan this clip again? The plots shown here and their videos are replaced by new ones.")) return;
    await api(`/api/clips/${enc(view.clip)}/replan`, {}); toast("planning new plots"); await loadState();
  },
  async rerun(slug, ctl) { await api(`/api/projects/${enc(slug)}/rerun`, { step: ctl.dataset.step }); toast("queued again"); await loadState(); },
  async "make-clips"(slug) {
    const indices = [...document.querySelectorAll("#reviewBody .cliplist input:checked")].map((x) => +x.value);
    if (!indices.length) return toast("tick at least one clip");
    await api(`/api/projects/${enc(slug)}/clips`, { indices }); toast(`making ${indices.length} clip(s)`);
  },
  goto: (slug) => goClip(slug),
  reload: () => loadState(),
};
$("#reviewBody").addEventListener("click", (e) => {
  if (onStop(e)) return;
  const ctl = e.target.closest("[data-act]"), slug = ctl?.dataset.slug || e.target.closest("[data-for]")?.dataset.for;
  if (ctl) return act(ctl, () => REVIEW_ACTIONS[ctl.dataset.act](slug, ctl));
  if (e.target.closest("a, input, label, summary, textarea")) return;
  // the whole card is the target, for a thumb: the clip opens, the plot is shown (not while selecting its text)
  const clip = e.target.closest("[data-open]"), plot = e.target.closest(".plot");
  if (String(getSelection())) return;
  if (clip) act(clip, () => goClip(clip.dataset.open));
  if (plot && !e.target.closest("details")) { $("input", plot).checked = true; showPlot(+plot.dataset.plot); showPlayer(); }
});
const showPlayer = () => { if ($("#rvPlayer").getBoundingClientRect().bottom < 200) $("#rvShown").scrollIntoView({ block: "start" }); };
$("#reviewBody").addEventListener("change", (e) => { if (e.target.matches("input[name=plot]")) showPlot(+e.target.value); });
$("#reviewBody").addEventListener("pointerup", (e) => {      // picked by hand, not with the arrow keys: go and see it
  if (e.target.closest(".plot label")) setTimeout(showPlayer, 60);
});
$("#reviewBody").addEventListener("toggle", (e) => {
  const { key } = e.target.dataset;
  if (key) { if (e.target.open) openPlans.add(key); else openPlans.delete(key); }
}, true);                                        // toggle does not bubble

// ---------------------------------------------------------------- left column actions
$("#inbox").addEventListener("click", (e) => {
  const ctl = e.target.closest("[data-run]");
  if (ctl) act(ctl, async () => {
    const r = await api("/api/run", { files: [ctl.dataset.run] });
    if (!r.started.length) toast("already queued"); else { setView(r.started[0]); toast("queued"); }
    await loadState();
  });
});
$("#recordings").addEventListener("click", (e) => {
  if (onStop(e)) return;                         // STOP is not "select this recording"
  const ctl = e.target.closest("[data-slug]");
  if (ctl) act(ctl, () => select(ctl.dataset.slug));
});
$("#runAll").addEventListener("click", (e) => act(e.currentTarget, async () => {
  const r = await api("/api/run", {});
  if (!r.started.length) return toast("inbox is empty");
  setView(r.started[0]); toast(`queued ${r.started.length} video(s)`); await loadState();
}));
$("#openInbox").addEventListener("click", (e) => act(e.currentTarget, () => openIn("/api/open_inbox", {})));

// ---------------------------------------------------------------- upload: videos from this device into the Inbox
// One file at a time (a phone on Wi-Fi sends one big video better than three at once), each with
// its progress and a cancel button. The page checks type and size before sending: a server that
// refuses a big upload half way can only drop the connection, and then there is no reason to show.
const UP = { items: [], busy: false, xhr: null };
const megabytes = (n) => (n >= 1024 ** 3 ? `${(n / 1024 ** 3).toFixed(1)} GB` : `${Math.max(1, Math.round(n / 1024 ** 2))} MB`);
function uploadProblem(file) {
  const ext = Array.isArray(S.upload?.ext) ? S.upload.ext : [], max = num(S.upload?.max_bytes);
  if (ext.length && !ext.some((e) => file.name.toLowerCase().endsWith(e))) return `not a video ReelStudio can read (${ext.map((e) => e.slice(1)).join(", ")})`;
  if (!file.size) return "the file is empty";
  if (max && file.size > max) return `too big (${megabytes(file.size)}; the limit is ${megabytes(max)})`;
  return "";
}
function sendFile(u) {
  return new Promise((resolve, reject) => {
    const xhr = UP.xhr = new XMLHttpRequest();
    xhr.open("POST", `/api/inbox/upload?name=${encodeURIComponent(u.file.name)}`);
    xhr.upload.onprogress = (e) => { if (e.lengthComputable) { u.pct = e.loaded / e.total; uploadTick(); } };
    xhr.onload = () => {
      let data = null;
      try { data = JSON.parse(xhr.responseText); } catch { /* not JSON */ }
      if (xhr.status >= 200 && xhr.status < 300 && data?.name) return resolve(data);
      const d = data?.detail;
      reject(new Error(typeof d === "string" ? d : `the upload failed (${xhr.status})`));
    };
    xhr.onerror = () => reject(new Error("the upload was interrupted - is ReelStudio still reachable?"));
    xhr.onabort = () => reject(new Error("cancelled"));
    xhr.send(u.file);
  });
}
function uploadTick() {                          // progress touches two nodes, not the whole list
  const u = UP.items[0], row = $("#uploads .upload");
  if (!u || !row) return;
  $("progress", row).value = Math.round(u.pct * 100);
  $(".pct", row).textContent = `${Math.round(u.pct * 100)}%`;
}
function drawUploads() {
  setHtml($("#uploads"), html`${UP.items.map((u, i) => html`<div class="upload">
    <span class="name" title="${u.file.name}">${u.file.name}</span><span class="pct">${i ? "waiting" : "0%"}</span>
    <button class="btn small" data-cancel="${i}" aria-label="cancel upload of ${u.file.name}">✕</button>
    <progress max="100" value="0" aria-label="upload of ${u.file.name}"></progress></div>`)}`);
  uploadTick();
}
async function pumpUploads() {                   // never throws: every outcome is a toast
  if (UP.busy) return;
  UP.busy = true;
  let sent = 0;
  while (UP.items.length) {
    const u = UP.items[0];
    drawUploads();
    try { const r = await sendFile(u); sent++; toast(`uploaded: ${r.name}`); }
    catch (e) { toast(u.cancelled ? `cancelled: ${u.file.name}` : `${u.file.name}: ${e.message}`, !u.cancelled); }
    UP.xhr = null;
    UP.items.shift();
  }
  UP.busy = false;
  drawUploads();
  if (sent) loadState().catch(() => {});
}
function queueUploads(files) {
  for (const file of files) {
    const why = uploadProblem(file);
    if (why) toast(`${file.name}: ${why}`, true); else UP.items.push({ file, pct: 0, cancelled: false });
  }
  pumpUploads();
}
$("#uploadBtn").addEventListener("click", () => $("#uploadPick").click());
$("#uploadPick").addEventListener("change", (e) => { queueUploads([...e.target.files]); e.target.value = ""; });   // the same file can be picked again
$("#uploads").addEventListener("click", (e) => {
  const ctl = e.target.closest("[data-cancel]");
  if (!ctl) return;
  const i = Number(ctl.dataset.cancel), u = UP.items[i];
  if (!u) return;
  if (i === 0 && UP.xhr) { u.cancelled = true; UP.xhr.abort(); } else { UP.items.splice(i, 1); drawUploads(); toast(`cancelled: ${u.file.name}`); }
});
addEventListener("beforeunload", (e) => { if (UP.items.length) e.preventDefault(); });      // leaving would lose the upload

// ---------------------------------------------------------------- live events from the server
let refreshTimer = null;
const refreshSoon = () => { clearTimeout(refreshTimer); refreshTimer = setTimeout(() => loadState().catch(() => {}), 400); };
const EVENTS = {
  gpu: drawGpu,
  io: onIo,
  toast: (ev) => toast(ev.text),
  inbox: () => refreshSoon(),                    // a video arrived from another device
  renamed(ev) {
    for (const k of ["rec", "clip"]) if (view[k] === ev.old) view[k] = ev.new;
    for (const known of [DET, DRAFTS, PICKED, CUTS]) if (ev.old in known) { known[ev.new] = known[ev.old]; delete known[ev.old]; }
    if (DET[ev.new]) DET[ev.new].state = { ...DET[ev.new].state, slug: ev.new };
    if (liveSlug === ev.old) liveSlug = ev.new;
    toast(`renamed: ${ev.title}`); refreshSoon();
  },
  split_done(ev) { toast(`${ev.children?.length ?? 0} clip(s) queued`); refreshSoon(); },
  log(ev) { if (DET[ev.slug]) appendLog(ev.slug, ev.step, ev.line); },
  step(ev) {
    const known = DET[ev.slug];
    if (!known) return;
    (known.state.steps ||= {})[ev.step] = ev.data || {};
    if (stepOwner(ev.step) === ev.slug) S.steps.forEach((x, i) => { if (x.name === ev.step) renderStep(x, i); });
  },
  project(ev) {
    if (DET[ev.slug] && ev.state) { sameReel(ev.slug, ev.state); DET[ev.slug].state = ev.state; renderAll(); }
    refreshSoon(); EVENTS.planner();             // an approval or rejection changes the calendar too
  },
  planner() { dispatchEvent(new Event("reelstudio:planner")); },      // planner.js listens
  review_ready(ev) { toast(`ready for review: ${projTitle(project(ev.slug) || ev)}`); refreshSoon(); },
};
function connect(again = false) {
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  ws.onopen = () => { if (again) refreshSoon(); };            // catch up on what we missed while away
  ws.onmessage = (m) => {
    let ev = null;
    try { ev = JSON.parse(m.data); } catch { return; }
    EVENTS[ev?.type]?.(ev);
  };
  ws.onclose = () => setTimeout(() => connect(true), 1500);
}

function drawGpu(g) {
  if (!(g?.total > 0)) return;
  const pct = num(g.used) / g.total;
  setHtml($("#gpu"), html`VRAM <span class="meter"><div></div></span> <span class="num"></span> <span class="util"></span>`);
  $("#gpu .meter").classList.toggle("hot", pct > 0.85);
  $("#gpu .meter div").style.width = `${Math.min(pct, 1) * 100}%`;
  $("#gpu .num").textContent = `${(num(g.used) / 1024).toFixed(1)}/${(g.total / 1024).toFixed(0)}GB`;
  $("#gpu .util").textContent = typeof g.util === "number" ? `· ${g.util}%` : "";
}
function clock() {
  $("#clock").textContent = new Date().toLocaleString([], { weekday: "short", hour: "numeric", minute: "2-digit" });
}

// ---------------------------------------------------------------- live view (a native <dialog>:
// the browser moves focus in, keeps it in, closes on Escape and gives focus back to the opener)
let liveSlug = null, liveStep = null, liveCalls = [];
const ioCount = {};   // live "thinking 12.3k chars" counter on the card
const live = $("#live");
async function openLive(step) {
  const slug = stepOwner(step);
  if (!slug) return toast("this plot is not rendered: the step has not run");
  liveSlug = slug; liveStep = step; liveCalls = [];
  $("#liveTitle").textContent = `LIVE · ${(S.steps.find((x) => x.name === step)?.title || step).toUpperCase()}`;
  $("#liveActivity").textContent = "…"; drawCalls();
  if (!live.open) live.showModal();
  const r = await api(`/api/projects/${encodeURIComponent(liveSlug)}/io/${encodeURIComponent(step)}`);
  if (liveStep !== step || liveSlug !== slug) return;
  liveCalls = (r.calls || []).map((c) => ({ ...c, done: true }));
  const st = DET[slug]?.state?.steps?.[step] || {};
  $("#liveActivity").textContent = r.activity || (st.status === "running" ? "working" : st.status || "idle");
  drawCalls();
}
live.addEventListener("close", () => { liveStep = null; });
live.addEventListener("click", (e) => { if (e.target === live) live.close(); });       // the backdrop
$("#liveClose").addEventListener("click", () => live.close());

function callHtml(c, i) {
  const image = c.image && liveSlug ? String(c.image).split(`/${liveSlug}/`).pop() : null;
  return html`<article class="call" data-i="${i}">
    <div class="call-head"><span>#${i + 1}</span><span>${c.model}</span>${c.think === false && html`<span>no-think</span>`}
      <span class="when ${!c.done && "spin"}">${c.error ? `ERROR ${c.error}` : c.done ? (typeof c.seconds === "number" ? `${c.seconds.toFixed(1)}s` : "") : "streaming…"}</span></div>
    ${image && html`<img src="${fileUrl(liveSlug, image)}" alt="image sent to the model">`}
    <details><summary>prompt (${String(c.prompt || "").length.toLocaleString()} chars)</summary><pre>${c.prompt}</pre></details>
    <pre class="think">${c.think_text}</pre>
    <pre class="output">${c.output}</pre></article>`;
}
function drawCalls() {
  const box = $("#liveCalls");
  setHtml(box, liveCalls.length ? html`${liveCalls.map(callHtml)}` : html`<p class="hint">&gt; no model calls in this step (yet) _</p>`);
  box.lastElementChild?.scrollIntoView({ block: "end" });
}
function onIo(ev) {
  // keep the step card's activity line fresh even when the live view is closed
  const line = ev.slug && ev.slug === stepOwner(ev.step) ? card(ev.step)?.querySelector(".activity") : null;
  const text = String(ev.text ?? "");
  if (line) {
    const k = `${ev.slug}:${ev.step}`;
    if (ev.kind === "status") line.textContent = text;
    if (ev.kind === "call_start") ioCount[k] = { think: 0, output: 0, model: String(ev.call?.model || "").split(/[:/]/).pop() };
    if ((ev.kind === "think" || ev.kind === "output") && ioCount[k]) {
      const c = ioCount[k]; c[ev.kind] += text.length;
      const kc = (n) => (n >= 1000 ? `${(n / 1000).toFixed(1)}k` : n);
      line.textContent = c.output ? `${c.model} writing answer · ${kc(c.output)} chars` + (c.think ? ` (after ${kc(c.think)} chars of thinking)` : "")
        : `${c.model} thinking · ${kc(c.think)} chars`;
    }
  }
  if (ev.slug !== liveSlug || ev.step !== liveStep) return;
  if (ev.kind === "status") { $("#liveActivity").textContent = text; return; }
  if (ev.kind === "call_start") { liveCalls.push({ ...ev.call, think_text: "", output: "", done: false }); liveCalls = liveCalls.slice(-60); drawCalls(); return; }
  const c = liveCalls[liveCalls.length - 1];
  if (!c) return;
  if (ev.kind === "think" || ev.kind === "output") {
    const key = ev.kind === "think" ? "think_text" : "output";
    c[key] += text;
    const el = document.querySelector(`#liveCalls .call[data-i="${liveCalls.length - 1}"] .${ev.kind}`);
    if (el) { el.textContent = c[key]; el.scrollTop = el.scrollHeight; }
  }
  if (ev.kind === "call_end") { Object.assign(c, ev.info, { done: true }); drawCalls(); }
}

// ---------------------------------------------------------------- setup problems banner
// What is missing on this machine (GET /api/doctor) - shown once at start, with the fix.
function showProblems(fails) {
  document.getElementById("doctor")?.remove();
  if (!fails.length) return;
  const el = document.createElement("div");
  el.id = "doctor"; el.className = "doctor"; el.setAttribute("role", "alert");
  setHtml(el, html`<b>SETUP: ${fails.length} PROBLEM${fails.length > 1 && "S"}</b>
    <button class="close" aria-label="hide setup problems">✕</button>
    <ul>${fails.map((c) => html`<li><b>${c.name}</b> — ${c.detail}${c.fix && html`<br><span class="fix">fix: ${c.fix}</span>`}</li>`)}</ul>
    <p class="hint">&gt; full check in a terminal: ./launch.sh --doctor _</p>`);
  $(".close", el).addEventListener("click", () => el.remove());
  document.body.prepend(el);
}

// ---------------------------------------------------------------- start
window.addEventListener("unhandledrejection", (e) => { e.preventDefault(); toast(e.reason?.message || String(e.reason), true); });
loadState()
  .then(async () => { MODELS = await api("/api/models"); S.steps.forEach(renderStep); })
  .catch((e) => showProblems([{ name: "ReelStudio", detail: e.message, fix: "" }]));
api("/api/doctor").then((d) => showProblems(d.checks.filter((c) => c.level === "fail"))).catch(() => {});
connect();
api("/api/gpu").then(drawGpu).catch(() => {});   // after this, live updates arrive over the websocket
clock(); setInterval(clock, 15000);
setInterval(() => loadState(false).catch(() => {}), 5000);
