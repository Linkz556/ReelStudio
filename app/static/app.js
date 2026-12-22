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
const setHtml = (el, h) => { if (el._html !== h.raw) el.innerHTML = el._html = h.raw; };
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
let selected = null;
let detail = null;           // {state, logs, caption} of the selected project
let reviewFor = null;        // what the review panel currently shows (see reviewKey)
let captionBase = "";        // the caption as last loaded or saved: anything else in the box is a draft
const BUSY = ["running", "queued", "stopping"];
const label = (status) => String(status || "").replace("_", " ");

async function loadState() {
  S = await api("/api/state");
  if (!S.projects.some((p) => p.slug === selected)) setSelected(S.projects[0]?.slug ?? null);
  buildSteps(); renderLists();
  await loadDetail();
}
async function loadDetail() {
  const slug = selected;
  const d = slug ? await api(`/api/projects/${encodeURIComponent(slug)}`) : null;
  if (slug !== selected) return;                // the user moved on while we waited
  detail = d;
  renderHead(); S.steps.forEach(renderStep); await renderReview();
}
/* Every change of the selected project goes through here: `detail` (state + caption of the
   selected project) and the review panel belong to ONE project, so both are dropped the moment
   another one is selected. Setting `selected` alone once let a "project" event for the new project
   write its state into the old project's detail - the caption box then showed (and SAVE would have
   stored) the previous project's caption. */
function setSelected(slug) {
  if (slug === selected) return false;
  selected = slug; detail = null; reviewFor = null;
  return true;
}
function select(slug) {
  if (!setSelected(slug)) return;
  renderLists();
  return loadDetail();
}

// ---------------------------------------------------------------- left column
function projTitle(st) {
  if (st.title) return st.title.split(":").pop().trim() || st.title;
  return String(st.slug).replace(/^\d{4}-\d{2}-\d{2}[-_]/, "").replace(/-/g, " ");
}
function projDate(st) {
  const d = new Date(num(st.created) * 1000);
  return d.toLocaleDateString([], { weekday: "short", year: "numeric", month: "short", day: "numeric" }).toUpperCase();
}
/* The STOP button beside the status of a project that is running or queued. A waiting project
   stops on one click; a running one asks first (STOP? for 3 s) because the step in progress is
   thrown away. STOPPING… stays until the server says it has let go (status "stopped").
   STOP[slug] is "confirm" or "stopping"; the button's text is drawn from it, so a re-render
   of the list in between changes nothing. */
const STOP = {}, STOP_CONFIRM_MS = 3000;
const stopPhase = (p) => (p.status === "stopping" || STOP[p.slug] === "stopping" ? "stopping" : STOP[p.slug] === "confirm" ? "confirm" : "");
const stopBtn = (p) => BUSY.includes(p.status) && html`<button class="btn small stop ${stopPhase(p)}" data-stop="${p.slug}"
  aria-label="${stopPhase(p) === "confirm" ? "Really stop" : "Stop"} ${projTitle(p)}" title="${p.status === "queued" ? "take it out of the queue" : "stop this run - the step in progress is thrown away"}"
  ${raw(stopPhase(p) === "stopping" ? "disabled" : "")}>${{ stopping: "STOPPING…", confirm: "STOP?" }[stopPhase(p)] || "STOP"}</button>`;
const drawStops = () => { renderLists(); renderHead(); };
async function stopClick(slug) {
  const p = S.projects.find((x) => x.slug === slug);
  if (!p || stopPhase(p) === "stopping") return;
  if (p.status === "running" && STOP[slug] !== "confirm") {
    STOP[slug] = "confirm"; drawStops();
    setTimeout(() => { if (STOP[slug] === "confirm") { delete STOP[slug]; drawStops(); } }, STOP_CONFIRM_MS);
    return;
  }
  STOP[slug] = "stopping"; drawStops();
  try {
    const r = await api(`/api/projects/${encodeURIComponent(slug)}/stop`, {});
    toast(r.status === "stopping" ? "stopping — the current step is letting go" : r.was === "queued" ? "taken out of the queue" : "stopped");
  } finally { delete STOP[slug]; await loadState().catch(() => {}); }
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
  setHtml($("#projects"), S.projects.length ? html`${S.projects.map((p) => html`<li>
      <button class="proj ${p.slug === selected && "sel"}" data-slug="${p.slug}" aria-current="${p.slug === selected}" title="${p.slug}">
        <span>${p.parent && html`<small class="kid">↳ CLIP ${num(p.clip_index) + 1}</small>`}${projTitle(p)}<small class="t">${p.kind === "source" && "LONG VIDEO · "}${projDate(p)}</small></span>
        <em class="chip ${p.status}">${label(p.status).toUpperCase()}</em></button>${stopBtn(p)}</li>`)}`
    : html`<li class="empty"><span class="hint">no projects yet</span></li>`);
}

// ---------------------------------------------------------------- pipeline
const THINK_DEFAULT = { split: false, cut: true, hooks: false, overlay_plan: true, overlay_check: false, post_caption: false };
const thinkOf = (step) => (S.settings.think || {})[step] ?? THINK_DEFAULT[step] ?? true;
const card = (step) => document.querySelector(`#pipeline .step[data-step="${CSS.escape(step)}"]`);
const modelName = (m) => m.replace("llamacpp:", "llama.cpp · ").replace("claude:", "Claude · ");

function renderHead() {
  const st = detail?.state, head = $("#projHead");
  head.dataset.slug = st?.slug ?? "";
  if (!st) return setHtml(head, html`<h1>NO PROJECT<span class="red">?</span></h1><p class="mono">&gt; pick a project or press RUN ALL _</p>`);
  const live = S.projects.find((p) => p.slug === st.slug) || st;      // the list's copy is never older
  const stepTitle = S.steps.find((x) => x.name === st.stopped_step)?.title;
  setHtml(head, html`<h1>${projTitle(st)}<span class="red">${st.status === "awaiting_review" ? "!" : st.status === "error" ? "?" : "."}</span></h1>
    <p class="date">${projDate(st)}</p>
    <p class="mono">&gt; ${st.source_name} · ${label(st.status)}${st.current_step && ` · ${st.current_step}`} _
      ${BUSY.includes(st.status) && stopBtn({ ...st, status: BUSY.includes(live.status) ? live.status : st.status })}
      <button class="btn small fold-all" data-act="fold-all">${openSet().size ? "COLLAPSE ALL ▲" : "EXPAND ALL ▼"}</button></p>
    ${st.status === "error" && st.note && html`<p class="mono why">&gt; stopped: ${st.note}</p>`}
    ${st.status === "stopped" && html`<p class="mono why">&gt; stopped by you${stepTitle && ` at ${stepTitle.toUpperCase()}`} _
      <button class="btn small" data-act="resume" data-step="${st.stopped_step || "ingest"}" title="run again from the step it was stopped at">RESUME ▶</button></p>`}`);
}

function buildSteps() {                          // the cards are built once; renderStep only updates them
  const box = $("#pipeline");
  if (box.children.length === S.steps.length) return;
  box.replaceChildren(...S.steps.map((s, i) => {
    const el = $("#stepTpl").content.firstElementChild.cloneNode(true);
    el.dataset.step = s.name;
    $(".num", el).textContent = String(i + 1).padStart(2, "0");
    $(".name", el).textContent = s.title.toUpperCase();
    $(".fold", el).setAttribute("aria-label", `${s.title}: show or hide details`);
    $(".model", el).setAttribute("aria-label", `${s.title}: model`);
    if (!s.kind) $(".model", el).remove();
    if (s.kind !== "llm" && s.kind !== "vision") $(".think", el).remove();
    return el;
  }));
}

function renderStep(s) {
  const el = card(s.name);
  if (!el) return;
  const st = detail?.state, d = st?.steps?.[s.name] || {};
  let status = d.status || "pending";
  // a step can only be running while its project is running (stale state after a stop/crash)
  if (status === "running" && !["running", "stopping"].includes(st?.status)) status = "error";
  const open = isOpen(s.name);
  el.className = `step ${status}${open ? "" : " folded"}`;
  $(".fold", el).setAttribute("aria-expanded", String(open));
  el.dataset.started = d.started || "";
  $(".status", el).textContent = statusText(status, d);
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
  setHtml($(".arts", el), html`${(st ? d.artifacts || [] : []).map((a) => {
    const url = fileUrl(st.slug, a.path);
    return /\.(png|jpe?g)$/i.test(a.path)
      ? html`<a href="${url}" target="_blank" rel="noopener" title="${a.label}"><img loading="lazy" src="${url}&t=${d.ended || ""}" alt="${a.label}"></a>`
      : html`<a href="${url}" target="_blank" rel="noopener">${a.label}</a>`;
  })}`);
  const log = $(".log", el), text = detail?.logs?.[s.name] || "";
  if (log.textContent !== text) { log.textContent = text; log.scrollTop = log.scrollHeight; }
  if (status === "running" || status === "error") log.classList.remove("collapsed");
  else if (!log.dataset.touched) log.classList.add("collapsed");
}

function appendLog(step, line) {                 // a log line touches its own <pre> and nothing else
  detail.logs[step] = (detail.logs[step] || "") + line + "\n";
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
    await api(`/api/projects/${encodeURIComponent(selected)}/rerun`, { step }); toast(`re-running from ${title}`);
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
const reviewKey = (st) => [st.slug, st.status, st.steps?.render?.ended, st.selected_hook,
  JSON.stringify(st.children || {}), st.steps?.split?.ended, st.steps?.cut?.ended, st.steps?.hooks?.ended].join(":");

async function renderReview() {
  const st = detail?.state, body = $("#reviewBody");
  if (!st) { reviewFor = null; body.className = "win-body"; return setHtml(body, html`<p class="hint">&gt; the finished reel shows up here _</p>`); }
  const key = reviewKey(st);
  if (key === reviewFor) return;
  reviewFor = key;
  const files = st.kind === "source" ? [loadJson(st, "split", "split.json")]
    : [loadJson(st, "cut", "cuts.json"), loadJson(st, "hooks", "hooks.json")];
  const [a, b] = await Promise.all(files);
  if (reviewFor !== key) return;                 // a newer project or state took over while we waited
  body.className = "win-body review";
  if (st.kind === "source") return setHtml(body, clipsHtml(st, a));
  // text typed into the caption box and not saved yet survives the rebuild
  const box = $("#caption", body), mine = body.firstElementChild?.dataset.for === st.slug;
  const draft = box && mine && box.value !== captionBase ? box.value : null;
  const focused = box && document.activeElement === box;
  setHtml(body, reviewHtml(st, a, b));
  captionBase = detail.caption ?? "";
  $("#caption", body).value = draft ?? captionBase;
  if (focused) $("#caption", body).focus();
}

function reviewHtml(st, cutsJson, hooksJson) {
  const rendered = st.steps?.render?.status === "done";
  const cuts = readCuts(cutsJson);
  const hooks = Array.isArray(hooksJson?.options) ? hooksJson.options.filter((h) => h && Number.isInteger(h.id)) : null;
  const secs = (t) => num(t).toFixed(1);
  return html`<div data-for="${st.slug}">
    ${rendered ? html`<video controls playsinline src="${fileUrl(st.slug, `render/${st.slug}.mp4`)}&t=${st.steps.render.ended}"></video>`
      : html`<p class="hint">&gt; not rendered yet — watch the pipeline _</p>`}
    <div class="row">
      ${st.status === "approved"
        ? html`<button class="btn" id="unapprove" data-act="unapprove" title="take it off the post planner and back to review">UNAPPROVE ↺</button>`
        : html`<button class="btn red" id="approve" data-act="approve" ${raw(rendered && !BUSY.includes(st.status) ? "" : "disabled")}>APPROVE ✓</button>`}
      <button class="btn ghost" id="reject" data-act="reject">REJECT</button>
      <button class="btn" id="openKd" data-act="open" data-what="kdenlive">OPEN IN KDENLIVE</button>
      <button class="btn" id="openFolder" data-act="open" data-what="project_folder">OPEN FOLDER</button>
      ${rendered && html`<a class="btn" id="download" download href="/api/projects/${encodeURIComponent(st.slug)}/download" title="save this reel on this device">DOWNLOAD ⤓</a>`}
    </div>
    ${hooks && html`<h2>Hook</h2><div class="hooks">${hooks.map((h) => html`
      <label class="hook ${h.id === st.selected_hook && "sel"}"><input type="radio" name="hook" value="${h.id}" ${raw(h.id === st.selected_hook ? "checked" : "")}>
      <div><div class="t">${h.card_text}</div>
      <div class="m">${h.angle}${h.spoken_text ? ` · opens with “${h.spoken_text}”` : " · natural opening"}</div>
      <div class="m">${h.why}</div></div></label>`)}</div>
      <p class="hint">&gt; picking a different hook re-runs from ASSEMBLE _</p>`}
    <h2><label for="caption">Caption</label></h2>
    <textarea id="caption" spellcheck="true"></textarea>
    <div class="row"><button class="btn small" id="saveCap" data-act="save-caption">SAVE</button><button class="btn small" id="copyCap" data-act="copy-caption">COPY CAPTION</button></div>
    ${cuts ? html`<h2>Cuts <span class="red">${cuts.D.toFixed(0)}s → ${cuts.kept.toFixed(0)}s</span></h2>
      <div class="cutbar">${cuts.removed.map((r) => html`<span class="${r.kind}" style="left:${(r.start / cuts.D) * 100}%;width:${Math.max(((r.end - r.start) / cuts.D) * 100, 0.25)}%" title="${secs(r.start)}–${secs(r.end)}s · ${r.reason}${r.text && ` · “${r.text}”`}"></span>`)}</div>
      <div class="legend"><span><b class="content"></b>content</span><span><b class="filler"></b>filler</span><span><b class="pause"></b>pause</span><span>hover for reasons</span></div>
      <ul class="cutlist">${cuts.removed.filter((r) => r.kind === "content").map((r) => html`<li><b>${secs(r.start)}s</b> ${r.reason}<br><span class="hint">“${r.text}”</span></li>`)}</ul>
      <p class="hint">&gt; to override: edit <code>steps/05_cut/cuts.json</code> (force_keep / llm_removed, set locked:true) and re-run from CLIP &amp; CUT _</p>`
      : cutsJson !== undefined && html`<p class="hint">&gt; <code>steps/05_cut/cuts.json</code> could not be read — fix the file or re-run from CLIP &amp; CUT _</p>`}
  </div>`;
}

// long video: the list of clips found in it
const mmss = (t) => `${Math.floor(num(t) / 60)}:${String(Math.floor(num(t) % 60)).padStart(2, "0")}`;
function clipsHtml(st, data) {
  if (!data || !Array.isArray(data.clips)) return html`<div data-for="${st.slug}"><p class="hint">&gt; finding clips… _</p></div>`;
  // 360 footage has no normalized video (it is never stitched as a whole): its parts are previewed by sound
  const norm = fileUrl(st.slug, artifact(st, "ingest", "normalized.mp4") || artifact(st, "ingest", "sound.m4a") || "missing/normalized.mp4");
  const bySlug = Object.fromEntries(S.projects.map((p) => [p.slug, p]));
  const rows = data.clips.filter((c) => c && Array.isArray(c.pieces)).map((c) => {
    const kid = c.slug && bySlug[c.slug];
    return html`<li class="clip ${c.slug && "made"}">
      <label><input type="checkbox" value="${num(c.index)}" aria-label="make clip: ${c.title}" ${raw(c.slug ? "checked disabled" : "")}>
        <span class="score">${Math.round(num(c.score))}</span></label>
      <div><div class="t">${c.title}</div>
        <div class="m">${Math.round(num(c.raw))}s raw · ${c.pieces.map(([s, e], i) => html`${i > 0 && " + "}<a href="${norm}#t=${num(s).toFixed(1)},${num(e).toFixed(1)}" target="_blank" rel="noopener" title="preview this part">${mmss(s)}–${mmss(e)}</a>`)}</div>
        <div class="m">${c.reason}</div>
        ${c.slug && html`<div class="m"><button class="link" data-act="goto" data-slug="${c.slug}">→ ${kid ? projTitle(kid) : c.slug}</button> <em class="chip ${kid?.status}">${label(kid?.status || "missing").toUpperCase()}</em></div>`}
      </div></li>`;
  });
  return html`<div data-for="${st.slug}"><h2>Clips <span class="red">${data.clips.length} topics in ${mmss(data.duration)}</span></h2>
    <p class="hint">&gt; the best ${num(data.auto?.length)} were made automatically. Tick more and press MAKE _</p>
    <ul class="cliplist">${rows.length ? rows : html`<li class="hint">no topic long enough for a reel</li>`}</ul>
    <div class="row"><button class="btn red" data-act="make-clips">MAKE SELECTED</button>
      <button class="btn" id="openFolder" data-act="open" data-what="project_folder">OPEN FOLDER</button></div>
    <p class="hint">&gt; to change the list: edit <code>split.json</code> or re-run FIND CLIPS (clips already made are kept) _</p></div>`;
}

const REVIEW_ACTIONS = {
  async approve(slug, body) {
    await REVIEW_ACTIONS["save-caption"](slug, body, true);
    await api(`/api/projects/${slug}/approve`, {});
    toast("approved → Finished/ and the post planner");
    await openIn(`/api/projects/${slug}/open`, { what: "finished_folder" });
  },
  async unapprove(slug) {
    if (!confirm("Unapprove this reel? It comes off the post planner and goes back to review.")) return;
    await api(`/api/projects/${slug}/unapprove`, {}); toast("unapproved - off the calendar");
  },
  async reject(slug) {
    const note = prompt("What's wrong? (saved to the project notes)");
    if (note === null) return;                   // Cancel means cancel
    await api(`/api/projects/${slug}/reject`, { note }); toast("rejected");
  },
  open: (slug, _body, ctl) => openIn(`/api/projects/${slug}/open`, { what: ctl.dataset.what }),
  async "save-caption"(slug, body, quiet) {
    const text = $("#caption", body).value;
    await api(`/api/projects/${slug}/caption`, { text });
    captionBase = text; if (detail?.state.slug === decodeURIComponent(slug)) detail.caption = text;
    if (quiet !== true) toast("caption saved");
  },
  async "copy-caption"(_slug, body) {
    const box = $("#caption", body);
    if (navigator.clipboard) await navigator.clipboard.writeText(box.value);
    else { box.select(); document.execCommand("copy"); }      // plain http on a LAN address has no clipboard API
    toast("caption copied");
  },
  async "make-clips"(slug, body) {
    const indices = [...body.querySelectorAll(".cliplist input:checked:not(:disabled)")].map((x) => +x.value);
    if (!indices.length) return toast("tick at least one clip");
    await api(`/api/projects/${slug}/clips`, { indices }); toast(`making ${indices.length} clip(s)`);
  },
  goto: (_slug, _body, ctl) => select(ctl.dataset.slug),
};
$("#reviewBody").addEventListener("click", (e) => {
  const ctl = e.target.closest("[data-act]"), body = e.currentTarget;
  const slug = body.firstElementChild?.dataset.for;      // the project this panel was drawn for
  if (ctl && slug) act(ctl, () => REVIEW_ACTIONS[ctl.dataset.act](encodeURIComponent(slug), body, ctl));
});
$("#reviewBody").addEventListener("change", (e) => {
  const slug = e.currentTarget.firstElementChild?.dataset.for;
  if (!e.target.matches("input[name=hook]") || !slug) return;
  act(e.target, async () => {
    try { await api(`/api/projects/${encodeURIComponent(slug)}/hook`, { hook_id: +e.target.value }); }
    catch (err) { reviewFor = null; await renderReview(); throw err; }      // back to the saved choice
    toast("hook changed — re-assembling");
  });
});

// ---------------------------------------------------------------- left column actions
$("#inbox").addEventListener("click", (e) => {
  const ctl = e.target.closest("[data-run]");
  if (ctl) act(ctl, async () => {
    const r = await api("/api/run", { files: [ctl.dataset.run] });
    if (!r.started.length) toast("already queued"); else { setSelected(r.started[0]); toast("queued"); }
    await loadState();
  });
});
$("#projects").addEventListener("click", (e) => {
  if (onStop(e)) return;                         // STOP is not "select this project"
  const ctl = e.target.closest("[data-slug]");
  if (ctl) act(ctl, () => select(ctl.dataset.slug));
});
$("#runAll").addEventListener("click", (e) => act(e.currentTarget, async () => {
  const r = await api("/api/run", {});
  if (!r.started.length) return toast("inbox is empty");
  setSelected(r.started[0]); toast(`queued ${r.started.length} video(s)`); await loadState();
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
// an event about the selected project, AND the loaded detail is that project's (not one still loading)
const mine = (ev) => ev.slug && ev.slug === selected && detail && detail.state?.slug === ev.slug;
const EVENTS = {
  gpu: drawGpu,
  io: onIo,
  toast: (ev) => toast(ev.text),
  inbox: () => refreshSoon(),                    // a video arrived from another device
  renamed(ev) {
    if (selected === ev.old) setSelected(ev.new);
    if (liveSlug === ev.old) liveSlug = ev.new;
    toast(`renamed: ${ev.title}`); reviewFor = null; refreshSoon();
  },
  split_done(ev) { toast(`${ev.children?.length ?? 0} clip(s) queued`); reviewFor = null; refreshSoon(); },
  log(ev) { if (mine(ev)) appendLog(ev.step, ev.line); },
  step(ev) {
    if (!mine(ev)) return;
    (detail.state.steps ||= {})[ev.step] = ev.data || {};
    const s = S.steps.find((x) => x.name === ev.step);
    if (s) renderStep(s);
  },
  project(ev) {
    if (mine(ev) && ev.state) { detail.state = ev.state; renderHead(); S.steps.forEach(renderStep); renderReview(); }
    refreshSoon(); EVENTS.planner();             // an approval or rejection changes the calendar too
  },
  planner() { dispatchEvent(new Event("reelstudio:planner")); },      // planner.js listens
  review_ready(ev) { toast(`ready for review: ${ev.slug}`); refreshSoon(); },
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
  if (!selected) return;
  liveSlug = selected; liveStep = step; liveCalls = [];
  $("#liveTitle").textContent = `LIVE · ${(S.steps.find((x) => x.name === step)?.title || step).toUpperCase()}`;
  $("#liveActivity").textContent = "…"; drawCalls();
  if (!live.open) live.showModal();
  const r = await api(`/api/projects/${encodeURIComponent(liveSlug)}/io/${encodeURIComponent(step)}`);
  if (liveStep !== step) return;
  liveCalls = (r.calls || []).map((c) => ({ ...c, done: true }));
  const st = detail?.state?.steps?.[step] || {};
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
  const line = ev.slug === selected ? card(ev.step)?.querySelector(".activity") : null;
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
setInterval(() => api("/api/state").then((s) => { S = s; renderLists(); }).catch(() => {}), 5000);
