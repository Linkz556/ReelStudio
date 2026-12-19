const $ = (s, el = document) => el.querySelector(s);
const api = async (path, body) => {
  const r = await fetch(path, body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  if (!r.ok) throw new Error((await r.text()) || r.statusText);
  return r.json();
};
// open a folder/app on the desktop; where there is no desktop opener, show the path instead
const openIn = async (path, body) => {
  try { const r = await api(path, body); if (r.ok === false) toast(`open it yourself: ${r.path}`); }
  catch (e) { toast(`could not open: ${e.message}`); }
};
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const fileUrl = (slug, p) => `/api/projects/${slug}/file?path=${encodeURIComponent(p)}`;
const toast = (msg) => {
  const t = document.createElement("div"); t.className = "toast"; t.textContent = msg;
  document.body.append(t); setTimeout(() => t.remove(), 2600);
};

let S = { steps: [], projects: [], inbox: [], settings: {} };
let MODELS = { llm: [], transcribe: [], image: [] };
let selected = null;
let detail = null;           // {state, logs, caption}
let reviewFor = null;        // slug+updated the review panel was built for

// ---------------------------------------------------------------- data
async function loadState() {
  S = await api("/api/state");
  if (!selected && S.projects.length) selected = S.projects[0].slug;
  renderInbox(); renderProjects();
  if (selected) await loadDetail();
}
async function loadModels() {
  MODELS = await api("/api/models");
  renderPipeline();
}
async function loadDetail() {
  if (!selected) return;
  detail = await api(`/api/projects/${selected}`);
  renderPipeline(); renderReview();
}

// ---------------------------------------------------------------- left column
function renderInbox() {
  const ul = $("#inbox");
  ul.innerHTML = S.inbox.length ? S.inbox.map((f) => `<li><span title="${esc(f)}">${esc(f)}</span>
     <button class="btn small" data-run="${esc(f)}">RUN</button></li>`).join("")
    : `<li class="empty"><span class="hint">empty — record something</span></li>`;
}
function renderProjects() {
  const ul = $("#projects");
  ul.innerHTML = S.projects.length ? S.projects.map((p) => `<li data-slug="${esc(p.slug)}" class="${p.slug === selected ? "sel" : ""}">
      <span title="${esc(p.slug)}">${p.parent ? `<small class="kid">↳ CLIP ${(p.clip_index ?? 0) + 1}</small>` : ""}${esc(projTitle(p))}<small class="t">${p.kind === "source" ? "LONG VIDEO · " : ""}${esc(projDate(p))}</small></span><em class="chip ${esc(p.status)}">${esc((p.status || "").replace("_", " ").toUpperCase())}</em></li>`).join("")
    : `<li class="empty"><span class="hint">no projects yet</span></li>`;
}

function projTitle(st) {
  if (st.title) return st.title.split(":").pop().trim() || st.title;
  return st.slug.replace(/^\d{4}-\d{2}-\d{2}[-_]/, "").replace(/-/g, " ");
}
function projDate(st) {
  const d = new Date((st.created || 0) * 1000);
  return isNaN(d) ? "" : d.toLocaleDateString([], { weekday: "short", year: "numeric", month: "short", day: "numeric" }).toUpperCase();
}

// ---------------------------------------------------------------- pipeline
function modelOptions(kind, current) {
  const list = (MODELS[kind] || []).slice();
  if (current && !list.includes(current)) list.unshift(current);
  return list.map((m) => `<option value="${esc(m)}" ${m === current ? "selected" : ""}>${esc(m.replace("llamacpp:", "llama.cpp · ").replace("lmstudio:", "llama.cpp · ").replace("claude:", "Claude · "))}${MODELS[kind]?.includes(m) ? "" : " (offline)"}</option>`).join("");
}

function renderPipeline() {
  const st = detail?.state;
  const head = $("#projHead");
  if (st) {
    head.innerHTML = `<h1>${esc(projTitle(st))}<span class="red">${st.status === "awaiting_review" ? "!" : st.status === "error" ? "?" : "."}</span></h1>
      <p class="date">${esc(projDate(st))}</p>
      <p class="mono">&gt; ${esc(st.source_name)} · ${esc((st.status || "").replace("_", " "))}${st.current_step ? " · " + esc(st.current_step) : ""} _
        <button id="foldAll" class="btn small fold-all"></button></p>`;
    $("#foldAll").onclick = toggleAll; updateFoldAll();
  }
  const box = $("#pipeline");
  const tpl = $("#stepTpl");
  if (box.children.length !== S.steps.length) {
    box.innerHTML = "";
    S.steps.forEach((s, i) => {
      const el = tpl.content.firstElementChild.cloneNode(true);
      el.dataset.step = s.name;
      $(".num", el).textContent = String(i + 1).padStart(2, "0");
      $(".name", el).textContent = s.title.toUpperCase();
      const sel = $(".model", el);
      if (!s.kind) sel.remove();
      $(".toggle", el).onclick = () => { const l = $(".log", el); l.classList.toggle("collapsed"); l.dataset.touched = 1; };
      el.classList.toggle("folded", !isOpen(s.name));
      $(".fold", el).onclick = (e) => { e.stopPropagation(); setOpen(s.name, el.classList.contains("folded")); };
      const th = $(".think", el);
      if (s.kind !== "llm" && s.kind !== "vision") th.remove();
      else $("input", th).onchange = async (e) => {
        await api("/api/settings/think", { step: s.name, think: e.target.checked });
        (S.settings.think ||= {})[s.name] = e.target.checked;
        toast(`${s.title}: thinking ${e.target.checked ? "on" : "off"}`);
      };
      $(".live-btn", el).onclick = () => openLive(s.name);
      $(".step-title", el).onclick = () => openLive(s.name);
      box.append(el);
    });
  }
  S.steps.forEach((s) => {
    const el = box.querySelector(`[data-step="${s.name}"]`);
    const d = st?.steps?.[s.name] || {};
    let status = d.status || "pending";
    // a step can only be running while its project is running (stale state after a stop/crash)
    if (status === "running" && st?.status !== "running") status = "error";
    el.className = `step ${status}${isOpen(s.name) ? "" : " folded"}`;
    el.dataset.started = d.started || "";
    el.dataset.ended = d.ended || "";
    $(".status", el).textContent = statusText(status, d);
    const act = $(".activity", el);
    if (status !== "running") act.textContent = status === "error" ? (d.error || "") : "";
    else if (!act.textContent) act.textContent = d.activity || "";
    $(".bar > div", el).style.width = `${Math.round((status === "done" ? 1 : d.progress || 0) * 100)}%`;
    $(".bar", el).classList.toggle("busy", status === "running" && !(d.progress > 0.01));
    const thk = $(".think input", el);
    if (thk) thk.checked = (S.settings.think || {})[s.name] ?? THINK_DEFAULT[s.name] ?? true;
    const sel = $(".model", el);
    if (sel && document.activeElement !== sel) {
      sel.innerHTML = modelOptions(s.kind, S.settings.steps?.[s.name]);
      sel.onchange = async () => {
        await api("/api/settings/step", { step: s.name, model: sel.value });
        S.settings.steps[s.name] = sel.value; toast(`${s.title}: ${sel.value}`);
      };
    }
    const rr = $(".rerun", el);
    rr.disabled = !st || ["running", "queued"].includes(st.status);
    rr.onclick = async () => { await api(`/api/projects/${st.slug}/rerun`, { step: s.name }); toast(`re-running from ${s.title}`); };
    const arts = $(".arts", el);
    arts.innerHTML = (d.artifacts || []).map((a) => /\.(png|jpe?g)$/i.test(a.path)
      ? `<a href="${fileUrl(st.slug, a.path)}" target="_blank" title="${esc(a.label)}"><img loading="lazy" src="${fileUrl(st.slug, a.path)}&t=${d.ended || ""}" alt="${esc(a.label)}"></a>`
      : `<a href="${fileUrl(st.slug, a.path)}" target="_blank">${esc(a.label)}</a>`).join("");
    const log = $(".log", el);
    const text = detail?.logs?.[s.name] || "";
    if (log.textContent !== text) { log.textContent = text; log.scrollTop = log.scrollHeight; }
    if (status === "running" || status === "error") log.classList.remove("collapsed");
    else if (!log.dataset.touched) log.classList.add("collapsed");
  });
}

// ---------------------------------------------------------------- step timers + folding
const THINK_DEFAULT = { split: false, cut: true, hooks: false, overlay_plan: true, overlay_check: false, post_caption: false };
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
function openSet() { try { return new Set(JSON.parse(localStorage.getItem(FOLD_KEY) || "[]")); } catch { return new Set(); } }
function isOpen(name) { return openSet().has(name); }
function setOpen(name, open) {
  const s = openSet(); open ? s.add(name) : s.delete(name);
  localStorage.setItem(FOLD_KEY, JSON.stringify([...s]));
  document.querySelector(`[data-step="${name}"]`)?.classList.toggle("folded", !open);
  updateFoldAll();
}
function updateFoldAll() {
  const b = $("#foldAll"); if (!b) return;
  b.textContent = openSet().size ? "COLLAPSE ALL ▲" : "EXPAND ALL ▼";
}
function toggleAll() {
  const open = openSet().size === 0;
  localStorage.setItem(FOLD_KEY, JSON.stringify(open ? S.steps.map((x) => x.name) : []));
  document.querySelectorAll("#pipeline .step").forEach((el) => el.classList.toggle("folded", !open));
  updateFoldAll();
}
const ioCount = {};   // live "thinking 12.3k chars" counter on the card

// ---------------------------------------------------------------- review
async function renderReview() {
  const st = detail?.state;
  const body = $("#reviewBody");
  if (!st) return;
  const key = `${st.slug}:${st.status}:${st.steps?.render?.ended}:${st.selected_hook}:${JSON.stringify(st.children || {})}:${st.steps?.split?.ended}`;
  if (key === reviewFor) return;
  reviewFor = key;
  if (st.kind === "source") return renderClips(st, body);
  const rendered = st.steps?.render?.status === "done";
  let cuts = null, hooks = null;
  try { cuts = await (await fetch(fileUrl(st.slug, artPath(st, "cut", "cuts.json")))).json(); } catch {}
  try { hooks = (await (await fetch(fileUrl(st.slug, artPath(st, "hooks", "hooks.json")))).json()).options; } catch {}

  const video = rendered ? `<video controls playsinline src="${fileUrl(st.slug, `render/${st.slug}.mp4`)}&t=${st.steps.render.ended}"></video>`
    : `<p class="hint">&gt; not rendered yet — watch the pipeline _</p>`;

  let cutHtml = "";
  if (cuts) {
    const D = cuts.source_duration || 1;
    const spans = cuts.removed.map((r) => `<span class="${r.kind}" style="left:${(r.start / D) * 100}%;width:${Math.max(((r.end - r.start) / D) * 100, 0.25)}%" title="${esc(`${r.start.toFixed(1)}–${r.end.toFixed(1)}s · ${r.reason}${r.text ? " · “" + r.text + "”" : ""}`)}"></span>`).join("");
    const content = cuts.removed.filter((r) => r.kind === "content");
    cutHtml = `<h3>Cuts <span class="red">${D.toFixed(0)}s → ${cuts.kept_duration.toFixed(0)}s</span></h3>
      <div class="cutbar" style="background:var(--panel)">${spans}</div>
      <div class="legend"><span><b style="background:var(--red)"></b>content</span><span><b class="filler" style="background:repeating-linear-gradient(45deg,var(--red) 0 3px,#fff 3px 6px)"></b>filler</span><span><b style="background:#BDBDBD"></b>pause</span><span>hover for reasons</span></div>
      <ul class="cutlist">${content.map((r) => `<li><b>${r.start.toFixed(1)}s</b> ${esc(r.reason)}<br><span class="hint">“${esc(r.text)}”</span></li>`).join("") || "<li class='hint'>no content cuts</li>"}</ul>
      <p class="hint">&gt; to override: edit <code>steps/05_cut/cuts.json</code> (force_keep / llm_removed, set locked:true) and re-run from CLIP &amp; CUT _</p>`;
  }
  const hookHtml = hooks ? `<h3>Hook</h3><div class="hooks">${hooks.map((h) => `
      <label class="hook ${h.id === st.selected_hook ? "sel" : ""}"><input type="radio" name="hook" value="${h.id}" ${h.id === st.selected_hook ? "checked" : ""}>
      <div><div class="t">${esc(h.card_text)}</div>
      <div class="m">${esc(h.angle)}${h.spoken_text ? ` · opens with “${esc(h.spoken_text)}”` : " · natural opening"}</div>
      <div class="m">${esc(h.why)}</div></div></label>`).join("")}</div>
      <p class="hint">&gt; picking a different hook re-runs from ASSEMBLE _</p>` : "";

  body.className = "win-body review";
  body.innerHTML = `${video}
    <div class="row">
      <button class="btn red" id="approve" ${rendered ? "" : "disabled"}>APPROVE ✓</button>
      <button class="btn ghost" id="reject">REJECT</button>
      <button class="btn" id="openKd">OPEN IN KDENLIVE</button>
      <button class="btn" id="openFolder">OPEN FOLDER</button>
    </div>
    ${hookHtml}
    <h3>Caption</h3>
    <textarea id="caption" spellcheck="true">${esc(detail.caption)}</textarea>
    <div class="row"><button class="btn small" id="saveCap">SAVE</button><button class="btn small" id="copyCap">COPY CAPTION</button></div>
    ${cutHtml}`;

  body.querySelectorAll("input[name=hook]").forEach((r) => r.onchange = async () => {
    await api(`/api/projects/${st.slug}/hook`, { hook_id: +r.value }); toast("hook changed — re-assembling");
  });
  $("#approve").onclick = async () => {
    await api(`/api/projects/${st.slug}/caption`, { text: $("#caption").value });
    const r = await api(`/api/projects/${st.slug}/approve`, {});
    toast("approved → Finished/"); openIn(`/api/projects/${st.slug}/open`, { what: "finished_folder" });
  };
  $("#reject").onclick = async () => {
    const note = prompt("What's wrong? (saved to the project notes)") ?? "";
    await api(`/api/projects/${st.slug}/reject`, { note }); toast("rejected");
  };
  $("#openKd").onclick = () => openIn(`/api/projects/${st.slug}/open`, { what: "kdenlive" });
  $("#openFolder").onclick = () => openIn(`/api/projects/${st.slug}/open`, { what: "project_folder" });
  $("#saveCap").onclick = async () => { await api(`/api/projects/${st.slug}/caption`, { text: $("#caption").value }); toast("caption saved"); };
  $("#copyCap").onclick = async () => { await navigator.clipboard.writeText($("#caption").value); toast("caption copied"); };
}
// ---------------------------------------------------------------- long video: clip list
const mmss = (t) => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`;
async function renderClips(st, body) {
  let data = null;
  try { data = await (await fetch(fileUrl(st.slug, artPath(st, "split", "split.json")))).json(); } catch {}
  body.className = "win-body review";
  if (!data || !data.clips) { body.innerHTML = `<p class="hint">&gt; finding clips… _</p>`; return; }
  const norm = artPath(st, "ingest", "normalized.mp4");
  const byslug = Object.fromEntries(S.projects.map((p) => [p.slug, p]));
  const rows = data.clips.map((c) => {
    const kid = c.slug && byslug[c.slug];
    const where = c.pieces.map(([s, e]) => `<a href="${fileUrl(st.slug, norm)}#t=${s.toFixed(1)},${e.toFixed(1)}" target="_blank" title="preview this part">${mmss(s)}–${mmss(e)}</a>`).join(" + ");
    return `<li class="clip ${c.slug ? "made" : ""}">
      <label><input type="checkbox" value="${c.index}" ${c.slug ? "checked disabled" : ""}>
        <span class="score">${Math.round(c.score)}</span></label>
      <div><div class="t">${esc(c.title)}</div>
        <div class="m">${Math.round(c.raw)}s raw · ${where}</div>
        <div class="m">${esc(c.reason)}</div>
        ${c.slug ? `<div class="m"><a href="#" data-goto="${esc(c.slug)}">→ ${esc(kid ? projTitle(kid) : c.slug)}</a> <em class="chip ${esc(kid?.status || "")}">${esc((kid?.status || "missing").replace("_", " ").toUpperCase())}</em></div>` : ""}
      </div></li>`;
  }).join("");
  body.innerHTML = `<h3>Clips <span class="red">${data.clips.length} topics in ${mmss(data.duration)}</span></h3>
    <p class="hint">&gt; the best ${data.auto.length} were made automatically. Tick more and press MAKE _</p>
    <ul class="cliplist">${rows || "<li class='hint'>no topic long enough for a reel</li>"}</ul>
    <div class="row"><button class="btn red" id="makeClips">MAKE SELECTED</button>
      <button class="btn" id="openFolder">OPEN FOLDER</button></div>
    <p class="hint">&gt; to change the list: edit <code>split.json</code> or re-run FIND CLIPS (clips already made are kept) _</p>`;
  $("#makeClips").onclick = async () => {
    const idx = [...body.querySelectorAll(".cliplist input:checked:not(:disabled)")].map((x) => +x.value);
    if (!idx.length) return toast("tick at least one clip");
    await api(`/api/projects/${st.slug}/clips`, { indices: idx }); toast(`making ${idx.length} clip(s)`);
  };
  $("#openFolder").onclick = () => openIn(`/api/projects/${st.slug}/open`, { what: "project_folder" });
  body.querySelectorAll("[data-goto]").forEach((a) => a.onclick = (e) => {
    e.preventDefault(); selected = a.dataset.goto; reviewFor = null; renderProjects(); loadDetail();
  });
}

function artPath(st, step, file) {
  const a = (st.steps?.[step]?.artifacts || []).find((x) => x.path.endsWith(file));
  return a ? a.path : `missing/${file}`;
}

// ---------------------------------------------------------------- events
document.addEventListener("click", async (e) => {
  const run = e.target.closest("[data-run]");
  if (run) { const r = await api("/api/run", { files: [run.dataset.run] }); selected = r.started[0] || selected; toast("queued"); loadState(); return; }
  const li = e.target.closest("#projects li[data-slug]");
  if (li) { selected = li.dataset.slug; reviewFor = null; renderProjects(); loadDetail(); }
  const tog = e.target.closest(".toggle");
  if (tog) tog.closest(".step").querySelector(".log").dataset.touched = "1";
});
$("#runAll").onclick = async () => {
  const r = await api("/api/run", {});
  if (!r.started.length) return toast("inbox is empty");
  selected = r.started[0]; toast(`queued ${r.started.length} video(s)`); loadState();
};
$("#openInbox").onclick = () => openIn("/api/open_inbox", {});

let detailTimer = null;
function connect() {
  const ws = new WebSocket(`ws://${location.host}/ws`);
  ws.onmessage = (m) => {
    const ev = JSON.parse(m.data);
    if (ev.type === "gpu") return drawGpu(ev);
    if (ev.type === "renamed") {
      if (selected === ev.old) selected = ev.new;
      if (liveSlug === ev.old) liveSlug = ev.new;
      toast(`renamed: ${ev.title}`);
      reviewFor = null; loadState(); return;
    }
    if (ev.type === "io") return onIo(ev);
    if (ev.type === "toast") return toast(ev.text);
    if (ev.type === "split_done") { toast(`${ev.children.length} clip(s) queued`); reviewFor = null; loadState(); return; }
    if (ev.slug && ev.slug === selected && detail) {
      if (ev.type === "log") {
        detail.logs[ev.step] = (detail.logs[ev.step] || "") + ev.line + "\n";
        renderPipeline();
        return;
      }
      if (ev.type === "step") { detail.state.steps[ev.step] = ev.data; renderPipeline(); }
      if (ev.type === "project") { detail.state = ev.state; renderPipeline(); }
    }
    if (ev.type === "project" || ev.type === "review_ready") {
      clearTimeout(detailTimer);
      detailTimer = setTimeout(loadState, 400);
      if (ev.type === "review_ready") toast(`ready for review: ${ev.slug}`);
    }
  };
  ws.onclose = () => setTimeout(connect, 1500);
}

function drawGpu(g) {
  if (!g.total) return;
  const pct = g.used / g.total;
  let el = $("#gpu .meter");
  if (!el) {
    $("#gpu").innerHTML = `VRAM <span class="meter"><div></div></span> <span class="num"></span> <span class="util"></span>`;
    el = $("#gpu .meter");
  }
  el.classList.toggle("hot", pct > 0.85);
  $("div", el).style.width = `${pct * 100}%`;
  $("#gpu .num").textContent = `${(g.used / 1024).toFixed(1)}/${(g.total / 1024).toFixed(0)}GB`;
  $("#gpu .util").textContent = `· ${g.util}%`;
}
async function gpu() { try { drawGpu(await api("/api/gpu")); } catch {} }
function clock() {
  $("#clock").textContent = new Date().toLocaleString([], { weekday: "short", hour: "numeric", minute: "2-digit" });
}

loadState().then(loadModels).catch((e) => showProblems([{ name: "ReelStudio", detail: settingsError(e), fix: "" }]));
connect();
gpu(); setInterval(gpu, 15000);   // live updates arrive over the websocket every second
clock(); setInterval(clock, 15000);
setInterval(() => api("/api/state").then((s) => { S = s; renderInbox(); renderProjects(); }).catch(() => {}), 5000);

// ---------------------------------------------------------------- live view
let liveSlug = null, liveStep = null, liveCalls = [];
async function openLive(step) {
  if (!selected) return;
  liveSlug = selected; liveStep = step;
  const meta = S.steps.find((x) => x.name === step);
  $("#liveTitle").textContent = `LIVE · ${(meta?.title || step).toUpperCase()}`;
  $("#live").classList.remove("hidden");
  const r = await api(`/api/projects/${liveSlug}/io/${step}`);
  liveCalls = r.calls.map((c) => ({ ...c, done: true }));
  const st = detail?.state?.steps?.[step] || {};
  $("#liveActivity").textContent = r.activity || (st.status === "running" ? "working" : st.status || "idle");
  drawCalls();
}
function closeLive() { $("#live").classList.add("hidden"); liveStep = null; }
$("#liveClose").onclick = closeLive;
$("#live").onclick = (e) => { if (e.target.id === "live") closeLive(); };
document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeLive(); });

function callHtml(c, i) {
  const secs = c.seconds != null ? `${c.seconds.toFixed(1)}s` : "";
  const img = c.image && liveSlug ? `<img src="${fileUrl(liveSlug, c.image.split(`/${liveSlug}/`).pop())}" alt="image sent to the model">` : "";
  return `<article class="call" data-i="${i}">
    <div class="call-head"><span>#${i + 1}</span><span>${esc(c.model || "")}</span>${c.think === false ? "<span>no-think</span>" : ""}
      <span style="margin-left:auto" class="${c.done ? "" : "spin"}">${c.error ? "ERROR " + esc(c.error) : c.done ? secs : "streaming…"}</span></div>
    ${img}
    <details><summary>prompt (${(c.prompt || "").length.toLocaleString()} chars)</summary><pre>${esc(c.prompt || "")}</pre></details>
    <pre class="think">${esc(c.think_text || "")}</pre>
    <pre class="output">${esc(c.output || "")}</pre></article>`;
}
function drawCalls() {
  const box = $("#liveCalls");
  box.innerHTML = liveCalls.length ? liveCalls.map(callHtml).join("") : `<p class="hint">&gt; no model calls in this step (yet) _</p>`;
  const last = box.lastElementChild;
  if (last) last.scrollIntoView({ block: "end" });
}
function onIo(ev) {
  // keep the step card's activity line fresh even when the live view is closed
  const card = ev.slug === selected ? document.querySelector(`[data-step="${ev.step}"] .activity`) : null;
  if (card) {
    const k = `${ev.slug}:${ev.step}`;
    if (ev.kind === "status") card.textContent = ev.text;
    if (ev.kind === "call_start") { ioCount[k] = { think: 0, output: 0, model: (ev.call.model || "").split(/[:/]/).pop() }; }
    if ((ev.kind === "think" || ev.kind === "output") && ioCount[k]) {
      const c = ioCount[k]; c[ev.kind] += ev.text.length;
      const kc = (n) => n >= 1000 ? `${(n / 1000).toFixed(1)}k` : n;
      card.textContent = c.output ? `${c.model} writing answer · ${kc(c.output)} chars` + (c.think ? ` (after ${kc(c.think)} chars of thinking)` : "")
                                  : `${c.model} thinking · ${kc(c.think)} chars`;
    }
  }
  if (ev.slug !== liveSlug || ev.step !== liveStep) return;
  if (ev.kind === "status") { $("#liveActivity").textContent = ev.text; return; }
  if (ev.kind === "call_start") { liveCalls.push({ ...ev.call, think_text: "", output: "", done: false }); liveCalls = liveCalls.slice(-60); drawCalls(); return; }
  const c = liveCalls[liveCalls.length - 1];
  if (!c) return;
  if (ev.kind === "think" || ev.kind === "output") {
    const key = ev.kind === "think" ? "think_text" : "output";
    c[key] += ev.text;
    const el = document.querySelector(`#liveCalls .call[data-i="${liveCalls.length - 1}"] .${ev.kind === "think" ? "think" : "output"}`);
    if (el) { el.textContent = c[key]; el.scrollTop = el.scrollHeight; }
  }
  if (ev.kind === "call_end") { Object.assign(c, ev.info, { done: true }); drawCalls(); }
}

// ---------------------------------------------------------------- setup problems banner
// What is missing on this machine (GET /api/doctor) - shown once at start, with the fix.
function settingsError(e) { try { return JSON.parse(e.message).detail || e.message; } catch { return e.message; } }
function showProblems(fails) {
  document.getElementById("doctor")?.remove();
  if (!fails.length) return;
  const el = document.createElement("div");
  el.id = "doctor"; el.className = "doctor"; el.setAttribute("role", "alert");
  el.innerHTML = `<b>SETUP: ${fails.length} PROBLEM${fails.length > 1 ? "S" : ""}</b>
    <button class="close" aria-label="hide">✕</button>
    <ul>${fails.map((c) => `<li><b>${esc(c.name)}</b> — ${esc(c.detail)}${c.fix ? `<br><span class="fix">fix: ${esc(c.fix)}</span>` : ""}</li>`).join("")}</ul>
    <p class="hint">&gt; full check in a terminal: ./launch.sh --doctor _</p>`;
  $(".close", el).onclick = () => el.remove();
  document.body.prepend(el);
}
async function checkSetup() {
  try { const d = await api("/api/doctor"); showProblems(d.checks.filter((c) => c.level === "fail")); } catch {}
}
checkSetup();
