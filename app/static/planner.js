"use strict";
/* Post planner: December 2026 up to 90 days past today, a month per block.
   Approved reels are placed by the server (app/planner.py). Drag one to another day, or open
   it (click / Enter) to watch it and choose its day, time and platforms. The server posts it
   when its time comes.

   Same four rules as app.js, whose helpers this file uses (html, setHtml, api, act, toast):
     1. html`...` escapes every ${value}.
     2. Every action runs through act(): a failure is a toast, and the control goes back to
        what the server has.
     3. One listener per panel.
     4. DOM is only written when it changed.
   And one of its own: readPlan() checks everything the server sends before it is drawn. */

const PL = { data: null, open: null, dragging: null, seq: 0 };
const PLAT = { instagram: "IG", youtube: "YT", x: "X" };
const STATUSES = ["scheduled", "due", "posted"];
const MONTHS = ["JANUARY", "FEBRUARY", "MARCH", "APRIL", "MAY", "JUNE", "JULY", "AUGUST", "SEPTEMBER", "OCTOBER", "NOVEMBER", "DECEMBER"];
const WEEK = ["SUN", "MON", "TUE", "WED", "THU", "FRI", "SAT"];
const DAY = /^\d{4}-\d{2}-\d{2}$/;
const iso = (d) => `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
const todayIso = () => iso(new Date());
const nice = (k, o = { month: "short", day: "numeric", year: "numeric" }) => new Date(`${k}T12:00`).toLocaleDateString([], o);
const hhmm = (t) => { const m = /^(\d{1,2}):(\d{2})$/.exec(t); return m ? `${m[1].padStart(2, "0")}:${m[2]}` : ""; };
const plain = (o) => (o && typeof o === "object" && !Array.isArray(o) ? o : {});
const player = $("#planPlayer");
const planEntry = (slug) => PL.data?.entries.find((e) => e.slug === slug);
const finishedUrl = (slug, what) => `/api/finished/${encodeURIComponent(slug)}/${what}`;

function readPlan(d) {                           // the answer of /api/planner: trust nothing in it
  if (!d || !DAY.test(d.first) || !DAY.test(d.last) || !Array.isArray(d.entries)) return null;
  const entries = d.entries.filter((e) => e && typeof e.slug === "string" && e.slug && DAY.test(e.day)).map((e) => ({
    slug: e.slug, day: e.day, time: hhmm(e.time), title: String(e.title || e.slug),
    status: STATUSES.includes(e.status) ? e.status : "scheduled",
    platforms: Array.isArray(e.platforms) ? e.platforms.filter((p) => Object.hasOwn(PLAT, p)) : [],
    results: plain(e.results), caption: typeof e.caption === "string" ? e.caption : "",
  }));
  return { first: d.first, last: d.last, entries, accounts: plain(d.accounts), names: plain(d.names) };
}
const platName = (p) => (typeof PL.data?.names[p] === "string" ? PL.data.names[p] : p);
const about = (e) => `${e.title} · ${nice(e.day)} · ${e.time} · ${e.platforms.map((p) => PLAT[p]).join(" ") || "no platform"}`
  + (e.status === "posted" ? " · posted" : e.status === "due" ? " · waiting" : "");

// ---------------------------------------------------------------- the calendar
function tileHtml(e) {
  return html`<div class="pr ${e.status}" role="button" tabindex="0" draggable="${String(e.status !== "posted")}" data-slug="${e.slug}"
      title="${about(e)}" aria-label="${about(e)}">
    <img loading="lazy" src="${finishedUrl(e.slug, "thumb")}" alt="">
    ${e.status === "posted" ? html`<b class="pr-tag">POSTED</b>` : e.status === "due" ? html`<b class="pr-tag hot">WAITING</b>` : html`<b class="pr-tag">${e.time}</b>`}
  </div>`;
}

function monthHtml(y, m, byDay, today, last) {
  const first = new Date(y, m, 1), days = new Date(y, m + 1, 0).getDate();
  const blank = (n) => Array.from({ length: n }, () => html`<div class="pc blank"></div>`);
  const cells = Array.from({ length: days }, (_, i) => {
    const key = iso(new Date(y, m, i + 1));
    const cls = key < today ? "past" : key === today ? "today" : key > last ? "beyond" : "open";
    return html`<div class="pc ${cls}" data-day="${key}">
      <span class="pn">${i + 1}</span>${key === today && html`<span class="pt">TODAY</span>`}
      ${(byDay[key] || []).map(tileHtml)}</div>`;
  });
  return html`<section class="win pm" id="m-${y}-${m}" aria-label="${MONTHS[m]} ${y}">
    <div class="win-title"><i></i><b>${MONTHS[m]} ${y}</b><i></i></div>
    <div class="pg">${WEEK.map((w) => html`<div class="pw">${w}</div>`)}${blank(first.getDay())}${cells}${blank((7 - ((first.getDay() + days) % 7)) % 7)}</div>
  </section>`;
}

function drawPlanner() {
  const D = PL.data;
  if (!D) return;
  const today = todayIso(), byDay = {};
  for (const e of D.entries) (byDay[e.day] ||= []).push(e);
  // the months from the window's first day to its last (or a reel just past it). Dates this far
  // apart cannot come from the planner: never more than 60 months, and always the newest ones.
  const cap = iso(new Date(new Date(`${D.last}T12:00`).getTime() + 366 * 864e5));
  const end = [D.last, ...D.entries.map((e) => e.day).filter((d) => d <= cap)].sort().at(-1);
  const index = (k) => Number(k.slice(0, 4)) * 12 + Number(k.slice(5, 7)) - 1, blocks = [];
  for (let i = Math.max(index(D.first), index(end) - 59); i <= index(end); i++) {
    blocks.push(monthHtml(Math.floor(i / 12), i % 12, byDay, today, D.last));
  }
  setHtml($("#planScroll"), html`<div class="pyg">${blocks}</div>`);
  $("#planScroll").dataset.today = today;
  setHtml($("#planWindow"), html`planning window <b>${nice(today)}</b> → <b>${nice(D.last)}</b> (90 days ahead) · drag a reel onto a day, or open it to watch it and pick its day, time and platforms`);
  const off = Object.keys(PLAT).filter((p) => p in D.accounts && !D.accounts[p]).map(platName);
  setHtml($("#planAccounts"), off.length
    ? html`<span class="red">●</span> not connected yet: ${off.join(", ")} — scheduled reels wait for the connection, nothing is sent`
    : html`<span>●</span> all accounts connected — reels post on their day`);
  const n = D.entries.filter((e) => e.status !== "posted").length;
  $("#planCount").textContent = D.entries.length ? `${n} reel${n === 1 ? "" : "s"} queued` : "approve a reel in STUDIO to fill the calendar";
  fillPlayer();
}

function planProblem(text) {                     // a calendar that cannot load says why, on the page
  const box = $("#planProblem");
  box.hidden = !text; box.textContent = text ? `The post planner could not load: ${text}` : "";
}
function usePlan(answer) {
  const d = readPlan(answer);
  if (!d) throw new Error("the server sent a calendar this page cannot read");
  PL.seq++;                                      // an older answer still on its way is out of date now
  PL.data = d; planProblem(""); drawPlanner();
}
async function loadPlanner(first = false) {      // background refresh: never throws
  const seq = ++PL.seq;
  try {
    const answer = await api("/api/planner");
    if (seq !== PL.seq) return;                  // a newer answer is already on the page
    usePlan(answer);
    if (first) scrollToToday(false, false);      // opening the tab: only when this month is not already the first block
  } catch (e) { if (seq === PL.seq) planProblem(e.message || String(e)); }
}
function scrollToToday(smooth = true, always = true) {
  const d = new Date(), el = document.getElementById(`m-${d.getFullYear()}-${d.getMonth()}`);
  if (el && (always || el.previousElementSibling)) el.scrollIntoView({ behavior: smooth ? "smooth" : "auto", block: "start" });
}

// ---------------------------------------------------------------- one reel: watch it, choose day / time / platforms
// (a native <dialog>, like the live view: focus moves in, stays in, Escape closes, focus goes back)
function fillPlayer(reset = false) {             // reset: also put back a control the user just changed
  if (!PL.open) return;
  const e = planEntry(PL.open);
  if (!e) { if (player.open) player.close(); return; }
  const locked = e.status === "posted", active = reset ? null : document.activeElement;
  $("#ppHead").textContent = nice(e.day, { weekday: "short", month: "short", day: "numeric" }).toUpperCase();
  $("#ppTitle").textContent = e.title;
  setHtml($("#ppPlat"), html`${Object.keys(PLAT).map((p) => {
    const r = plain(e.results[p]), mark = { posted: " ✓ posted", waiting: " · waiting for account", error: " ! failed, will retry" }[r.status] || "";
    return html`<label class="pp-chip ${STATUSES.concat("waiting", "error").includes(r.status) && r.status}" title="${typeof r.detail === "string" ? r.detail : platName(p)}">
      <input type="checkbox" value="${p}">${platName(p)}${mark}</label>`;
  })}`);
  for (const box of document.querySelectorAll("#ppPlat input")) {      // ticks are state, not markup: set them every time
    box.checked = e.platforms.includes(box.value);
    box.disabled = locked || plain(e.results[box.value]).status === "posted";
  }
  const day = $("#ppDay"), time = $("#ppTime");
  day.min = todayIso(); day.max = PL.data.last; day.disabled = time.disabled = locked;
  if (active !== day) day.value = e.day;
  if (active !== time) time.value = e.time;
  const waits = Object.values(e.results).map((r) => plain(r)).filter((r) => r.status !== "posted" && typeof r.detail === "string").map((r) => r.detail);
  $("#ppStatus").textContent = locked ? "posted" : e.status === "due" ? (waits[0] || "waiting")
    : `posts ${nice(e.day, { month: "short", day: "numeric" })} at ${e.time}`;
  $("#ppStatus").className = `pp-status ${e.status}`;
  $("#ppCap").textContent = e.caption;
  $("#ppUnapprove").hidden = locked;
}
function openPlayer(slug) {
  if (!planEntry(slug)) return;
  PL.open = slug; fillPlayer(true);
  $("#ppVideo").poster = finishedUrl(slug, "thumb");
  $("#ppVideo").src = finishedUrl(slug, "video");
  $("#ppDownload").href = `${finishedUrl(slug, "video")}?download=true`;
  if (!player.open) player.showModal();
}
player.addEventListener("close", () => {
  PL.open = null;
  const v = $("#ppVideo"); v.pause(); v.removeAttribute("src"); v.removeAttribute("poster"); v.load();
});
player.addEventListener("click", (e) => { if (e.target === player) player.close(); });      // the backdrop
$("#ppClose").addEventListener("click", () => player.close());

async function saveEntry(patch) {
  try { usePlan(await api("/api/planner/entry", { slug: PL.open, ...patch })); }
  catch (err) { fillPlayer(true); throw err; }   // back to what the server has
  toast("saved");
}
async function moveReel(slug, day) {
  const e = planEntry(slug);
  if (!e || e.day === day) return;
  const was = e.day;
  e.day = day; drawPlanner();                    // move it now, confirm with the server
  try { usePlan(await api("/api/planner/move", { slug, day })); }
  catch (err) { e.day = was; drawPlanner(); fillPlayer(true); throw err; }
  toast(`moved to ${nice(day)}`);
}
const canDrop = (day) => PL.data && DAY.test(day) && day >= todayIso() && day <= PL.data.last;

$("#ppPlat").addEventListener("change", (e) => act(e.target, () =>
  saveEntry({ platforms: [...document.querySelectorAll("#ppPlat input:checked")].map((i) => i.value) })));
$("#ppTime").addEventListener("change", (e) => { if (hhmm(e.target.value)) act(e.target, () => saveEntry({ time: e.target.value })); });
// the keyboard way to move a reel. A date being typed passes through days outside the window
// (year 0002 ...): those are not sent, and leaving the field puts the saved day back.
$("#ppDay").addEventListener("change", (e) => { if (canDrop(e.target.value)) act(e.target, () => moveReel(PL.open, e.target.value)); });
for (const id of ["#ppDay", "#ppTime"]) $(id).addEventListener("blur", () => fillPlayer(true));
$("#ppUnapprove").addEventListener("click", (e) => act(e.currentTarget, async () => {
  const slug = PL.open;
  if (!slug || !confirm("Unapprove this reel? It comes off the calendar and goes back to review in STUDIO.")) return;
  await api(`/api/projects/${encodeURIComponent(slug)}/unapprove`, {});
  player.close(); toast("unapproved - off the calendar");
  await loadPlanner();
}));

// ---------------------------------------------------------------- calendar actions: open a reel, drag it to a day
const grid = $("#planScroll");
grid.addEventListener("click", (ev) => {
  const r = ev.target.closest(".pr[data-slug]");
  if (r) openPlayer(r.dataset.slug);
});
grid.addEventListener("keydown", (ev) => {       // the tiles are role=button: Enter and Space press them
  const r = ev.target.closest(".pr[data-slug]");
  if (r && (ev.key === "Enter" || ev.key === " ")) { ev.preventDefault(); openPlayer(r.dataset.slug); }
});
grid.addEventListener("dragstart", (ev) => {
  const r = ev.target.closest(".pr[draggable=true]");
  if (!r) return;
  PL.dragging = r.dataset.slug; r.classList.add("drag");
  ev.dataTransfer.effectAllowed = "move"; ev.dataTransfer.setData("text/plain", PL.dragging);
});
const dragOver = () => grid.querySelectorAll(".pc.over").forEach((x) => x.classList.remove("over"));
grid.addEventListener("dragend", () => { PL.dragging = null; dragOver(); grid.querySelectorAll(".pr.drag").forEach((x) => x.classList.remove("drag")); });
grid.addEventListener("dragover", (ev) => {
  const c = ev.target.closest(".pc[data-day]");
  dragOver();
  if (!PL.dragging || !c || !canDrop(c.dataset.day)) return;
  ev.preventDefault(); ev.dataTransfer.dropEffect = "move"; c.classList.add("over");
});
grid.addEventListener("drop", (ev) => {
  const c = ev.target.closest(".pc[data-day]"), slug = PL.dragging;
  if (!slug || !c || !canDrop(c.dataset.day)) return;
  ev.preventDefault();
  act(grid, () => moveReel(slug, c.dataset.day));
});
$("#planToday").addEventListener("click", () => scrollToToday());

// ---------------------------------------------------------------- STUDIO / POST PLANNER tabs: one page at a time
function showView() {
  const v = location.hash === "#planner" ? "planner" : "studio";
  $("#studio").hidden = v !== "studio";
  $("#planner").hidden = v !== "planner";
  document.querySelectorAll(".tabs a").forEach((a) => {
    const on = a.dataset.view === v;
    a.classList.toggle("on", on);
    if (on) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
  });
  document.title = v === "planner" ? "ReelStudio · Post planner" : "ReelStudio";
  if (v === "planner") loadPlanner(!PL.data); else if (player.open) player.close();
}
addEventListener("hashchange", showView);
showView();

// the calendar keeps up with the clock (a new day moves the window) and with approvals and posts
let planTimer = null;
addEventListener("reelstudio:planner", () => {
  clearTimeout(planTimer);
  planTimer = setTimeout(() => { if (!$("#planner").hidden) loadPlanner(); }, 400);
});
setInterval(() => {
  if ($("#planner").hidden) return;
  if ($("#planScroll").dataset.today !== todayIso()) loadPlanner(); else drawPlanner();
}, 60000);
