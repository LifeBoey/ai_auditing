"use strict";
/* ASR annotation web app: one page, drawn by path.
   /                      home: the jobs, and your runs
   /new/<job>             step 1 of a new run: choose a dataset
   /run/<ds>/<name>#step  a run, one step at a time
   /transcripts[/<id>]    transcripts made by Create transcripts, kept after their run
   /datasets              named datasets, local or MinIO
   /connections           MinIO and ClearML connections, and model catalogues */

const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const esc = v => String(v ?? "").replace(/[&<>"']/g,
  c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const view = () => $("#view");

let META = null;
let DEV = false;
try { DEV = localStorage.getItem("asr-dev") === "1"; } catch (_) { /* no storage */ }

async function api(method, url, body) {
  const res = await fetch(url, {
    method, headers: body ? {"Content-Type": "application/json"} : {},
    body: body ? JSON.stringify(body) : undefined,
  });
  let data = null;
  try { data = await res.json(); } catch (_) { /* empty body */ }
  if (!res.ok) {
    const d = data && data.detail;
    throw new Error(Array.isArray(d) ? d.map(x => x.msg || x).join("; ") : d || res.statusText);
  }
  return data;
}

function toast(msg, bad = false) {
  const t = $("#toast");
  t.textContent = msg;
  t.className = "toast" + (bad ? " bad" : "");
  t.hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => { t.hidden = true; }, bad ? 6000 : 3000);
}

function ago(iso) {
  if (!iso) return "";
  const s = (Date.now() - new Date(iso).getTime()) / 1000;
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.round(s / 60)} min ago`;
  if (s < 86400) return `${Math.round(s / 3600)} h ago`;
  return new Date(iso).toLocaleDateString(undefined, {day: "numeric", month: "short", year: "numeric"});
}

function duration(start, end) {
  if (!start) return "";
  const s = Math.max(0, ((end ? new Date(end) : new Date()) - new Date(start)) / 1000);
  return s < 60 ? `${Math.round(s)} s` : `${Math.floor(s / 60)} min ${Math.round(s % 60)} s`;
}

const SOURCE_NAMES = {local: "Local", minio: "MinIO", clearml: "ClearML"};
const sourceBadge = type => `<span class="badge ${SOURCE_NAMES[type] ? type : "local"}">${SOURCE_NAMES[type] || "Local"}</span>`;

function datasetLocation(d) {
  const s = d.source || {};
  if (s.type === "minio") return `${s.bucket}/${s.prefix || ""}`;
  if (s.type === "clearml") return `${s.title || s.dataset_id}${s.folder ? ` / ${s.folder}` : ""} · ${s.dataset_id}`;
  return s.path;
}

// ---------------------------------------------------------------------------
// Routing
// ---------------------------------------------------------------------------

function go(path) {
  history.pushState(null, "", path);
  route();
}

document.addEventListener("click", e => {
  const a = e.target.closest("a[href]");
  if (!a || e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey) return;
  const href = a.getAttribute("href");
  if (a.target === "_blank" || !href.startsWith("/") || href.startsWith("/files/")
      || href.startsWith("/static/") || href.startsWith("/s3/")) return;
  e.preventDefault();
  if (href.split("#")[0] === location.pathname && href.includes("#")) {
    history.pushState(null, "", href);
    route();
  } else go(href);
});
window.addEventListener("popstate", route);

let cleanup = [], stepCleanup = [];
function onLeave(fn) { cleanup.push(fn); }
function onLeaveStep(fn) { stepCleanup.push(fn); }
function leaveStep() {
  stepCleanup.forEach(fn => { try { fn(); } catch (_) { /* ignore */ } });
  stepCleanup = [];
}

async function route() {
  leaveStep();
  cleanup.forEach(fn => { try { fn(); } catch (_) { /* ignore */ } });
  cleanup = [];
  const parts = location.pathname.split("/").filter(Boolean).map(decodeURIComponent);
  $$(".top nav a").forEach(a => a.classList.toggle("active",
    a.dataset.nav === (parts[0] || "home") || (a.dataset.nav === "home" && ["new", "run"].includes(parts[0]))));
  try {
    if (!META) META = await api("GET", "/api/meta");
    if (!parts.length) return await renderHome();
    if (parts[0] === "datasets") return await renderDatasets();
    if (parts[0] === "transcripts" && parts[2]) return await renderTranscriptSet(parts[1], parts[2]);
    if (parts[0] === "transcripts") return await renderTranscripts();
    if (parts[0] === "connections") return await renderConnections();
    if (parts[0] === "new" && parts[1]) return await renderNewRun(parts[1]);
    if (parts[0] === "run" && parts[2]) return await renderRun(parts[1], parts[2]);
    view().innerHTML = `<div class="page"><h1>Not found</h1><p><a href="/">Back home</a></p></div>`;
  } catch (e) {
    view().innerHTML = `<div class="page"><div class="note bad">${esc(e.message)}</div>
      <p><a href="/">Back home</a></p></div>`;
  }
}

// ---------------------------------------------------------------------------
// Header: developer switch and the running task
// ---------------------------------------------------------------------------

$("#devToggle").checked = DEV;
$("#devToggle").addEventListener("change", e => {
  DEV = e.target.checked;
  try { localStorage.setItem("asr-dev", DEV ? "1" : "0"); } catch (_) { /* no storage */ }
  route();
});

let CURRENT = null;
async function pollCurrent() {
  try {
    const {current} = await api("GET", "/api/tasks/current");
    CURRENT = current;
    const pill = $("#running");
    if (current) {
      pill.hidden = false;
      pill.href = current.run ? `/run/${current.run}#${current.step}` : "/";
      pill.textContent = `Running: ${current.title} · ${duration(current.start)}`;
    } else pill.hidden = true;
  } catch (_) { /* server restarting */ }
}
setInterval(pollCurrent, 3000);
pollCurrent();

// ---------------------------------------------------------------------------
// Modal
// ---------------------------------------------------------------------------

function openModal(title, bodyHtml, footHtml) {
  const m = $("#modal");
  m.innerHTML = `<div class="modal-head"><h2>${esc(title)}</h2><span class="grow"></span>
    <button class="icon" data-close aria-label="Close">✕</button></div>
    <div class="modal-body">${bodyHtml}</div><div class="modal-foot">${footHtml || ""}</div>`;
  $("[data-close]", m).addEventListener("click", () => m.close());
  m.showModal();
  return m;
}

// ---------------------------------------------------------------------------
// Home
// ---------------------------------------------------------------------------

async function renderHome() {
  const {runs} = await api("GET", "/api/runs");
  const jobIds = ["check", "create"].concat(DEV ? ["calibrate"] : []);
  const card = id => {
    const j = META.jobs[id];
    return `<a class="card job" href="/new/${id}">
      <h2>${esc(j.title)}${j.dev ? ' <span class="badge dev">Developer</span>' : ""}</h2>
      <p class="muted">${esc(j.pitch)}</p>
      <ol>${j.steps.map(s => `<li>${esc(META.steps[s].title)}</li>`).join("")}</ol>
      <span class="go">Start →</span></a>`;
  };
  const row = r => {
    const pct = Math.round(100 * r.done / r.steps);
    const full = r.done === r.steps;
    return `<div class="list-row" data-run="${esc(r.id)}">
      <a class="main" href="/run/${esc(r.id)}" style="color:inherit;text-decoration:none">
        <div class="title">${esc(r.title)} <span class="muted" style="font-weight:400">·</span>
          ${esc(r.dataset.name)} ${sourceBadge(r.dataset.source)}
          ${r.running ? '<span class="badge server">Running</span>' : ""}</div>
        <div class="sub">${full ? "All steps done" : `Next: ${esc(r.next)}`} · ${r.done} of ${r.steps} steps ·
          updated ${ago(r.updated)}</div></a>
      <div class="progress${full ? " full" : ""}" title="${pct}%"><i style="width:${pct}%"></i></div>
      <span class="confirm" data-confirm hidden>Delete this run and its files?
        <button class="danger small" data-yes>Delete</button><button class="small" data-no>Keep</button></span>
      <button class="icon" data-del title="Delete run" aria-label="Delete run">🗑</button>
    </div>`;
  };
  view().innerHTML = `<div class="page">
    <div class="page-head"><div><h1>What would you like to do?</h1>
      <p class="muted">Pick a job. Each one walks you through its steps.</p></div></div>
    <div class="jobs">${jobIds.map(card).join("")}</div>
    <div class="section"><div class="section-head"><h2>Your runs</h2></div>
      <div class="card list">${runs.length ? runs.map(row).join("")
        : `<div class="empty">No runs yet. Start one of the jobs above.</div>`}</div></div>
  </div>`;
  $$("[data-run]").forEach(el => {
    const del = $("[data-del]", el), box = $("[data-confirm]", el);
    del.addEventListener("click", () => { box.hidden = false; del.hidden = true; });
    $("[data-no]", el).addEventListener("click", () => { box.hidden = true; del.hidden = false; });
    $("[data-yes]", el).addEventListener("click", async () => {
      try {
        await api("DELETE", `/api/runs/${el.dataset.run}`);
        el.remove();
        toast("Run deleted.");
      } catch (e) { toast(e.message, true); }
    });
  });
}

// ---------------------------------------------------------------------------
// New run: step 1, choose a dataset
// ---------------------------------------------------------------------------

function datasetRow(d, opts = {}) {
  const files = [];
  if (d.labels) files.push("Has transcripts");
  if (d.answer_key && DEV) files.push("Has answer key");
  return `<div class="ds ${opts.cls || ""}" ${opts.attrs || ""}>
    ${opts.radio ? `<input type="radio" name="ds" value="${esc(d.id)}" ${opts.disabled ? "disabled" : ""}
      aria-label="${esc(d.name)}" style="margin-top:4px">` : ""}
    <div class="main"><div class="row" style="gap:8px"><b>${esc(d.name)}</b> ${sourceBadge(d.source.type)}
      ${files.map(f => `<span class="badge plain">${esc(f)}</span>`).join("")}</div>
      ${d.notes ? `<div class="muted small">${esc(d.notes)}</div>` : ""}
      <div class="loc">${esc(datasetLocation(d))}</div>
      ${opts.reason ? `<div class="small" style="color:var(--warn)">${esc(opts.reason)}</div>` : ""}</div>
    ${opts.actions || ""}</div>`;
}

function groupBySource(datasets, render) {
  const groups = [["local", "Local folders"], ["minio", "MinIO"], ["clearml", "ClearML"]];
  return groups.map(([type, label]) => {
    const items = datasets.filter(d => d.source.type === type);
    return `<div class="source-group"><h3>${sourceBadge(type)} ${label}</h3>
      <div class="card list">${items.length ? items.map(render).join("")
        : `<div class="empty">No ${type === "local" ? "local" : SOURCE_NAMES[type]} datasets.</div>`}</div></div>`;
  }).join("");
}

function stepperHtml(steps, activeId, statusOf, linkOf) {
  return `<nav class="card stepper">${steps.map((s, i) => {
    const st = statusOf(s);
    return `<a class="${st.cls} ${s.id === activeId ? "on" : ""}" ${linkOf(s) ? `href="${linkOf(s)}"` : ""}>
      <span class="num">${st.cls === "done" ? "✓" : i + 1}</span>
      <span><span class="st-title">${esc(s.title)}</span>
      <span class="status ${st.cls}">${esc(st.text)}</span></span></a>`;
  }).join("")}</nav>`;
}

async function renderNewRun(jobId) {
  const job = META.jobs[jobId];
  if (!job || (job.dev && !DEV)) throw new Error("Unknown job. (Calibrate needs developer mode.)");
  const {datasets} = await api("GET", "/api/datasets");
  const steps = job.steps.map(id => ({id, title: META.steps[id].title}));
  const reason = d => job.needs_labels && !d.labels ? "No existing transcripts, which this job needs." : "";
  view().innerHTML = `<div class="page wide">
    <div class="crumb"><a href="/">Home</a> / New run</div>
    <div class="run-head"><h1>${esc(job.title)}</h1></div>
    <div class="run-layout">
      ${stepperHtml(steps, "dataset", s => s.id === "dataset" ? {cls: "todo", text: "Now"}
        : {cls: "todo", text: "Not started"}, () => null)}
      <section class="card step">
        <div class="step-kicker">Step 1 of ${steps.length}</div>
        <h2>Choose dataset</h2>
        <p class="step-about">${esc(META.steps.dataset.about)}
          ${job.needs_labels ? " This job needs a dataset with existing transcripts." : ""}</p>
        <div style="margin-top:16px">${groupBySource(datasets, d => datasetRow(d, {
          radio: true, cls: reason(d) ? "off" : "pick", disabled: !!reason(d), reason: reason(d),
          attrs: `data-pick="${esc(d.id)}"`}))}</div>
        <p class="muted small">Not listed? <a href="/datasets">Add a dataset</a>.</p>
        <div class="nav-row"><a class="btn" href="/">Cancel</a>
          <button class="primary big" id="start" disabled>Start →</button></div>
      </section></div></div>`;
  let chosen = null;
  $$("[data-pick]").forEach(el => el.addEventListener("click", () => {
    const radio = $("input", el);
    if (radio.disabled) return;
    radio.checked = true;
    chosen = el.dataset.pick;
    $$("[data-pick]").forEach(x => x.classList.toggle("on", x === el));
    $("#start").disabled = false;
  }));
  $("#start").addEventListener("click", async () => {
    const btn = $("#start");
    btn.disabled = true;
    btn.textContent = "Checking the dataset…";
    try {
      const {id} = await api("POST", "/api/runs", {job: jobId, dataset: chosen});
      go(`/run/${id}#${job.steps[1]}`);
    } catch (e) {
      toast(e.message, true);
      btn.disabled = false;
      btn.textContent = "Start →";
    }
  });
}

// ---------------------------------------------------------------------------
// Run page
// ---------------------------------------------------------------------------

const RUN_LABELS = {
  plant: "Plant errors", transcribe: "Transcribe", find: "Find errors", curves: "Draw the curves",
  prepare: "Prepare the queue", finish: "Build the final transcripts", accuracy: "Check accuracy",
  save: "Save to ClearML",
};
const PHASES = {
  find: ["Scoring every transcript", "Building the review page"],
  prepare: ["Sorting the clips", "Building the annotation page"],
  finish: ["Combining the transcripts"], accuracy: ["Comparing with the existing transcripts"],
  save: ["Saving a new version to ClearML"],
  plant: ["Planting errors"], curves: ["Trying every threshold"],
};
const STATUS_TEXT = {done: "Done", todo: "Not started", running: "Running…", failed: "Failed",
  stale: "Out of date", blocked: "Waiting"};
const GROUP_LABELS = {
  "auto": "Accepted automatically", "auto, corrected": "Accepted, then corrected by you",
  "human: review": "By you, quick review", "human: transcribe": "By you, typed out",
  "autocompleted: review": "Models' vote (quick-review clips)",
  "autocompleted: transcribe": "Models' vote (type-it-out clips)",
  "unlabelled: review": "Left out (quick-review clips)", "unlabelled: transcribe": "Left out (type-it-out clips)"};

let RUN = null;        // the run view from the server
let LIVE = null;       // the task streaming on this page

async function loadRun(ds, name) {
  RUN = await api("GET", `/api/runs/${ds}/${name}?dev=${DEV}`);
  return RUN;
}

async function renderRun(ds, name) {
  await loadRun(ds, name);
  drawRun();
  const running = RUN.steps.find(s => s.status === "running");
  if (running && running.task) attach(running.task);
  const t = setInterval(async () => {   // pick up changes made elsewhere (another tab, a task)
    if (LIVE || document.hidden || $("#modal").open) return;
    if (["review", "annotate"].includes(activeStep().id)) return;   // would reload the embedded page
    if (document.activeElement && document.activeElement.matches("input, select, textarea")) return;
    const before = JSON.stringify(RUN.steps.map(s => [s.status, s.summary]));
    try {
      await loadRun(ds, name);
      if (JSON.stringify(RUN.steps.map(s => [s.status, s.summary])) !== before) drawRun();
    } catch (_) { /* deleted or server down */ }
  }, 5000);
  onLeave(() => clearInterval(t));
  const hash = () => drawRun();
  window.addEventListener("hashchange", hash);
  onLeave(() => window.removeEventListener("hashchange", hash));
}

function activeStep() {
  const want = location.hash.slice(1);
  return RUN.steps.find(s => s.id === want)
    || RUN.steps.find(s => s.status !== "done" && s.id !== "dataset") || RUN.steps[RUN.steps.length - 1];
}

function stepStatus(s) {
  if (s.status === "todo" && s.needs && s.id !== "dataset") return {cls: "blocked", text: "Waiting"};
  if (s.id === "review" && s.summary) return {cls: "done", text: "Ready"};
  if (s.id === "annotate") {
    if (s.summary && s.summary.saved) return {cls: "done", text: `${s.summary.saved} saved`};
    if (s.summary) return {cls: "todo", text: "Ready"};
  }
  return {cls: s.status, text: STATUS_TEXT[s.status] || s.status};
}

function drawRun() {
  leaveStep();
  const r = RUN.run, step = activeStep();
  const idx = RUN.steps.indexOf(step);
  const prev = RUN.steps[idx - 1], next = RUN.steps[idx + 1];
  const carried = idx > 0 ? `<div class="carried"><b>${esc(r.dataset.name)}</b> ${sourceBadge(r.dataset.source)}
      ${idx > RUN.steps.findIndex(s => s.id === "transcribe") && RUN.steps.some(s => s.id === "transcribe")
        ? `· ${RUN.models.length} models: ${RUN.models.map(m => esc(m.label)).join(", ")}` : ""}</div>` : "";
  view().innerHTML = `<div class="page wide">
    <div class="crumb"><a href="/">Home</a> / ${esc(RUN.job.title)}</div>
    <div class="run-head"><h1>${esc(RUN.job.title)}</h1>
      <span class="muted">${esc(r.dataset.name)}</span> ${sourceBadge(r.dataset.source)}
      ${DEV ? `<span class="muted small mono">${esc(RUN.folder)}</span>` : ""}</div>
    <div class="run-layout">
      ${stepperHtml(RUN.steps, step.id, stepStatus, s => `#${s.id}`)}
      <section class="card step" id="stepCard">
        <div class="step-kicker">Step ${idx + 1} of ${RUN.steps.length}</div>
        <h2>${esc(step.title)}</h2>
        <p class="step-about">${esc(step.about)}</p>
        ${carried}
        <div id="stepBody"></div>
        <div id="runArea"></div>
        <div id="devArea"></div>
        ${["review", "annotate"].includes(step.id) && step.summary ? "" : `<div class="nav-row">
          ${prev ? `<a class="btn" href="#${prev.id}">← ${esc(prev.title)}</a>` : "<span></span>"}
          ${next ? `<a class="btn ${step.status === "done" || ["dataset"].includes(step.id) ? "primary" : ""}"
            href="#${next.id}" id="nextBtn">${esc(next.title)} →</a>` : "<span></span>"}</div>`}
      </section></div></div>`;
  if ($("#nextBtn") && $("#nextBtn").classList.contains("primary")) {
    $("#nextBtn").style.cssText = "background:var(--accent);color:var(--accent-ink);border-color:var(--accent)";
  }
  const body = $("#stepBody");
  (STEP_BODY[step.id] || (() => {}))(step, body);
  drawRunArea(step);
  drawDev(step);
}

// --- Step bodies -----------------------------------------------------------------

const STEP_BODY = {
  dataset(step, body) {
    const s = step.summary;
    body.innerHTML = `<div class="stats">
      <div class="stat"><b>${s.audio_files ?? "?"}</b><span>audio clips</span></div>
      ${s.labels_rows != null ? `<div class="stat"><b>${s.labels_rows}</b><span>existing transcripts</span></div>` : ""}
      ${s.has_answer_key && DEV ? `<div class="stat"><b>Yes</b><span>answer key</span></div>` : ""}</div>
      ${s.notes ? `<p class="muted">${esc(s.notes)}</p>` : ""}
      ${s.deleted ? `<div class="note warn">This dataset has since been deleted. The run's files are kept.</div>` : ""}
      <p class="muted small">A run stays on one dataset. To use another, <a href="/new/${esc(RUN.run.job)}">start a new run</a>.</p>`;
  },

  plant(step, body) {
    const s = RUN.run.settings;
    const hasKey = RUN.run.dataset.has_answer_key;
    const sum = step.summary;
    body.innerHTML = `${hasKey ? settingsHtml(step, false) : ""}
      ${s.plant_mode === "existing" ? `<div class="note info">This run checks against the answer key that
        came with the dataset.</div>` : settingsHtml(step, true, "Error settings")}
      ${sum ? `<div class="stats"><div class="stat hero"><b>${sum.planted}</b><span>transcripts corrupted</span></div>
        ${Object.entries(sum.by_type).map(([k, v]) => `<div class="stat"><b>${v}</b><span>${esc(k.replace("_", " "))}</span></div>`).join("")}</div>
        <div class="scroll"><table class="t"><thead><tr><th>Clip</th><th>Kind</th><th>Before</th><th>After</th></tr></thead>
        <tbody>${sum.examples.map(e => `<tr><td class="mono">${esc(e.file)}</td><td>${esc(e.type)}</td>
          <td>${esc(e.original)}</td><td>${esc(e.corrupted)}</td></tr>`).join("")}</tbody></table></div>` : ""}`;
    bindSettings(step, body);
  },

  transcribe(step, body) {
    const sum = step.summary;
    const n = RUN.models.length;
    const warn = n < 2 ? `<div class="note bad">Add at least two models: the checker compares them.</div>`
      : n < 3 ? `<div class="note warn">With two models, a disagreement can't be settled by a vote. Three or more is better.</div>` : "";
    const gpu = sum.local && !sum.gpu ? `<div class="note warn">No GPU found: local models will be very slow.
      Use catalogue models if you can.</div>` : "";
    const related = (sum.related || []).length ? `<div class="note warn">${sum.related.map(esc).join(". ")}.
      A finetune and its base tend to make the same mistakes, so their agreement counts for less.</div>` : "";
    const langName = sum.language_name;
    const langNote = !sum.language
      ? `<div class="note warn">The models will detect the language themselves. The transcripts are then compared in a
          language-neutral way, which suits any language but is less exact than choosing the language.</div>`
      : !sum.english ? `<div class="note info">The transcripts will be compared in a language-neutral way, and written
          in uppercase without punctuation, in the language's own script. What is accepted automatically was tuned on
          English: the spot check in the next step measures how well it works for ${esc(langName)}.</div>` : "";
    const deaf = sum.models.filter(m => !m.speaks);
    const deafNote = deaf.length ? `<div class="note bad">${deaf.map(m => esc(m.label)).join(", ")}
      ${deaf.length > 1 ? "don't" : "doesn't"} take ${esc(langName)}. Remove ${deaf.length > 1 ? "them" : "it"}, or choose
      another language.</div>` : "";
    const kindBadge = m => m.kind === "gateway" ? '<span class="badge server">Catalogue</span>'
      : m.kind === "local" ? '<span class="badge plain">Local</span>' : '<span class="badge plain">Old model server</span>';
    const sub = m => m.kind === "gateway"
      ? `${esc(m.name)}${m.gateway ? ` · ${esc(m.gateway)}` : ""} · ${esc(m.message)}`
      : m.kind === "local" ? esc(m.model) : esc(m.message);
    const langSetting = META.run_settings.find(x => x.key === "language");
    body.innerHTML = `<div class="grid2">${settingInput(langSetting, RUN.run.settings.language)}</div>
      ${langNote}${warn}${gpu}${related}${deafNote}<div class="card models">${sum.models.map((m, i) => `<div class="model">
        <span class="dot ${m.up && m.speaks ? "ok" : "bad"}" title="${esc(m.speaks ? m.message
          : `Doesn't take ${langName}; it takes ${m.languages.join(", ")}`)}"></span>
        <div class="main"><div class="row" style="gap:8px"><b>${esc(m.label)}</b> ${kindBadge(m)}</div>
          <div class="sub">${sub(m)}${DEV && m.path ? ` · <span class="mono">${esc(m.path)}</span>` : ""}</div></div>
        <span class="status ${m.rows != null ? "done" : "todo"}">${m.rows != null ? `✓ ${m.rows} clips` : "Not transcribed"}</span>
        ${DEV && m.rows != null ? `<button class="small" data-redo="${i}" title="Transcribe again with this model">Redo</button>` : ""}
        <button class="icon" data-remove="${i}" title="Remove" aria-label="Remove ${esc(m.label)}">✕</button>
      </div>`).join("") || `<div class="empty">No models yet.</div>`}
      <div class="add-model" id="addModel"><button id="addBtn">+ Add model</button></div></div>
      ${DEV ? settingsHtml({settings: META.run_settings.filter(x => x.key === "normalizer")},
        true, "Comparing transcripts") : ""}
      ${DEV ? settingsHtml({settings: META.run_settings.filter(x => ["device", "fp16"].includes(x.key))},
        true, "Local model settings") : ""}`;
    $$("[data-remove]", body).forEach(b => b.addEventListener("click", () => {
      const models = RUN.run.models.filter((_, i) => i !== +b.dataset.remove);
      patchRun({models});
    }));
    $$("[data-redo]", body).forEach(b => b.addEventListener("click", () =>
      startStep("transcribe", {force: true, only: [+b.dataset.redo]})));
    $("#addBtn", body).addEventListener("click", () => drawAddModel($("#addModel", body)));
    bindSettings({id: "transcribe"}, body);
  },

  find(step, body) {
    const s = step.summary;
    let html = settingsHtml(step, true);
    if (s) {
      const cal = s.planted != null ? `<div class="stat"><b>${s.caught} / ${s.planted}</b><span>planted errors caught</span></div>
        <div class="stat"><b>${s.precision == null ? "–" : Math.round(100 * s.precision) + "%"}</b><span>of flags are planted errors</span></div>` : "";
      html += `<div class="stats"><div class="stat hero"><b>${s.flagged} of ${s.total}</b><span>transcripts flagged</span></div>${cal}</div>
        <p class="muted small">Scored by: ${esc(s.metric_label)}, flagged at ${s.threshold} or more.</p>
        ${s.top.length ? `<h3 style="margin-top:16px">Most suspicious</h3><div class="scroll"><table class="t">
          <thead><tr><th>Clip</th><th>Transcript</th><th>The models heard</th><th>Why</th></tr></thead><tbody>
          ${s.top.map(t => `<tr><td class="mono">${esc(t.file)}</td><td>${esc(t.transcript)}</td>
            <td class="muted">${esc(t.heard)}</td><td>${suspectHtml(t.suspect)}</td></tr>`).join("")}</tbody></table></div>
          <p class="muted small">Words in red are in the transcript but no model heard them; amber words were
            heard by the models but are missing from the transcript.</p>` : ""}`;
    }
    body.innerHTML = html;
    bindSettings(step, body);
  },

  review(step, body) {
    if (!step.summary) { body.innerHTML = `<div class="note">${esc(step.needs || "Not ready yet.")}</div>`; return; }
    body.innerHTML = `<div class="sticky-bar"><span>Mark each transcript, then use <b>Export verdicts CSV</b> on the page
      to keep your verdicts. Keys: j / k next / previous, p play, 1 / 2 / 3 verdict.</span><span class="grow"></span>
      <a class="btn" href="${esc(step.summary.page)}" target="_blank" rel="noopener">Open in a new tab ↗</a></div>
      <div class="frame-wrap"><iframe src="${esc(step.summary.page)}" title="Review page"></iframe></div>`;
  },

  curves(step, body) {
    const s = step.summary;
    body.innerHTML = s ? `${s.image ? `<img src="${esc(s.image)}" alt="Precision and recall for every score"
        style="width:100%;border-radius:8px;border:1px solid var(--line)">` : ""}
      <h3 style="margin-top:16px">Best threshold for each score</h3><div class="scroll"><table class="t">
      <thead><tr><th>Score</th><th>Threshold</th><th>F1</th><th>Precision</th><th>Recall</th></tr></thead><tbody>
      ${s.best.map(b => `<tr><td>${esc(b.label)}</td><td>${b.threshold}</td><td>${b.f1.toFixed(2)}</td>
        <td>${pct(b.precision)}</td><td>${pct(b.recall)}</td></tr>`).join("")}</tbody></table></div>
      <p class="muted small">To use one in Check transcripts, set its score and threshold under Advanced settings in Find errors.</p>` : "";
  },

  prepare(step, body) {
    const s = step.summary;
    body.innerHTML = `${settingsHtml(step, true)}
      ${s && s.has_human ? `<div class="note warn">You already saved annotations. Preparing again keeps them,
        but the queue may change.</div>` : ""}
      ${s ? `<div class="stats"><div class="stat"><b>${s.auto}</b><span>accepted automatically</span></div>
        <div class="stat hero"><b>${s.review}</b><span>quick review: pick the right word</span></div>
        <div class="stat hero"><b>${s.transcribe}</b><span>type it out: too many disputed words</span></div></div>
        <p class="muted small">${s.review + s.transcribe} of ${s.total} clips need a person.${s.spot ? ` A person also
          checks ${s.spot} of the accepted clips, picked at random (the spot check), to measure how accurate the
          accepted transcripts are.` : ""}</p>` : ""}`;
    bindSettings(step, body);
  },

  annotate(step, body) {
    const s = step.summary;
    if (!s) { body.innerHTML = `<div class="note">${esc(step.needs || "Not ready yet.")}</div>`; return; }
    body.innerHTML = `<div class="sticky-bar"><span id="annCount">Loading the page…</span><span class="grow"></span>
      <button id="annSave">Save progress</button>
      <button class="primary" id="annNext">Save and finish →</button></div>
      <div class="frame-wrap"><iframe id="annFrame" src="${esc(s.page)}" title="Annotation page"></iframe></div>`;
    const page = () => { try { return $("#annFrame").contentWindow.annotationQueue || null; } catch (_) { return null; } };
    const update = () => {
      const p = page(), el = $("#annCount");
      if (!el) return;
      if (!p) { el.textContent = "Loading the page…"; return; }
      const c = p.counts();
      el.innerHTML = `<b>${c.submitted}</b> of ${c.queue} queued clips done on this page${c.spot
        ? `, ${c.spot_done} of ${c.spot} spot checks` : ""} ·
        <span class="muted">${RUN.steps.find(x => x.id === "annotate").summary.saved} saved to the server</span>`;
    };
    const timer = setInterval(update, 1500);
    onLeaveStep(() => clearInterval(timer));
    const save = async () => {
      const p = page();
      if (!p) throw new Error("The annotation page hasn't loaded.");
      const c = p.counts(), saved = s.saved || 0;
      if (c.exported === 0 && saved > 0) return saved;   // nothing on this page; keep what's saved
      if (c.exported < saved && !confirm(`This page has ${c.exported} annotations, but ${saved} are saved ` +
          `on the server (perhaps from another browser). Replace the saved ones with this page's ` +
          `${c.exported}? The previous file is kept as a backup.`)) return saved;
      const n = await p.saveToServer();
      await loadRun(...RUN.run.id.split("/"));
      return n;
    };
    $("#annSave").addEventListener("click", async () => {
      try { toast(`Saved ${await save()} annotations.`); update(); } catch (e) { toast(e.message, true); }
    });
    $("#annNext").addEventListener("click", async () => {
      try { await save(); location.hash = "finish"; } catch (e) { toast(e.message, true); }
    });
    // Save on leaving the step, so Finish sees the latest work
    onLeaveStep(() => {   // keep the server up to date, but never shrink what is saved
      const p = page();
      if (p && p.counts().exported > 0 && p.counts().exported >= (s.saved || 0)) p.saveToServer().catch(() => {});
    });
  },

  finish(step, body) {
    const s = step.summary || {};
    const left = Math.max((s.queue || 0) - (s.saved || 0), 0);
    body.innerHTML = `<div class="note ${left ? "info" : "ok"}">${s.saved || 0} of ${s.queue || 0} queued clips
        annotated and saved.${left ? ` ${left} left.` : ""}</div>
      ${settingsHtml(step, false)}
      ${s.final != null ? `<div class="stats"><div class="stat hero"><b>${s.final}</b><span>final transcripts</span></div>
        <div class="stat"><b>${s.auto}</b><span>accepted from the models</span></div>
        <div class="stat"><b>${s.human}</b><span>by you</span></div>
        ${s.filled ? `<div class="stat"><b>${s.filled}</b><span>filled with the models' vote</span></div>` : ""}</div>
        ${spotHtml(s.spot)}
        <div class="row">${s.set ? `<a class="btn primary-link" href="/transcripts/${esc(s.set)}">View them in Transcripts →</a>` : ""}
        <a class="btn" href="${esc(s.download)}" download="final_labels.csv">Download (CSV)</a></div>
        ${s.set ? `<p class="muted small" style="margin-top:8px">They're kept under <a href="/transcripts">Transcripts</a>,
          even if you delete this run.</p>` : ""}` : ""}`;
    bindSettings(step, body);
  },

  save(step, body) {
    const s = step.summary || {}, p = s.plan, saved = s.saved;
    let html = "";
    if (saved) {
      html += `<div class="note ${step.status === "stale" ? "warn" : "ok"}">Saved as version <b>${esc(saved.version)}</b> of
        ${esc(saved.project)} / ${esc(saved.name)} (<span class="mono">${esc(saved.id || "")}</span>), with the transcripts
        in <span class="mono">${esc(saved.path)}</span>.${step.status === "stale" ? ` The final transcripts have changed
        since: save again to add a version with the new ones.` : ""}</div>`;
    }
    if (s.problem) html += `<div class="note bad">Can't read the dataset in ClearML: ${esc(s.problem)}</div>`;
    if (p) {
      html += `<p>Saving adds version <b>${esc(p.version)}</b> of <b>${esc(p.project)} / ${esc(p.name)}</b>, built on
        version ${esc(p.parent_version)} (the one this run used). It has every file of ${esc(p.parent_version)}, plus the
        final transcripts in <span class="mono">${esc(p.path)}</span>${p.replaces ? ", replacing the transcripts already there" : ""}.
        It is tagged <span class="badge plain">auto</span> <span class="badge plain">asr-annotation</span>.</p>`;
      if (p.newer.length) html += `<div class="note warn">This dataset has a newer version than the one this run used
        (${p.newer.map(esc).join(", ")}). Saving builds on ${esc(p.parent_version)} and leaves out the newer version's changes.
        To save anyway, choose so below.</div>`;
    }
    html += settingsHtml(step, false);
    if (p && p.newer.length) html += settingsHtml(step, true, "If there is a newer version", true);
    body.innerHTML = html;
    bindSettings(step, body);
  },

  accuracy(step, body) {
    const s = step.summary;
    body.innerHTML = s ? `<div class="stats"><div class="stat hero"><b>${pct(s.wer)}</b><span>word error rate overall</span></div></div>
      <div class="scroll"><table class="t"><thead><tr><th>Where the transcript came from</th><th>Clips</th>
        <th>Words</th><th>Word error rate</th><th>Models' draft</th></tr></thead><tbody>
      ${s.groups.map(g => `<tr><td>${esc(GROUP_LABELS[g.group] || g.group)}</td><td>${g.rows}</td><td>${g.words}</td>
        <td>${pct(g.wer)}</td><td class="muted">${pct(g.draft_wer)}</td></tr>`).join("")}</tbody></table></div>
      <p class="muted small">Lower is better. "Models' draft" is how the models' vote alone would have scored on the same clips.</p>` : "";
  },
};

function spotHtml(sp) {
  if (!sp) return "";
  if (!sp.checked) return `<div class="note info">Spot check: none of the ${sp.sampled} accepted clips picked for a
    spot check has been checked yet. Check them in Annotate to measure how accurate the accepted transcripts are.</div>`;
  return `<div class="note ${sp.corrected ? "warn" : "ok"}">Spot check: you checked ${sp.checked} of the
    ${sp.sampled} accepted clips picked at random and corrected ${sp.corrected}. The accepted transcripts' word error
    rate on them is <b>${pct(sp.wer)}</b> (${sp.errors} wrong words in ${sp.words}).${sp.checked < sp.sampled
      ? ` Check the other ${sp.sampled - sp.checked} for a surer measure.` : ""}${sp.checked < 30
      ? " With this few clips the measure is rough." : ""}</div>`;
}

function pct(v) {
  if (v == null || v === "") return "–";
  return `${(100 * Number(v)).toFixed(1)}%`;
}

function suspectHtml(text) {
  return String(text || "").split(/\s+/).filter(Boolean).map(w => w.startsWith("-")
    ? `<span class="suspect miss" title="Heard by the models, missing from the transcript">${esc(w.slice(1))}</span>`
    : `<span class="suspect" title="In the transcript, but no model heard it">${esc(w.replace(/^\+/, ""))}</span>`).join("");
}

// --- Settings ----------------------------------------------------------------------

function settingInput(s, value) {
  const id = `set-${s.key}`;
  if (s.kind === "choice" && !s.advanced) {
    return `<div class="field"><span>${esc(s.label)}</span><div class="choices">${s.choices.map(c => `
      <label class="choice ${String(value) === String(c.value) ? "on" : ""}">
        <input type="radio" name="${id}" value="${esc(c.value)}" data-setting="${esc(s.key)}"
          ${String(value) === String(c.value) ? "checked" : ""}><span>${esc(c.label)}</span></label>`).join("")}
      </div>${s.help ? `<span class="help">${esc(s.help)}</span>` : ""}</div>`;
  }
  if (s.kind === "choice") {
    return `<label class="field"><span>${esc(s.label)}</span><select data-setting="${esc(s.key)}">${s.choices.map(c =>
      `<option value="${esc(c.value)}" ${String(value) === String(c.value) ? "selected" : ""}>${esc(c.label)}</option>`).join("")}
      </select>${s.help ? `<span class="help">${esc(s.help)}</span>` : ""}</label>`;
  }
  if (s.kind === "language") {
    const v = value ?? "";
    const known = s.choices.some(c => c.value === v);
    return `<label class="field"><span>${esc(s.label)}</span><select data-lang="${esc(s.key)}">${s.choices.map(c =>
      `<option value="${esc(c.value)}" ${known && v === c.value ? "selected" : ""}>${esc(c.label)}${c.value ? ` (${esc(c.value)})` : ""}</option>`).join("")}
      <option value="__other" ${known ? "" : "selected"}>Another language (type its code)…</option></select>
      <input type="text" data-setting="${esc(s.key)}" value="${known ? "" : esc(v)}" placeholder="Language code, e.g. bn"
        ${known ? "hidden" : ""} style="margin-top:6px">
      ${s.help ? `<span class="help">${esc(s.help)}</span>` : ""}</label>`;
  }
  if (s.kind === "multi") {
    const vals = value || [];
    return `<div class="field"><span>${esc(s.label)}</span>${s.choices.map(c => `<label class="check">
      <input type="checkbox" data-multi="${esc(s.key)}" value="${esc(c.value)}" ${vals.includes(c.value) ? "checked" : ""}>
      <span>${esc(c.label)}</span></label>`).join("")}</div>`;
  }
  if (s.kind === "flag") {
    return `<label class="check"><input type="checkbox" data-setting="${esc(s.key)}" ${value ? "checked" : ""}>
      <span>${esc(s.label)}</span></label>`;
  }
  return `<label class="field"><span>${esc(s.label)}</span><input type="${s.kind === "number" ? "number" : "text"}"
    step="any" data-setting="${esc(s.key)}" value="${esc(value ?? "")}" placeholder="${s.default == null ? "Default" : ""}">
    ${s.help ? `<span class="help">${esc(s.help)}</span>` : ""}</label>`;
}

/* advanced: draw the step's advanced settings in a collapsed box (else its main ones). */
function settingsHtml(step, advanced, title = "Advanced settings", open = false) {
  const list = (step.settings || []).filter(s => !!s.advanced === advanced && (!s.dev || DEV));
  if (!list.length) return "";
  const inner = list.map(s => settingInput(s, RUN.run.settings[s.key])).join("");
  if (!advanced) return inner;
  return `<details class="adv" ${open ? "open" : ""}><summary>${esc(title)}</summary>
    <div class="body grid2">${inner}</div></details>`;
}

function bindSettings(step, root) {
  const send = (key, value) => patchRun({settings: {[key]: value}, step: step.id});
  $$("[data-setting]", root).forEach(el => el.addEventListener("change", () => {
    let v = el.type === "checkbox" ? el.checked : el.value;
    if (el.type === "number") v = el.value === "" ? null : el.value;
    send(el.dataset.setting, v);
  }));
  $$("[data-lang]", root).forEach(el => el.addEventListener("change", () => {
    const input = $(`[data-setting="${el.dataset.lang}"]`, el.closest(".field"));
    if (el.value === "__other") { input.hidden = false; input.focus(); return; }
    send(el.dataset.lang, el.value);
  }));
  const multi = [...new Set($$("[data-multi]", root).map(el => el.dataset.multi))];
  multi.forEach(key => $$(`[data-multi="${key}"]`, root).forEach(el => el.addEventListener("change", () =>
    send(key, $$(`[data-multi="${key}"]:checked`, root).map(x => x.value)))));
}

async function patchRun(body) {
  try {
    const [ds, name] = RUN.run.id.split("/");
    RUN = await api("PATCH", `/api/runs/${ds}/${name}?dev=${DEV}`, body);
    drawRun();
  } catch (e) {
    toast(e.message, true);
    drawRun();
  }
}

// --- Add a model -------------------------------------------------------------------

async function drawAddModel(box) {
  const {gateways} = await api("GET", "/api/connections");
  let kind = DEV && !gateways.length ? "local" : "gateway";
  let gw = gateways[0] && gateways[0].id;
  let cat = null, q = "";
  const inRun = new Set(RUN.run.models.filter(m => m.kind === "gateway").map(m => `${m.gateway}#${m.model}`));
  const lang = String(RUN.run.settings.language || "").trim().toLowerCase().split(/[-_]/)[0];
  const speaks = m => !lang || !(m.languages || []).length
    || m.languages.some(l => String(l).toLowerCase().split(/[-_]/)[0] === lang);
  const STATUS = {verified: "verified", pending: "verifying soon", running: "verifying", stale: "rebuilt, not re-verified",
    failed: "failed verification"};
  const load = async () => {
    cat = null; draw();
    try { cat = await api("GET", `/api/connections/gateways/${encodeURIComponent(gw)}/models`); }
    catch (e) { cat = {ok: false, message: e.message, models: []}; }
    draw();
  };
  const draw = () => {
    const known = META.known_models;
    const seg = DEV ? `<div class="row" style="margin-bottom:12px"><div class="seg">
        <button data-kind="gateway" class="${kind === "gateway" ? "on" : ""}">Catalogue</button>
        <button data-kind="local" class="${kind === "local" ? "on" : ""}">Local model</button></div>
        <span class="muted small">${kind === "gateway" ? "Sends the audio to a model in a model catalogue."
          : "Loads the model on this machine's GPU (developer mode)."}</span></div>` : "";
    let html = seg;
    if (kind === "gateway") {
      if (!gateways.length) {
        html += `<div class="note">No model catalogue saved. <a href="/connections">Add one in Connections</a>.</div>`;
      } else {
        if (gateways.length > 1) html += `<label class="field"><span>Catalogue</span><select id="pickGw">${gateways.map(g =>
          `<option value="${esc(g.id)}" ${g.id === gw ? "selected" : ""}>${esc(g.name)} (${esc(g.url)})</option>`).join("")}</select></label>`;
        if (!cat) html += `<p class="muted small">Reading the catalogue…</p>`;
        else if (!cat.ok) html += `<div class="note bad">${esc(cat.message)} <a href="/connections">Check Connections</a>.</div>`;
        else {
          const ql = q.toLowerCase();
          const list = cat.models.filter(m => !ql || `${m.id} ${m.name} ${m.tags.join(" ")}`.toLowerCase().includes(ql));
          html += `<div class="browser"><div class="items">
            <div class="item" style="cursor:default"><input type="text" data-q placeholder="Filter by name or tag" value="${esc(q)}" style="width:100%"></div>
            ${list.map(m => {
              const added = inRun.has(`${gw}#${m.id}`), deaf = !speaks(m);
              const ok = m.status === "verified" || !m.status;
              return `<div class="item ${added || deaf ? "muted" : ""}" ${added || deaf ? "" : `data-add="${esc(m.id)}"`}>
                <span class="dot ${m.status === "failed" ? "bad" : ok ? "ok" : ""}"></span>
                <b>${esc(m.name)}</b>${m.name !== m.id ? ` <span class="muted small mono">${esc(m.id)}</span>` : ""}
                ${m.tags.map(t => `<span class="badge plain">${esc(t)}</span>`).join(" ")}
                <span class="muted small">${added ? "already in this run" : deaf ? "doesn't take this run's language"
                  : esc(STATUS[m.status] || m.status || "")}
                ${m.parent ? ` · finetune of ${esc(m.parent)}` : ""}${(m.languages || []).length
                  ? ` · ${esc(m.languages.join(", "))}` : ""}</span></div>`;
            }).join("") || `<div class="item muted">${cat.models.length ? "Nothing matches." : "This catalogue has no speech models."}</div>`}
            </div></div>
            <p class="muted small">Click a model to add it. Listing doesn't start a model: the catalogue starts it on its
              first clip, which can take a while.</p>`;
        }
      }
      html += `<div class="row"><button id="addCancel">Done</button></div>`;
    } else {
      html += `<div class="field"><span>Model</span><select id="pickLocal">
          ${known.map(m => `<option value="${esc(m.id)}">${esc(m.name)}</option>`).join("")}
          <option value="">Other (Hugging Face model id)…</option></select></div>
          <label class="field" id="otherWrap" hidden><span>Hugging Face model id</span>
          <input type="text" id="otherId" placeholder="e.g. facebook/wav2vec2-base-960h"></label>
        <div class="row"><button class="primary" id="addOk">Add</button><button id="addCancel">Cancel</button></div>`;
    }
    box.innerHTML = html;
    $$("[data-kind]", box).forEach(b => b.addEventListener("click", () => {
      kind = b.dataset.kind; if (kind === "gateway" && gw && !cat) load(); else draw(); }));
    const pg = $("#pickGw", box);
    if (pg) pg.addEventListener("change", () => { gw = pg.value; load(); });
    const qi = $("[data-q]", box);
    if (qi) qi.addEventListener("input", () => {
      q = qi.value; const pos = qi.selectionStart; draw();
      const again = $("[data-q]", box); again.focus(); again.setSelectionRange(pos, pos);
    });
    $$("[data-add]", box).forEach(el => el.addEventListener("click", () =>
      patchRun({models: [...RUN.run.models, {kind: "gateway", gateway: gw, model: el.dataset.add}]})));
    const pl = $("#pickLocal", box);
    if (pl) pl.addEventListener("change", () => { $("#otherWrap", box).hidden = pl.value !== ""; });
    $("#addCancel", box).addEventListener("click", () => drawRun());
    const ok = $("#addOk", box);
    if (ok) ok.addEventListener("click", () => {
      const id = pl.value || $("#otherId", box).value.trim();
      if (!id) return toast("Type a model id.", true);
      patchRun({models: [...RUN.run.models, {kind: "local", model: id}]});
    });
  };
  if (kind === "gateway" && gw) load(); else draw();
}

// --- Run button, progress and errors -------------------------------------------------

function drawRunArea(step) {
  const area = $("#runArea");
  if (!area) return;
  if (!RUN_LABELS[step.id] || (step.id === "plant" && RUN.run.settings.plant_mode === "existing")) {
    area.innerHTML = "";
    return;
  }
  const running = step.status === "running" || (LIVE && LIVE.step === step.id);
  const busy = RUN.busy;
  let label = RUN_LABELS[step.id];
  if (step.id === "transcribe") {
    const missing = step.summary.models.filter(m => m.rows == null).length;
    label = missing ? `Transcribe with ${missing} model${missing > 1 ? "s" : ""}` : "All transcripts ready";
  } else if (step.status === "done" || step.status === "stale" || step.status === "failed") {
    label = `${label} again`;
  }
  const disabled = running || !!busy || !!step.needs
    || (step.id === "transcribe" && step.summary.models.every(m => m.rows != null));
  let html = `<div class="run-bar">
    <button class="primary big" id="runBtn" ${disabled ? "disabled" : ""}>${esc(label)}</button>
    ${running ? `<button class="danger" id="stopBtn">Stop</button>` : ""}
    <span class="run-status" id="runStatus"></span></div>
    <div id="progress"></div>`;
  if (step.needs && !running) html += `<p class="muted small">${esc(step.needs)}</p>`;
  if (busy && !running) html += `<p class="muted small">Waiting: ${esc(busy.title)} is running.
    One step runs at a time.</p>`;
  if (step.status === "stale") html = `<div class="note warn">Something earlier in this run changed since this step
    ran. Run it again to bring it up to date.</div>` + html;
  if (step.status === "failed" && !running && step.task) {
    html += `<div class="note bad">This step didn't finish (${esc(step.task.status)}, ${ago(step.task.end)}).
      <details class="details"><summary>Show details</summary><pre class="log" id="failLog">Loading…</pre></details></div>`;
  } else if (step.task && step.task.status === "ok" && !running) {
    html += `<p class="muted small">Last run ${ago(step.task.end)}, took ${duration(step.task.start, step.task.end)}.</p>`;
  }
  area.innerHTML = html;
  const runBtn = $("#runBtn");
  if (runBtn) runBtn.addEventListener("click", () => startStep(step.id, {}));
  const stopBtn = $("#stopBtn");
  if (stopBtn) stopBtn.addEventListener("click", async () => {
    const id = (LIVE && LIVE.task) || (step.task && step.task.id);
    if (id) await api("POST", `/api/tasks/${id}/stop`).catch(e => toast(e.message, true));
  });
  const det = $("details", area);
  if (det) det.addEventListener("toggle", async () => {
    if (!det.open) return;
    const t = await api("GET", `/api/tasks/${step.task.id}`);
    $("#failLog").textContent = t.log.split("\n").slice(-40).join("\n");
  }, {once: true});
  if (LIVE && LIVE.step === step.id) drawProgress();
}

async function startStep(stepId, opts) {
  try {
    const [ds, name] = RUN.run.id.split("/");
    const task = await api("POST", `/api/runs/${ds}/${name}/steps/${stepId}/run`, opts);
    pollCurrent();
    attach(task);
  } catch (e) { toast(e.message, true); }
}

function attach(task) {
  if (LIVE && LIVE.task === task.id) return;
  if (LIVE && LIVE.source) LIVE.source.close();
  LIVE = {task: task.id, step: task.step, start: task.start, log: "", source: null,
          total: (task.commands || []).length || 1};
  const src = new EventSource(`/api/tasks/${task.id}/stream`);
  LIVE.source = src;
  onLeave(() => { src.close(); LIVE = null; });
  // Show the step as running right away
  const st = RUN.steps.find(s => s.id === task.step);
  if (st) { st.status = "running"; st.task = task; }
  drawRun();
  src.onmessage = e => {
    LIVE.log += JSON.parse(e.data).text;
    drawProgress();
    const pre = $("#liveLog");
    if (pre) { pre.textContent = LIVE.log.slice(-60000); pre.scrollTop = pre.scrollHeight; }
  };
  src.addEventListener("end", async e => {
    src.close();
    const done = JSON.parse(e.data);
    LIVE = null;
    pollCurrent();
    const [ds, name] = RUN.run.id.split("/");
    await loadRun(ds, name);
    drawRun();
    if (done.status === "ok") toast(`${META.steps[done.step].title}: done.`);
    else if (done.status === "stopped") toast("Stopped.");
    else toast(`${META.steps[done.step].title} failed. See the details below the button.`, true);
  });
  src.onerror = () => { /* EventSource retries by itself */ };
}

function drawProgress() {
  const box = $("#progress"), status = $("#runStatus");
  if (!box || !LIVE) return;
  const log = LIVE.log;
  const cmds = (log.match(/^\$ /gm) || []).length;
  let text = "Starting…", frac = null;
  if (LIVE.step === "transcribe") {
    const n = LIVE.total;
    const prog = [...log.matchAll(/^\s+(\d+)\/(\d+)\s*$/gm)].pop();
    const sinceLast = log.slice(log.lastIndexOf("\n$ ") + 1);
    const cur = sinceLast.match(/^\s+(\d+)\/(\d+)\s*$/gm);
    const loading = /Loading .* on/.test(sinceLast) && !cur;
    if (cmds) {
      text = `Model ${Math.min(cmds, n)} of ${n}`;
      if (loading) text += " · loading the model";
      else if (cur && prog) {
        const [, d, t] = prog;
        text += ` · ${d} / ${t} clips`;
        frac = ((cmds - 1) + d / t) / n;
      } else text += " · reading the audio";
    }
  } else {
    const phases = PHASES[LIVE.step] || [];
    if (cmds) text = phases[cmds - 1] || "Working";
    frac = phases.length > 1 && cmds ? (cmds - 1) / phases.length : null;
  }
  if (status) status.textContent = `${text} · ${duration(LIVE.start)}`;
  box.innerHTML = frac != null ? `<div class="bar"><i style="width:${Math.round(100 * frac)}%"></i></div>` : "";
}

// --- Developer panel ------------------------------------------------------------------

function drawDev(step) {
  const area = $("#devArea");
  if (!area || !DEV || !step.dev) { if (area) area.innerHTML = ""; return; }
  const d = step.dev;
  const live = LIVE && LIVE.step === step.id;
  area.innerHTML = `<div class="devpanel"><h4>Developer</h4>
    ${d.commands.length ? `<div class="small muted">Commands this step would run, from <code>asr_annotation/</code>
      with <code>PY=${esc(META.python)}</code>:</div><pre class="code">${esc(d.commands.join("\n\n"))}</pre>`
      : d.problem ? `<p class="small muted">${esc(d.problem)}</p>` : ""}
    ${d.outputs.length ? `<div class="small muted">Files</div><ul class="small mono" style="margin:4px 0 10px;padding-left:18px">
      ${d.outputs.map(o => `<li>${o.url ? `<a href="${esc(o.url)}" target="_blank" rel="noopener">${esc(o.path)}</a>`
        : `${esc(o.path)} <span class="muted">(not yet)</span>`}</li>`).join("")}</ul>` : ""}
    ${live ? `<div class="small muted">Log</div><pre class="log" id="liveLog">${esc(LIVE.log)}</pre>`
      : step.task ? `<details class="details"><summary>Last log (${esc(step.task.status)})</summary>
        <pre class="log" id="devLog">Loading…</pre></details>` : ""}
    ${step.id === "transcribe" ? `<button class="small" id="forceAll">Transcribe again with every model</button>` : ""}
  </div>`;
  const det = $("details", area);
  if (det) det.addEventListener("toggle", async () => {
    if (!det.open) return;
    const t = await api("GET", `/api/tasks/${step.task.id}`);
    const pre = $("#devLog");
    pre.textContent = t.log;
    pre.scrollTop = pre.scrollHeight;
  }, {once: true});
  const f = $("#forceAll");
  if (f) f.addEventListener("click", () => startStep("transcribe", {force: true}));
}

// ---------------------------------------------------------------------------
// Transcripts made by Create transcripts
// ---------------------------------------------------------------------------

function setSummary(t) {
  const c = t.counts || {};
  const parts = [`${c.auto || 0} accepted from the models`, `${c.human || 0} by a person`];
  if (c.vote) parts.push(`${c.vote} by the models' vote`);
  return parts.join(" · ");
}

function setDate(t) {
  return new Date(t.saved).toLocaleString(undefined, {day: "numeric", month: "short", year: "numeric",
    hour: "2-digit", minute: "2-digit"});
}

/* The "use these transcripts" action for a set, with what it will do. */
function useSetHtml(t) {
  if (t.used_by.length) return `<span class="muted small">Used by ${t.used_by.map(d => `<a href="/datasets">${esc(d.name)}</a>`).join(", ")}</span>`;
  if (!t.dataset_exists) return "";
  const label = t.dataset_has_labels ? "Make a dataset from these" : `Add to ${t.dataset.name}`;
  const title = t.dataset_has_labels
    ? `${t.dataset.name} already has transcripts, so this makes a new dataset with the same audio and these transcripts.`
    : `${t.dataset.name} has no transcripts yet: these become its transcripts, so you can run Check transcripts on it.`;
  return `<button class="small" data-use="${esc(t.id)}" title="${esc(title)}">${esc(label)}</button>`;
}

function bindUseSet(root) {
  $$("[data-use]", root).forEach(b => b.addEventListener("click", async () => {
    try {
      const r = await api("POST", `/api/transcripts/${b.dataset.use}/use`, {});
      toast(r.how === "attached" ? "Added to the dataset as its transcripts." : "New dataset made with these transcripts.");
      route();
    } catch (e) { toast(e.message, true); }
  }));
}

async function renderTranscripts() {
  const {sets} = await api("GET", "/api/transcripts");
  const row = t => `<div class="ds" data-set="${esc(t.id)}"><div class="main">
      <div class="row" style="gap:8px"><a href="/transcripts/${esc(t.id)}"><b>${esc(t.dataset.name)}</b></a>
        ${sourceBadge(t.dataset.source)} <span class="muted small">${esc(setDate(t))}</span></div>
      <div class="small"><b>${t.rows}</b> transcripts · ${esc(setSummary(t))}${t.wer != null
        ? ` · <span title="Word error rate against the dataset's existing transcripts">${pct(t.wer)} WER</span>` : ""}</div>
      <div class="muted small">${t.run_exists ? `From <a href="/run/${esc(t.run)}#finish">this run</a>` : "Its run has been deleted"}
        ${t.dataset_exists ? "" : " · its dataset has been deleted"}</div></div>
      <div class="row"><a class="btn small" href="/transcripts/${esc(t.id)}">View</a>
        <a class="btn small" href="${esc(t.download)}" download="${esc(t.dataset.id)}_transcripts.csv">Download</a>
        ${useSetHtml(t)}
        <button class="small danger" data-del="${esc(t.id)}">Delete</button>
        <span class="confirm" hidden>Delete these transcripts?
          <button class="small danger" data-yes>Delete</button><button class="small" data-no>Keep</button></span></div></div>`;
  view().innerHTML = `<div class="page">
    <div class="page-head"><div><h1>Transcripts</h1><p class="muted">Every set of transcripts made by
      <a href="/new/create">Create transcripts</a>. They're kept here even if you delete the run, and you can
      listen to each clip, download them, or use them as a dataset's transcripts.</p></div></div>
    <div class="card list">${sets.length ? sets.map(row).join("")
      : `<div class="empty">No transcripts yet. They appear here when a Create transcripts run finishes.</div>`}</div></div>`;
  bindUseSet(view());
  $$("[data-set]").forEach(el => {
    const del = $("[data-del]", el), box = $(".confirm", el);
    del.addEventListener("click", () => { box.hidden = false; del.hidden = true; });
    $("[data-no]", el).addEventListener("click", () => { box.hidden = true; del.hidden = false; });
    $("[data-yes]", el).addEventListener("click", async () => {
      try { await api("DELETE", `/api/transcripts/${el.dataset.set}`); toast("Deleted."); route(); }
      catch (e) { toast(e.message, true); box.hidden = true; del.hidden = false; }
    });
  });
}

async function renderTranscriptSet(ds, name) {
  const t = await api("GET", `/api/transcripts/${ds}/${name}`);
  const filters = [["all", "All"], ["auto", "Accepted from the models"], ["human", "By a person"], ["vote", "Models' vote"]]
    .filter(([k]) => k === "all" || (t.counts[k] || 0) > 0);
  const st = {filter: "all", q: ""};
  view().innerHTML = `<div class="page">
    <div class="crumb"><a href="/transcripts">Transcripts</a> / ${esc(t.dataset.name)}</div>
    <div class="page-head"><div><h1>${esc(t.dataset.name)} ${sourceBadge(t.dataset.source)}</h1>
      <p class="muted">${t.rows} transcripts · ${esc(setSummary(t))} · saved ${esc(setDate(t))}${t.wer != null
        ? ` · ${pct(t.wer)} word error rate` : ""}</p></div><span class="grow"></span>
      <div class="row">${useSetHtml(t)}
        <a class="btn" href="${esc(t.download)}" download="${esc(t.dataset.id)}_transcripts.csv">Download (CSV)</a>
        ${t.run_exists ? `<a class="btn" href="/run/${esc(t.run)}#finish">Open the run</a>` : ""}</div></div>
    <div class="card padded">
      <div class="row" style="margin-bottom:12px"><input type="text" id="q" placeholder="Search the transcripts or clip names"
        style="max-width:340px"><div class="seg">${filters.map(([k, l]) =>
        `<button data-f="${k}" class="${k === "all" ? "on" : ""}">${esc(l)}</button>`).join("")}</div>
        <span class="muted small" id="shown"></span></div>
      <div class="scroll"><table class="t"><thead><tr><th style="width:44px"></th><th>Clip</th><th>Transcript</th>
        <th>Where it came from</th></tr></thead><tbody id="rows"></tbody></table></div></div>
    ${t.dataset_exists ? "" : `<p class="muted small">This dataset has been deleted, so the audio can't be played.</p>`}</div>`;
  bindUseSet(view());
  const audio = new Audio();
  let playing = null;
  const draw = () => {
    const q = st.q.toLowerCase();
    const items = t.items.filter(i => (st.filter === "all" || i.source === st.filter)
      && (!q || i.text.toLowerCase().includes(q) || i.file.toLowerCase().includes(q)));
    $("#shown").textContent = `${items.length} shown`;
    $("#rows").innerHTML = items.map(i => `<tr>
      <td>${i.audio ? `<button class="icon" data-play="${esc(i.audio)}" aria-label="Play ${esc(i.file)}">${playing === i.audio ? "❚❚" : "▶"}</button>` : ""}</td>
      <td class="mono">${esc(i.file)}</td><td>${esc(i.text)}</td>
      <td><span class="badge ${i.source === "human" ? "server" : i.source === "vote" ? "dev" : "plain"}">${esc(t.source_labels[i.source])}</span></td></tr>`).join("")
      || `<tr><td colspan="4" class="empty">Nothing matches.</td></tr>`;
    $$("[data-play]").forEach(b => b.addEventListener("click", () => {
      if (playing === b.dataset.play) { audio.pause(); playing = null; }
      else { audio.src = b.dataset.play; audio.play().catch(e => toast(`Can't play it: ${e.message}`, true)); playing = b.dataset.play; }
      draw();
    }));
  };
  audio.addEventListener("ended", () => { playing = null; draw(); });
  onLeave(() => audio.pause());
  $("#q").addEventListener("input", e => { st.q = e.target.value; draw(); });
  $$("[data-f]").forEach(b => b.addEventListener("click", () => {
    st.filter = b.dataset.f;
    $$("[data-f]").forEach(x => x.classList.toggle("on", x === b));
    draw();
  }));
  draw();
}

// ---------------------------------------------------------------------------
// Datasets
// ---------------------------------------------------------------------------

async function renderDatasets() {
  const [{datasets}, conns] = await Promise.all([api("GET", "/api/datasets"), api("GET", "/api/connections")]);
  const actions = d => `<div class="row" data-actions="${esc(d.id)}">
    <button class="small" data-edit="${esc(d.id)}">Edit</button>
    <button class="small danger" data-del="${esc(d.id)}">Delete</button>
    <span class="confirm" hidden>Delete? Runs keep their files.
      <button class="small danger" data-yes>Delete</button><button class="small" data-no>Keep</button></span></div>`;
  view().innerHTML = `<div class="page">
    <div class="page-head"><div><h1>Datasets</h1><p class="muted">A dataset is audio in one place, and its
      existing transcripts if it has them. Each one is either a local folder or a MinIO folder.</p></div>
      <span class="grow"></span><button class="primary" id="addDs">+ Add dataset</button></div>
    ${groupBySource(datasets, d => datasetRow(d, {actions: actions(d)}))}</div>`;
  $("#addDs").addEventListener("click", () => datasetModal(null, conns));
  $$("[data-edit]").forEach(b => b.addEventListener("click", () =>
    datasetModal(datasets.find(d => d.id === b.dataset.edit), conns)));
  $$("[data-del]").forEach(b => {
    const row = b.closest("[data-actions]"), box = $(".confirm", row);
    b.addEventListener("click", () => { box.hidden = false; b.hidden = true; });
    $("[data-no]", row).addEventListener("click", () => { box.hidden = true; b.hidden = false; });
    $("[data-yes]", row).addEventListener("click", async () => {
      try { await api("DELETE", `/api/datasets/${b.dataset.del}`); toast("Dataset deleted."); route(); }
      catch (e) { toast(e.message, true); }
    });
  });
}

/* A folder / file browser over a local folder (inside auditing/), a MinIO bucket or a ClearML dataset. */
function browser(el, opts) {
  // opts: {kind: "local"|"minio"|"clearml", conn, pick: "folder"|"file", path, bucket, prefix,
  //        dataset, folder, onPick}
  if (opts.kind === "clearml") return clearmlBrowser(el, opts);
  const st = {path: opts.path || "", bucket: opts.bucket || "", prefix: opts.prefix || "", picked: null};
  const load = async () => {
    el.innerHTML = `<div class="browser"><div class="items"><div class="item muted">Loading…</div></div></div>`;
    try {
      let data;
      if (opts.kind === "local") data = await api("GET", `/api/browse/local?path=${encodeURIComponent(st.path)}`);
      else data = await api("GET", `/api/connections/minio/${opts.conn}/browse?bucket=${encodeURIComponent(st.bucket)}&prefix=${encodeURIComponent(st.prefix)}`);
      draw(data);
    } catch (e) {
      el.innerHTML = `<div class="note bad">${esc(e.message)}</div>`;
    }
  };
  const draw = data => {
    let crumbs, items = "", foot = "";
    if (opts.kind === "local") {
      const parts = data.path ? data.path.split("/") : [];
      crumbs = `<a href="#" data-go="">${esc(data.root)}</a>` + parts.map((p, i) =>
        ` / <a href="#" data-go="${esc(parts.slice(0, i + 1).join("/"))}">${esc(p)}</a>`).join("");
      if (data.parent != null) items += `<div class="item" data-go="${esc(data.parent)}">↩ Up</div>`;
      items += data.folders.map(f => `<div class="item" data-go="${esc(data.path ? data.path + "/" + f : f)}">📁 ${esc(f)}</div>`).join("");
      if (opts.pick === "file") items += data.files.map(f => `<div class="item" data-file="${esc(f.path)}">📄 ${esc(f.name)}
        <span class="muted small">${Math.round(f.size / 1024)} KB</span></div>`).join("");
      if (opts.pick === "folder") foot = `<span class="muted small">${data.audio_files} audio files in this folder</span>
        <span class="grow"></span><button class="primary small" data-use ${data.audio_files ? "" : "disabled"}>Use this folder</button>`;
    } else if (!data.bucket) {
      crumbs = "Buckets";
      items = data.buckets.map(b => `<div class="item" data-bucket="${esc(b)}">🪣 ${esc(b)}</div>`).join("")
        || `<div class="item muted">No buckets.</div>`;
    } else {
      const parts = data.prefix ? data.prefix.replace(/\/$/, "").split("/") : [];
      crumbs = `<a href="#" data-bucket="">Buckets</a> / <a href="#" data-prefix="">${esc(data.bucket)}</a>` + parts.map((p, i) =>
        ` / <a href="#" data-prefix="${esc(parts.slice(0, i + 1).join("/") + "/")}">${esc(p)}</a>`).join("");
      items += `<div class="item" data-prefix="${esc(parts.slice(0, -1).join("/") + (parts.length > 1 ? "/" : ""))}"
        ${parts.length ? "" : 'data-bucket=""'}>↩ Up</div>`;
      items += data.folders.map(f => `<div class="item" data-prefix="${esc(f)}">📁 ${esc(f.slice(data.prefix.length).replace(/\/$/, ""))}</div>`).join("");
      if (opts.pick === "file") items += data.files.map(f => `<div class="item" data-key="${esc(f.key)}">📄 ${esc(f.name)}</div>`).join("");
      if (opts.pick === "folder") foot = `<span class="muted small">${data.audio_files} audio files in this folder</span>
        <span class="grow"></span><button class="primary small" data-use ${data.audio_files ? "" : "disabled"}>Use this folder</button>`;
    }
    el.innerHTML = `<div class="browser"><div class="crumbs">${crumbs}</div><div class="items">${items ||
      '<div class="item muted">Empty.</div>'}</div>${foot ? `<div class="foot">${foot}</div>` : ""}</div>`;
    $$("[data-go]", el).forEach(a => a.addEventListener("click", e => { e.preventDefault(); st.path = a.dataset.go; load(); }));
    $$("[data-bucket]", el).forEach(a => a.addEventListener("click", e => {
      e.preventDefault(); st.bucket = a.dataset.bucket; st.prefix = ""; load(); }));
    $$("[data-prefix]:not([data-bucket])", el).forEach(a => a.addEventListener("click", e => {
      e.preventDefault(); st.prefix = a.dataset.prefix; load(); }));
    $$("[data-file]", el).forEach(a => a.addEventListener("click", () => opts.onPick({type: "local", path: a.dataset.file})));
    $$("[data-key]", el).forEach(a => a.addEventListener("click", () => opts.onPick({type: "minio", key: a.dataset.key})));
    const use = $("[data-use]", el);
    if (use) use.addEventListener("click", () => opts.onPick(opts.kind === "local"
      ? {type: "local", path: data.path} : {bucket: data.bucket, prefix: data.prefix}));
  };
  load();
}

/* Browse a ClearML connection: its dataset versions, then the folders and CSV files inside one. */
function clearmlBrowser(el, opts) {
  const st = {dataset: opts.dataset || "", folder: opts.folder || "", q: ""};
  const base = `/api/connections/clearml/${encodeURIComponent(opts.conn)}/browse`;
  const load = async () => {
    el.innerHTML = `<div class="browser"><div class="items"><div class="item muted">Loading…</div></div></div>`;
    try {
      draw(await api("GET", st.dataset
        ? `${base}?dataset=${encodeURIComponent(st.dataset)}&folder=${encodeURIComponent(st.folder)}` : base));
    } catch (e) { el.innerHTML = `<div class="note bad">${esc(e.message)}</div>`; }
  };
  const draw = data => {
    let crumbs, items = "", foot = "";
    if (!st.dataset) {
      crumbs = "Datasets";
      const q = st.q.toLowerCase();
      const list = data.datasets.filter(d => !q || `${d.project} ${d.name} ${d.version}`.toLowerCase().includes(q));
      items = `<div class="item" style="cursor:default"><input type="text" data-q placeholder="Filter by project or name"
          value="${esc(st.q)}" style="width:100%"></div>` + list.map(d => `<div class="item" data-ds="${esc(d.id)}">
          🗂 ${esc(d.project ? d.project + " / " : "")}<b>${esc(d.name)}</b> ${d.version ? `<span class="badge plain">${esc(d.version)}</span>` : ""}
          <span class="muted small">${d.files != null ? `${d.files} files` : ""}${d.updated ? ` · ${ago(d.updated)}` : ""}</span></div>`).join("")
        + (list.length ? "" : `<div class="item muted">${data.datasets.length ? "Nothing matches." : "No finished dataset versions."}</div>`);
    } else {
      const ds = data.dataset;
      const parts = data.folder ? data.folder.split("/") : [];
      crumbs = `<a href="#" data-ds="">Datasets</a> / <a href="#" data-folder="">${esc(ds.name)} ${esc(ds.version)}</a>` +
        parts.map((p, i) => ` / <a href="#" data-folder="${esc(parts.slice(0, i + 1).join("/"))}">${esc(p)}</a>`).join("");
      items += parts.length ? `<div class="item" data-folder="${esc(parts.slice(0, -1).join("/"))}">↩ Up</div>`
        : `<div class="item" data-ds="">↩ All datasets</div>`;
      items += data.folders.map(f => `<div class="item" data-folder="${esc(data.folder ? data.folder + "/" + f : f)}">📁 ${esc(f)}</div>`).join("");
      if (opts.pick === "file") items += data.files.map(f => `<div class="item" data-path="${esc(f.path)}">📄 ${esc(f.name)}
        ${f.size != null ? `<span class="muted small">${Math.round(f.size / 1024)} KB</span>` : ""}</div>`).join("");
      if (opts.pick === "folder") foot = `<span class="muted small">${data.audio_files} audio files${data.folder ? " in this folder" : ""}</span>
        <span class="grow"></span><button class="primary small" data-use ${data.audio_files ? "" : "disabled"}>Use ${data.folder ? "this folder" : "this dataset"}</button>`;
    }
    el.innerHTML = `<div class="browser"><div class="crumbs">${crumbs}</div><div class="items">${items ||
      '<div class="item muted">Empty.</div>'}</div>${foot ? `<div class="foot">${foot}</div>` : ""}</div>`;
    const qi = $("[data-q]", el);
    if (qi) qi.addEventListener("input", () => {
      st.q = qi.value; const pos = qi.selectionStart; draw(data);
      const again = $("[data-q]", el); again.focus(); again.setSelectionRange(pos, pos);
    });
    $$("[data-ds]", el).forEach(a => a.addEventListener("click", e => {
      e.preventDefault(); st.dataset = a.dataset.ds; st.folder = ""; load(); }));
    $$("[data-folder]", el).forEach(a => a.addEventListener("click", e => {
      e.preventDefault(); st.folder = a.dataset.folder; load(); }));
    $$("[data-path]", el).forEach(a => a.addEventListener("click", () => opts.onPick({type: "clearml", path: a.dataset.path})));
    const use = $("[data-use]", el);
    if (use) use.addEventListener("click", () => opts.onPick({dataset_id: data.dataset.id, folder: data.folder,
      title: `${data.dataset.name} ${data.dataset.version}`.trim()}));
  };
  load();
}

function datasetModal(existing, conns) {
  const d = existing ? JSON.parse(JSON.stringify(existing)) : {name: "", notes: "", source: {type: null}, labels: null, answer_key: null};
  const m = openModal(existing ? `Edit ${existing.name}` : "Add a dataset", "", `<span class="muted small grow" id="dsErr"></span>
    <button data-cancel>Cancel</button><button class="primary" id="dsSave">Save</button>`);
  $("[data-cancel]", m).addEventListener("click", () => m.close());
  const body = $(".modal-body", m);

  const fileLine = (ref, what) => ref
    ? `<span class="mono small">${esc(ref.type === "minio" ? `${d.source.bucket}/${ref.key} (MinIO)`
      : ref.type === "clearml" ? `${ref.path} (in the ClearML dataset)` : ref.path)}</span>`
    : `<span class="muted small">None</span>`;

  const draw = () => {
    const type = d.source.type;
    let html = "";
    if (!existing) {
      html += `<div class="field"><span>Where is the audio?</span><div class="type-pick">
        <button data-type="local" class="${type === "local" ? "on" : ""}"><b>${sourceBadge("local")} Local folder</b>
          <span>A folder on this machine, inside ${esc(META.root.split("/").pop())}/.</span></button>
        <button data-type="minio" class="${type === "minio" ? "on" : ""}"><b>${sourceBadge("minio")} MinIO</b>
          <span>A folder in a MinIO bucket. Needs a connection.</span></button>
        <button data-type="clearml" class="${type === "clearml" ? "on" : ""}"><b>${sourceBadge("clearml")} ClearML</b>
          <span>A version of a ClearML dataset, read in place. Needs a connection.</span></button></div></div>`;
    } else {
      html += `<p>${sourceBadge(type)} <span class="muted small">A dataset's source can't change; add a new dataset instead.</span></p>`;
    }
    if (type) {
      html += `<label class="field"><span>Name</span><input type="text" id="dsName" value="${esc(d.name)}"
          placeholder="e.g. Call centre, March"></label>
        <label class="field"><span>Notes <span class="muted">(optional)</span></span>
          <input type="text" id="dsNotes" value="${esc(d.notes)}"></label>`;
      if (type === "minio") {
        html += `<label class="field"><span>Connection</span><select id="dsConn">${conns.minio.map(c =>
          `<option value="${esc(c.id)}" ${d.source.connection === c.id ? "selected" : ""}>${esc(c.name)} (${esc(c.endpoint)})</option>`).join("")}
          </select>${conns.minio.length ? "" : `<span class="help">No MinIO connections. <a href="/connections">Add one</a> first.</span>`}</label>`;
      }
      if (type === "clearml") {
        html += `<label class="field"><span>Connection</span><select id="dsConn" ${existing ? "disabled" : ""}>${conns.clearml.map(c =>
          `<option value="${esc(c.id)}" ${d.source.connection === c.id ? "selected" : ""}>${esc(c.name)} (${esc(c.api)})</option>`).join("")}
          </select>${conns.clearml.length ? "" : `<span class="help">No ClearML connections. <a href="/connections">Add one</a> first.</span>`}</label>`;
      }
      const loc = type === "local" ? d.source.path
        : type === "clearml" ? d.source.dataset_id && datasetLocation(d)
        : d.source.bucket && `${d.source.bucket}/${d.source.prefix || ""}`;
      html += `<div class="field"><span>${type === "clearml" ? "Dataset version" : "Audio folder"}</span><div class="row">
          ${loc ? `<span class="mono">${esc(loc)}</span>` : `<span class="muted">Not chosen</span>`}
          <button class="small" id="pickAudio">${loc ? "Change" : "Choose…"}</button></div><div id="audioBrowser"></div></div>
        <div class="field"><span>Existing transcripts <span class="muted">(optional, CSV with file_name and annotation)</span></span>
          <div class="row">${fileLine(d.labels)} <button class="small" id="pickLabels">Choose…</button>
          ${d.labels ? `<button class="small link" id="clearLabels">Remove</button>` : ""}</div><div id="labelsBrowser"></div></div>`;
      if (DEV) html += `<div class="field"><span>Answer key <span class="badge dev">Developer</span>
          <span class="muted">(only for transcripts with planted errors)</span></span>
          <div class="row">${fileLine(d.answer_key)} <button class="small" id="pickKey">Choose…</button>
          ${d.answer_key ? `<button class="small link" id="clearKey">Remove</button>` : ""}</div><div id="keyBrowser"></div></div>`;
    }
    body.innerHTML = html;
    $$("[data-type]", body).forEach(b => b.addEventListener("click", () => {
      const pool = conns[b.dataset.type] || [];
      d.source = {type: b.dataset.type, connection: pool[0] && pool[0].id};
      d.labels = d.answer_key = null;
      draw();
    }));
    const keep = () => {
      if ($("#dsName", body)) d.name = $("#dsName", body).value;
      if ($("#dsNotes", body)) d.notes = $("#dsNotes", body).value;
      if ($("#dsConn", body) && d.source.connection !== $("#dsConn", body).value) {
        d.source.connection = $("#dsConn", body).value;
        if (type === "clearml") {   // another server: the chosen dataset and files don't apply
          d.source.dataset_id = d.source.folder = d.source.title = undefined;
          d.labels = d.answer_key = null;
          draw();
        }
      }
    };
    $$("input, select", body).forEach(el => el.addEventListener("change", keep));
    const pickFile = (target, slot) => {
      keep();
      const holder = $(`#${slot}`, body);
      if (type === "clearml" && !d.source.dataset_id) return toast("Choose the dataset version first.", true);
      const where = type === "minio" || type === "clearml" ? `<div class="row" style="margin:6px 0"><div class="seg">
          <button data-where="local" ${type === "clearml" ? "" : 'class="on"'}>On this machine</button>
          <button data-where="${type}" ${type === "clearml" ? 'class="on"' : ""}>${type === "clearml" ? "In the dataset" : "In the bucket"}</button></div></div>` : "";
      holder.innerHTML = `${where}<div class="b"></div>`;
      const open = kind => browser($(".b", holder), {kind, conn: d.source.connection, pick: "file",
        path: "DATA", bucket: d.source.bucket, prefix: d.source.prefix,
        dataset: d.source.dataset_id, folder: "",
        onPick: ref => { d[target] = ref; draw(); }});
      $$("[data-where]", holder).forEach(b => b.addEventListener("click", () => {
        $$("[data-where]", holder).forEach(x => x.classList.toggle("on", x === b));
        open(b.dataset.where);
      }));
      open(type === "clearml" ? "clearml" : "local");
    };
    const pa = $("#pickAudio", body);
    if (pa) pa.addEventListener("click", () => {
      keep();
      if (type !== "local" && !d.source.connection) return toast("Choose a connection first.", true);
      browser($("#audioBrowser", body), {kind: type, conn: d.source.connection, pick: "folder",
        path: type === "local" ? (d.source.path || "DATA") : "", bucket: d.source.bucket, prefix: d.source.prefix,
        dataset: d.source.dataset_id, folder: d.source.folder,
        onPick: ref => {
          if (type === "local") d.source.path = ref.path;
          else if (type === "clearml") {
            if (d.source.dataset_id !== ref.dataset_id) {   // another dataset: its files don't apply
              if (d.labels && d.labels.type === "clearml") d.labels = null;
              if (d.answer_key && d.answer_key.type === "clearml") d.answer_key = null;
            }
            Object.assign(d.source, ref);
          }
          else { d.source.bucket = ref.bucket; d.source.prefix = ref.prefix; }
          draw();
        }});
    });
    const pl = $("#pickLabels", body);
    if (pl) pl.addEventListener("click", () => pickFile("labels", "labelsBrowser"));
    const pk = $("#pickKey", body);
    if (pk) pk.addEventListener("click", () => pickFile("answer_key", "keyBrowser"));
    const cl = $("#clearLabels", body);
    if (cl) cl.addEventListener("click", () => { keep(); d.labels = null; d.answer_key = null; draw(); });
    const ck = $("#clearKey", body);
    if (ck) ck.addEventListener("click", () => { keep(); d.answer_key = null; draw(); });
    m._keep = keep;
  };
  draw();
  $("#dsSave", m).addEventListener("click", async () => {
    if (m._keep) m._keep();
    try {
      const payload = {name: d.name, notes: d.notes, source: d.source, labels: d.labels, answer_key: d.answer_key};
      const res = existing ? await api("PUT", `/api/datasets/${existing.id}`, payload)
        : await api("POST", "/api/datasets", payload);
      m.close();
      toast(res.audio_changed ? "Saved. Its audio moved, so models will transcribe it again." : "Dataset saved.");
      route();
    } catch (e) { $("#dsErr", m).textContent = e.message; $("#dsErr", m).style.color = "var(--bad)"; }
  });
}

// ---------------------------------------------------------------------------
// Connections
// ---------------------------------------------------------------------------

async function renderConnections() {
  const [conns, status] = await Promise.all([api("GET", "/api/connections"),
    api("GET", "/api/gateways/status").catch(() => ({}))]);
  const minioRow = c => `<div class="ds" data-row="${esc(c.id)}"><div class="main">
      <div class="row" style="gap:8px"><b>${esc(c.name)}</b> ${sourceBadge("minio")}</div>
      <div class="loc">${esc(c.endpoint)} · key ${esc(c.access_key || "(none)")}</div>
      <div class="small" data-test-result></div></div>
      <div class="row"><button class="small" data-test="${esc(c.id)}">Test</button>
      <button class="small" data-edit-minio="${esc(c.id)}">Edit</button>
      <button class="small danger" data-del-kind="minio" data-del="${esc(c.id)}">Delete</button></div></div>`;
  const clearmlRow = c => `<div class="ds" data-row="${esc(c.id)}"><div class="main">
      <div class="row" style="gap:8px"><b>${esc(c.name)}</b> ${sourceBadge("clearml")}</div>
      <div class="loc">${esc(c.api)} · key ${esc(c.access_key || "(none)")}${c.s3_endpoint ? ` · storage ${esc(c.s3_endpoint)}` : ""}</div>
      <div class="small" data-test-result></div></div>
      <div class="row"><button class="small" data-test-clearml="${esc(c.id)}">Test</button>
      <button class="small" data-edit-clearml="${esc(c.id)}">Edit</button>
      <button class="small danger" data-del-kind="clearml" data-del="${esc(c.id)}">Delete</button></div></div>`;
  const gatewayRow = g => {
    const h = status[g.id] || {};
    return `<div class="ds" data-row="${esc(g.id)}"><span class="dot ${h.ok ? "ok" : "bad"}" style="margin-top:6px"></span><div class="main">
      <div class="row" style="gap:8px"><b>${esc(g.name)}</b> <span class="badge server">Model catalogue</span></div>
      <div class="loc">${esc(g.url)}</div>
      <div class="small ${h.ok ? "" : "muted"}" data-test-result>${esc(h.message || "")}${h.ok && h.models.length
        ? ` <span class="muted">${h.models.slice(0, 6).map(m => esc(m.id)).join(", ")}${h.models.length > 6 ? ", …" : ""}</span>` : ""}</div></div>
      <div class="row"><button class="small" data-test-gw="${esc(g.id)}">Test</button>
      <button class="small" data-edit-gw="${esc(g.id)}">Edit</button>
      <button class="small danger" data-del-kind="gateways" data-del="${esc(g.id)}">Delete</button></div></div>`;
  };
  view().innerHTML = `<div class="page">
    <div class="page-head"><div><h1>Connections</h1><p class="muted">Places outside this app: MinIO stores and ClearML
      servers that hold audio, and model catalogues whose models transcribe it.</p></div></div>
    <div class="section"><div class="section-head"><h2>ClearML</h2><span class="grow"></span>
      <button id="addClearml">+ Add ClearML connection</button></div>
      <div class="card list">${conns.clearml.map(clearmlRow).join("") || `<div class="empty">No ClearML connections.</div>`}</div></div>
    <div class="section"><div class="section-head"><h2>MinIO</h2><span class="grow"></span>
      <button id="addMinio">+ Add MinIO connection</button></div>
      <div class="card list">${conns.minio.map(minioRow).join("") || `<div class="empty">No MinIO connections.</div>`}</div></div>
    <div class="section"><div class="section-head"><h2>Model catalogues</h2><span class="grow"></span>
      <button id="addGw">+ Add model catalogue</button></div>
      <div class="card list">${conns.gateways.map(gatewayRow).join("") || `<div class="empty">No model catalogues.</div>`}</div>
      ${DEV ? `<p class="muted small" style="margin-top:8px">For a local stand-in of the catalogue, run
        <code>./start_mock_gateway.sh</code> from <code>asr_annotation/</code> (it answers on port 8700).</p>` : ""}</div></div>`;
  $("#addMinio").addEventListener("click", () => minioModal(null));
  $("#addGw").addEventListener("click", () => gatewayModal(null));
  $$("[data-edit-gw]").forEach(b => b.addEventListener("click", () =>
    gatewayModal(conns.gateways.find(g => g.id === b.dataset.editGw))));
  $$("[data-test-gw]").forEach(b => b.addEventListener("click", async () => {
    const out = $("[data-test-result]", b.closest("[data-row]"));
    out.textContent = "Testing…";
    const g = conns.gateways.find(x => x.id === b.dataset.testGw);
    const r = await api("POST", "/api/connections/gateways/test", {url: g.url});
    out.innerHTML = `<span style="color:var(${r.ok ? "--ok" : "--bad"})">${esc(r.message)}</span>`;
  }));
  $("#addClearml").addEventListener("click", () => clearmlModal(null));
  $$("[data-edit-clearml]").forEach(b => b.addEventListener("click", () =>
    clearmlModal(conns.clearml.find(c => c.id === b.dataset.editClearml))));
  $$("[data-test-clearml]").forEach(b => b.addEventListener("click", async () => {
    const out = $("[data-test-result]", b.closest("[data-row]"));
    out.textContent = "Testing…";
    const c = conns.clearml.find(x => x.id === b.dataset.testClearml);
    const r = await api("POST", "/api/connections/clearml/test", c);
    out.innerHTML = `<span style="color:var(${r.ok ? "--ok" : "--bad"})">${esc(r.message)}</span>`;
  }));
  $$("[data-edit-minio]").forEach(b => b.addEventListener("click", () =>
    minioModal(conns.minio.find(c => c.id === b.dataset.editMinio))));
  $$("[data-test]").forEach(b => b.addEventListener("click", async () => {
    const out = $("[data-test-result]", b.closest("[data-row]"));
    out.textContent = "Testing…";
    const c = conns.minio.find(x => x.id === b.dataset.test);
    const r = await api("POST", "/api/connections/minio/test", {id: c.id, endpoint: c.endpoint, access_key: c.access_key});
    out.innerHTML = `<span style="color:var(${r.ok ? "--ok" : "--bad"})">${esc(r.message)}</span>`;
  }));
  $$("[data-del]").forEach(b => b.addEventListener("click", async () => {
    if (b.dataset.armed !== "1") { b.dataset.armed = "1"; b.textContent = "Click again to delete"; return; }
    try { await api("DELETE", `/api/connections/${b.dataset.delKind}/${b.dataset.del}`); toast("Deleted."); route(); }
    catch (e) { toast(e.message, true); b.dataset.armed = ""; b.textContent = "Delete"; }
  }));
}

function minioModal(c) {
  const m = openModal(c ? `Edit ${c.name}` : "Add a MinIO connection", `
    <label class="field"><span>Name</span><input type="text" id="cName" value="${esc(c ? c.name : "")}" placeholder="e.g. Team MinIO"></label>
    <label class="field"><span>Endpoint</span><input type="url" id="cEndpoint" value="${esc(c ? c.endpoint : "http://localhost:9000")}"></label>
    <label class="field"><span>Access key</span><input type="text" id="cKey" value="${esc(c ? c.access_key : "")}" autocomplete="off"></label>
    <label class="field"><span>Secret key</span><input type="password" id="cSecret" autocomplete="new-password"
      placeholder="${c && c.has_secret ? "Saved. Leave empty to keep it." : ""}">
      <span class="help">Kept on this machine in asr_annotation/workspace/connections.json, and never sent back to the browser.</span></label>
    <div id="cTest" class="small"></div>`,
    `<button id="cTestBtn">Test connection</button><span class="grow"></span><button data-cancel>Cancel</button>
     <button class="primary" id="cSave">Save</button>`);
  $("[data-cancel]", m).addEventListener("click", () => m.close());
  const fields = () => ({id: c && c.id, name: $("#cName").value, endpoint: $("#cEndpoint").value,
    access_key: $("#cKey").value, secret_key: $("#cSecret").value});
  $("#cTestBtn").addEventListener("click", async () => {
    $("#cTest").textContent = "Testing…";
    const r = await api("POST", "/api/connections/minio/test", fields());
    $("#cTest").innerHTML = `<div class="note ${r.ok ? "ok" : "bad"}">${esc(r.message)}${r.buckets.length
      ? ` Buckets: ${r.buckets.map(esc).join(", ")}.` : ""}</div>`;
  });
  $("#cSave").addEventListener("click", async () => {
    try {
      const f = fields();
      await api(c ? "PUT" : "POST", c ? `/api/connections/minio/${c.id}` : "/api/connections/minio", f);
      m.close(); toast("Connection saved."); route();
    } catch (e) { $("#cTest").innerHTML = `<div class="note bad">${esc(e.message)}</div>`; }
  });
}

function clearmlModal(c) {
  const v = k => esc(c ? c[k] || "" : "");
  const m = openModal(c ? `Edit ${c.name}` : "Add a ClearML connection", `
    <label class="field"><span>Name</span><input type="text" id="cName" value="${v("name")}" placeholder="e.g. Team ClearML"></label>
    <label class="field"><span>API server</span><input type="url" id="cApi" value="${esc(c ? c.api : "http://localhost:8008")}">
      <span class="help">The api_server address in clearml.conf (usually port 8008), not the web page.</span></label>
    <label class="field"><span>Access key</span><input type="text" id="cKey" value="${v("access_key")}" autocomplete="off"></label>
    <label class="field"><span>Secret key</span><input type="password" id="cSecret" autocomplete="new-password"
      placeholder="${c && c.has_secret ? "Saved. Leave empty to keep it." : ""}">
      <span class="help">From the ClearML web page: Settings → Workspace → Create new credentials. Kept on this machine in
        asr_annotation/workspace/connections.json, and never sent back to the browser.</span></label>
    <details class="adv" ${c && c.s3_endpoint ? "open" : ""}><summary>Dataset storage in S3 / MinIO (optional)</summary><div class="body">
      <p class="muted small" style="margin-top:0">Only if this ClearML keeps dataset files in S3 or MinIO rather than on its own
        file server. Leave empty to use the S3 keys from this machine's environment.</p>
      <label class="field"><span>S3 endpoint</span><input type="url" id="cS3" value="${v("s3_endpoint")}" placeholder="e.g. http://minio.internal:9000"></label>
      <label class="field"><span>S3 access key</span><input type="text" id="cS3Key" value="${v("s3_access_key")}" autocomplete="off"></label>
      <label class="field"><span>S3 secret key</span><input type="password" id="cS3Secret" autocomplete="new-password"
        placeholder="${c && c.has_s3_secret ? "Saved. Leave empty to keep it." : ""}"></label></div></details>
    <div id="cTest" class="small"></div>`,
    `<button id="cTestBtn">Test connection</button><span class="grow"></span><button data-cancel>Cancel</button>
     <button class="primary" id="cSave">Save</button>`);
  $("[data-cancel]", m).addEventListener("click", () => m.close());
  const fields = () => ({id: c && c.id, name: $("#cName").value, api: $("#cApi").value, access_key: $("#cKey").value,
    secret_key: $("#cSecret").value, s3_endpoint: $("#cS3").value, s3_access_key: $("#cS3Key").value,
    s3_secret_key: $("#cS3Secret").value});
  $("#cTestBtn").addEventListener("click", async () => {
    $("#cTest").textContent = "Testing…";
    const r = await api("POST", "/api/connections/clearml/test", fields());
    $("#cTest").innerHTML = `<div class="note ${r.ok ? "ok" : "bad"}">${esc(r.message)}</div>`;
  });
  $("#cSave").addEventListener("click", async () => {
    try {
      await api(c ? "PUT" : "POST", c ? `/api/connections/clearml/${c.id}` : "/api/connections/clearml", fields());
      m.close(); toast("Connection saved."); route();
    } catch (e) { $("#cTest").innerHTML = `<div class="note bad">${esc(e.message)}</div>`; }
  });
}

function gatewayModal(g) {
  const m = openModal(g ? `Edit ${g.name}` : "Add a model catalogue", `
    <label class="field"><span>Name</span><input type="text" id="sName" value="${esc(g ? g.name : "")}" placeholder="e.g. Concord catalogue"></label>
    <label class="field"><span>Gateway URL</span><input type="url" id="sUrl" value="${esc(g ? g.url : "http://")}" placeholder="http://192.168.100.23:8700">
      <span class="help">The catalogue's gateway address (its /api/models lists the models). The OpenAI base URL
        ending in /v1 works too.</span></label>
    <div id="sTest" class="small"></div>`,
    `<button id="sTestBtn">Test</button><span class="grow"></span><button data-cancel>Cancel</button>
     <button class="primary" id="sSave">Save</button>`);
  $("[data-cancel]", m).addEventListener("click", () => m.close());
  $("#sTestBtn").addEventListener("click", async () => {
    $("#sTest").textContent = "Testing…";
    const r = await api("POST", "/api/connections/gateways/test", {url: $("#sUrl").value});
    $("#sTest").innerHTML = `<div class="note ${r.ok ? "ok" : "bad"}">${esc(r.message)}${r.models && r.models.length
      ? ` ${r.models.map(x => esc(x.id)).join(", ")}.` : ""}</div>`;
  });
  $("#sSave").addEventListener("click", async () => {
    try {
      const f = {name: $("#sName").value, url: $("#sUrl").value};
      await api(g ? "PUT" : "POST", g ? `/api/connections/gateways/${g.id}` : "/api/connections/gateways", f);
      m.close(); toast("Catalogue saved."); route();
    } catch (e) { $("#sTest").innerHTML = `<div class="note bad">${esc(e.message)}</div>`; }
  });
}

route();
