// Shared by every page: nav, values carried between pages, path checks, running a job and following its log.
"use strict";

const STEPS = [
  { id: "plant", n: 1, title: "Plant errors" },
  { id: "predict", n: 2, title: "Predictions" },
  { id: "audit", n: 3, title: "Audit" },
  { id: "review", n: 4, title: "Review page" },
  { id: "analyze", n: 5, title: "Analyze" },
];

// ---- values carried from page to page (this browser only)
const store = {
  get() {
    try { return JSON.parse(localStorage.getItem("audit_ui") || "{}"); } catch { return {}; }
  },
  set(patch) {
    try { localStorage.setItem("audit_ui", JSON.stringify({ ...store.get(), ...patch })); } catch { /* storage off */ }
  },
};

// ---- small DOM helper: el("a", {href: "/"}, "text", child, ...)
function el(tag, attrs = {}, ...children) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") e.className = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) {
    if (c === null || c === undefined || c === false) continue;
    e.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return e;
}

async function api(url, opts) {
  const r = await fetch(url, opts);
  const body = await r.json().catch(() => ({}));
  if (!r.ok) {
    const d = body.detail;
    throw new Error(Array.isArray(d) ? d.join("\n") : (typeof d === "string" ? d : r.statusText));
  }
  return body;
}

const postJSON = (url, data) =>
  api(url, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(data) });

function renderNav() {
  const here = location.pathname.replace(/^\//, "");
  const nav = document.getElementById("nav");
  nav.append(el("div", { class: "inner" },
    el("a", { href: "/", class: "brand" + (here === "" ? " active" : "") }, "Annotation audit"),
    STEPS.map(s => el("a", { href: "/" + s.id, class: here === s.id ? "active" : "" },
      el("span", { class: "n" }, s.n), s.title))));
}

// ---- path fields: <input data-path="file|dir|out">, with a badge saying whether it exists
function bindPath(input) {
  if (input.dataset.bound) return;
  input.dataset.bound = "1";
  const wrap = el("div", { class: "pathwrap" });
  input.replaceWith(wrap);
  const badge = el("span", { class: "badge" });
  wrap.append(input, badge);
  let timer;
  const check = async () => {
    const v = input.value.trim();
    const want = input.dataset.path;
    badge.className = "badge"; badge.textContent = ""; badge.title = "";
    if (!v) return;
    if (v === "coco" && input.dataset.allowCoco !== undefined) {
      badge.className = "badge ok"; badge.textContent = "stock COCO weights"; return;
    }
    let r;
    try { r = await api(`/api/check-path?p=${encodeURIComponent(v)}`); } catch { return; }
    if (input.value.trim() !== v) return;
    badge.title = r.abs || "";
    if (want === "out") {
      badge.className = r.exists ? "badge warn" : "badge";
      badge.textContent = r.exists ? "exists" : "new";
    } else if (r.exists && r.kind === want) {
      badge.className = "badge ok";
      badge.textContent = want === "dir" ? `${r.n_images} images` : "found";
    } else {
      badge.className = "badge bad";
      badge.textContent = r.exists ? `not a ${want === "dir" ? "folder" : "file"}` : "not found";
    }
  };
  input.addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(check, 350); });
  input.addEventListener("change", check);
  check();
  return check;
}

function bindPaths(root = document) {
  root.querySelectorAll("input[data-path]").forEach(bindPath);
}

// ---- <input data-carry="key" data-default="..."> is filled from earlier pages and remembered on Run
function prefill(form) {
  const s = store.get();
  form.querySelectorAll("[data-carry]").forEach(e => {
    const v = s[e.dataset.carry] ?? e.dataset.default;
    if (v === undefined || v === null) return;
    if (e.type === "checkbox") e.checked = !!v;
    else if (!e.value) e.value = v;
  });
}

function remember(form) {
  const patch = {};
  form.querySelectorAll("[data-carry]").forEach(e => {
    if (e.type === "checkbox") patch[e.dataset.carry] = e.checked;
    else if (e.value.trim()) patch[e.dataset.carry] = e.value.trim();
  });
  store.set(patch);
}

function formValues(form) {
  const out = {};
  for (const e of form.elements) {
    if (!e.name || e.closest("[data-skip]")) continue;
    if (e.type === "checkbox") out[e.name] = e.checked;
    else if (e.type === "radio") { if (e.checked) out[e.name] = e.value; }
    else out[e.name] = e.value;
  }
  return out;
}

// ---- running a job and following its log
const cleanLog = text => text.split("\n").map(l => {
  l = l.replace(/\r+$/, "");                 // \r\n
  const i = l.lastIndexOf("\r");             // progress lines redrawn with \r: keep the last state
  return i < 0 ? l : l.slice(i + 1);
}).join("\n");

const STATUS_TEXT = { running: "running", done: "finished", failed: "failed", cancelled: "cancelled", lost: "lost (server restarted)" };

function fmtTime(t) { return t ? new Date(t * 1000).toLocaleString() : ""; }
function fmtDuration(s) {
  s = Math.max(0, Math.round(s));
  return s < 60 ? `${s}s` : s < 3600 ? `${Math.floor(s / 60)}m ${s % 60}s` : `${Math.floor(s / 3600)}h ${Math.floor(s / 60) % 60}m`;
}

/**
 * Wires a page's form to its step.
 *   collect(): the JSON to post (default: formValues(form))
 *   render(job, outputsEl, fresh): draws the outputs of a finished job; fresh: first time shown, so
 *     its outputs should be carried to the later pages
 *   validate(): optional list of problems found before posting
 */
function setupJob({ step, form, collect, render, validate }) {
  const panel = document.getElementById("job");
  const outputs = document.getElementById("outputs");
  const errors = el("div", { class: "errors", hidden: true });
  form.querySelector(".actions").before(errors);
  const runBtn = form.querySelector("button[type=submit]");

  const status = el("span", { class: "status" });
  const meta = el("span", { class: "muted", style: "font-size:13px" });
  const cancelBtn = el("button", { type: "button", class: "small", hidden: true }, "Cancel");
  const copyBtn = el("button", { type: "button", class: "small" }, "Copy");
  const cmd = el("code");
  const log = el("pre", { class: "log" });
  panel.append(el("div", { class: "card" },
    el("h2", { style: "margin-top:0" }, "Run"),
    el("div", { class: "jobbar" }, status, meta, cancelBtn),
    el("div", { class: "cmd" }, cmd, copyBtn),
    log));
  panel.hidden = true;

  let current = null, timer = null, text = "", offset = -1;

  copyBtn.addEventListener("click", () => {
    navigator.clipboard?.writeText(cmd.textContent).then(() => {
      copyBtn.textContent = "Copied"; setTimeout(() => (copyBtn.textContent = "Copy"), 1200);
    });
  });
  cancelBtn.addEventListener("click", async () => {
    if (!current || !confirm("Stop this run? Its partial output stays on disk.")) return;
    try { await postJSON(`/api/jobs/${current}/cancel`, {}); } catch (e) { alert(e.message); }
  });

  function showErrors(msg) {
    errors.textContent = msg || "";
    errors.hidden = !msg;
    if (msg) errors.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }

  async function poll() {
    let j;
    try { j = await api(`/api/jobs/${current}?offset=${offset}`); }
    catch (e) { meta.textContent = e.message; return; }
    if (offset < 0 && j.truncated) text = "… (earlier output cut, see the full log in audit_ui/jobs/)\n";
    text += j.log;
    if (text.length > 3_000_000) text = text.slice(-2_000_000);
    offset = j.offset;
    const atBottom = log.scrollHeight - log.scrollTop - log.clientHeight < 40;
    log.textContent = cleanLog(text);
    if (atBottom) log.scrollTop = log.scrollHeight;
    cmd.textContent = j.command;
    status.className = "status " + j.status;
    status.textContent = STATUS_TEXT[j.status] + (j.status === "failed" ? ` (exit ${j.returncode})` : "");
    const took = (j.ended || Date.now() / 1000) - j.started;
    meta.textContent = `started ${fmtTime(j.started)} · ${fmtDuration(took)}`;
    const running = j.status === "running";
    cancelBtn.hidden = !running;
    runBtn.disabled = running;
    if (running) timer = setTimeout(poll, 1000);
    else {
      outputs.replaceChildren();
      if (j.status === "done") {
        // a job's outputs fill in later pages once; reopening this page later must not undo newer values
        const carried = store.get().carried || [];
        const fresh = !carried.includes(j.id);
        if (fresh) store.set({ carried: [...carried, j.id].slice(-100) });
        render(j, outputs, fresh);
      }
      else if (j.outputs?.links && Object.keys(j.outputs.links).length) {
        outputs.append(el("div", { class: "card" }, el("h2", { style: "margin-top:0" }, "Partial outputs"),
          fileList(Object.entries(j.outputs.links).map(([k, v]) => ({ label: k, ...v })))));
      }
    }
  }

  function attach(id) {
    clearTimeout(timer);
    current = id; text = ""; offset = -1;
    store.set({ ["job_" + step]: id });
    panel.hidden = false;
    outputs.replaceChildren();
    poll();
  }

  form.addEventListener("submit", async e => {
    e.preventDefault();
    showErrors("");
    const problems = validate ? validate() : [];
    if (problems.length) return showErrors(problems.join("\n"));
    remember(form);
    runBtn.disabled = true;
    try {
      const job = await postJSON(`/api/run/${step}`, collect ? collect() : formValues(form));
      attach(job.id);
      panel.scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (err) {
      runBtn.disabled = false;
      showErrors(err.message);
    }
  });

  const last = store.get()["job_" + step];
  if (last) api(`/api/jobs/${last}?offset=0`).then(() => attach(last)).catch(() => {});
  return { attach };
}

// ---- output helpers
function fileList(items) {
  return el("ul", { class: "files" }, items.map(it => el("li", {},
    el("b", {}, it.label),
    el("code", {}, it.path),
    it.url ? el("a", { href: it.url, target: "_blank", rel: "noopener" }, "open") : null,
    it.note ? el("span", { class: "muted" }, it.note) : null)));
}

function outputCard(title, ...children) {
  return el("div", { class: "card" }, el("h2", { style: "margin-top:0" }, title), ...children);
}

function nextStep(href, label, note) {
  return el("div", { class: "actions" }, el("a", { class: "button primary", href }, label),
    note ? el("span", { class: "muted" }, note) : null);
}

function table(columns, rows, opts = {}) {
  const num = new Set(opts.numeric || []);
  return el("div", { class: "tablewrap" }, el("table", {},
    el("thead", {}, el("tr", {}, columns.map(c => el("th", {}, opts.labels?.[c] ?? c)))),
    el("tbody", {}, rows.map(r => el("tr", {}, columns.map(c => {
      const v = opts.cell ? opts.cell(c, r) : r[c];
      return el("td", { class: num.has(c) ? "num" : (opts.cls?.[c] || "") }, v ?? "");
    }))))));
}

document.addEventListener("DOMContentLoaded", renderNav);
