"use strict";
// Front end of the ASR pipelines web app: home page run history, and the
// pipeline pages (stepper, step forms, live command, run + log, outputs).

const $ = (sel, el = document) => el.querySelector(sel);
const esc = s => String(s ?? "").replace(/[&<>"']/g,
  c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));

async function api(path, body) {
  const opts = body === undefined ? {} : {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)};
  const res = await fetch(path, opts);
  let data = {};
  try { data = await res.json(); } catch (_) { /* empty body */ }
  if (!res.ok) {
    const d = data.detail;
    const msgs = Array.isArray(d) ? d.map(x => typeof x === "string" ? x : (x.msg || JSON.stringify(x)))
                                  : [d || res.statusText];
    const err = new Error(msgs.join("\n"));
    err.messages = msgs;
    err.status = res.status;
    throw err;
  }
  return data;
}

function fmtTime(iso) {
  if (!iso) return "";
  const d = new Date(iso);
  return isNaN(d) ? iso : d.toLocaleString(undefined, {
    month: "short", day: "numeric", hour: "2-digit", minute: "2-digit", second: "2-digit"});
}

function duration(run) {
  if (!run.start) return "";
  const s = Math.round(((run.end ? new Date(run.end) : new Date()) - new Date(run.start)) / 1000);
  return s < 60 ? `${s}s` : `${Math.floor(s / 60)}m ${s % 60}s`;
}

function fmtSize(n) {
  if (n == null) return "";
  if (n < 1024) return `${n} B`;
  if (n < 1024 ** 2) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / 1024 ** 2).toFixed(1)} MB`;
}

// Progress bars rewrite their line with \r; show only the last version of each line
function cleanLog(text) {
  return text.split("\n").map(line => {
    if (!line.includes("\r")) return line;
    const parts = line.split("\r").filter(p => p !== "");
    return parts.length ? parts[parts.length - 1] : "";
  }).join("\n");
}

function statusBadge(status) {
  return `<span class="status ${esc(status)}">${esc(status)}</span>`;
}

function setLog(pre, text) {
  const atBottom = pre.scrollHeight - pre.scrollTop - pre.clientHeight < 40;
  pre.textContent = cleanLog(text);
  if (atBottom) pre.scrollTop = pre.scrollHeight;
}

// ---------------------------------------------------------------------------
// Shared: busy banner, log dialog
// ---------------------------------------------------------------------------

let onBusyChange = null;

async function pollBusy() {
  const el = $("#busy");
  try {
    const {current} = await api("/api/runs?limit=1");
    if (current) {
      el.hidden = false;
      el.textContent = `Running: ${current.title} · ${duration(current)}`;
      el.href = `/${current.pipeline}#${current.step}`;
    } else {
      el.hidden = true;
    }
    if (onBusyChange) onBusyChange(current);
  } catch (_) { /* server restarting */ }
}

async function openLogDialog(runId) {
  const dlg = $("#logDialog");
  const run = await api(`/api/runs/${encodeURIComponent(runId)}`);
  $("#logDialogTitle").textContent = run.title;
  $("#logDialogMeta").innerHTML =
    `${statusBadge(run.status)} ${esc(fmtTime(run.start))} · ${esc(duration(run))}` +
    (run.exit_code != null ? ` · exit ${esc(run.exit_code)}` : "") +
    `<pre>cd ${esc(run.cwd)}\n${esc(run.commands.join("\n"))}</pre>`;
  setLog($("#logDialogText"), run.log || "(empty log)");
  if (!dlg.open) dlg.showModal();
}

function setupDialog() {
  $("#logDialogClose").addEventListener("click", () => $("#logDialog").close());
}

// ---------------------------------------------------------------------------
// Home page
// ---------------------------------------------------------------------------

async function loadHistory() {
  const box = $("#history");
  try {
    const {runs} = await api("/api/runs?limit=20");
    if (!runs.length) {
      box.innerHTML = `<p class="muted">No runs yet. Open a job and run a step.</p>`;
      return;
    }
    box.innerHTML = `<table class="runs"><thead><tr><th>Started</th><th>Step</th><th>Status</th>
      <th>Took</th><th>Command</th></tr></thead><tbody>${runs.map(r => `
      <tr data-id="${esc(r.id)}"><td>${esc(fmtTime(r.start))}</td><td>${esc(r.title)}</td>
      <td>${statusBadge(r.status)}</td><td>${esc(duration(r))}</td>
      <td><code>${esc(r.commands[0] || "")}${r.commands.length > 1 ? " …" : ""}</code></td></tr>`
    ).join("")}</tbody></table>`;
    box.querySelectorAll("tr[data-id]").forEach(tr =>
      tr.addEventListener("click", () => openLogDialog(tr.dataset.id)));
  } catch (e) {
    box.innerHTML = `<p class="muted">Could not load runs: ${esc(e.message)}</p>`;
  }
}

// ---------------------------------------------------------------------------
// Pipeline page
// ---------------------------------------------------------------------------

function pipelinePage() {
  const spec = JSON.parse($("#spec").textContent);
  const storeKey = `asr-webapp:${spec.id}`;
  const clone = o => JSON.parse(JSON.stringify(o));

  const presetById = id => spec.presets.find(p => p.id === id) || spec.presets[0];
  const presetValues = id => ({...clone(spec.defaults), ...clone(presetById(id).values)});

  function freshState(presetId) {
    const p = presetById(presetId);
    return {preset: p.id, mode: p.mode || (spec.modes[0] && spec.modes[0].id) || null,
            values: presetValues(p.id), step: null};
  }

  let state;
  try { state = JSON.parse(localStorage.getItem(storeKey)); } catch (_) { state = null; }
  if (!state || !state.values) state = freshState(spec.presets[0].id);
  state.values = {...clone(spec.defaults), ...state.values};
  const save = () => {
    try { localStorage.setItem(storeKey, JSON.stringify(state)); } catch (_) { /* private mode */ }
  };

  // Per step: last run, its log text, an open EventSource
  const runs = {};
  const logs = {};
  let streams = {};
  let outputs = {};               // step id -> described items
  let outputSigs = {};            // step id -> per-item signature, to keep iframes from reloading
  let current = null;             // the running job, if any

  const stepVisible = s => !s.modes || !state.mode || s.modes.includes(state.mode);
  const visibleSteps = () => spec.steps.filter(stepVisible);
  const fieldVisible = f => !f.modes || !state.mode || f.modes.includes(state.mode);
  const currentStep = () => {
    const steps = visibleSteps();
    return steps.find(s => s.id === state.step) || steps[0];
  };
  const asLines = v => Array.isArray(v) ? v : String(v ?? "").split("\n");
  const pathsOf = v => asLines(v).map(s => s.trim()).filter(Boolean);
  const request = (extra = {}) => ({pipeline: spec.id, step: currentStep().id, mode: state.mode,
                                    values: state.values, ...extra});

  // --- toolbar ---------------------------------------------------------------

  const presetSel = $("#preset");
  presetSel.innerHTML = spec.presets.map(p =>
    `<option value="${esc(p.id)}">${esc(p.label)}</option>`).join("");
  presetSel.value = state.preset;
  presetSel.addEventListener("change", () => applyPreset(presetSel.value));
  $("#applyPreset").addEventListener("click", () => applyPreset(presetSel.value));

  function applyPreset(id) {
    const step = state.step;
    state = freshState(id);
    state.step = step;
    save();
    renderAll();
  }

  function renderModes() {
    const box = $("#mode");
    box.innerHTML = spec.modes.map(m => `<button data-mode="${esc(m.id)}"
      class="${m.id === state.mode ? "on" : ""}"><b>${esc(m.label)}</b><small>${esc(m.about)}</small>
      </button>`).join("");
    box.querySelectorAll("button").forEach(b => b.addEventListener("click", () => {
      state.mode = b.dataset.mode;
      save();
      renderAll();
    }));
  }

  // --- stepper ---------------------------------------------------------------

  function stepStatus(step) {
    const run = runs[step.id];
    if (run && run.status === "running") return "running";
    const outs = (outputs[step.id] || []).filter(o => o.role === "output");
    if (outs.length && outs.every(o => o.exists)) return "done";
    if (run && (run.status === "failed" || run.status === "interrupted")) return "failed";
    return "";
  }

  function renderStepper() {
    const cur = currentStep();
    $("#stepper").innerHTML = visibleSteps().map((s, i) => {
      const st = stepStatus(s);
      const sub = st === "running" ? "running…" : st === "failed" ? "last run failed"
        : st === "done" ? "outputs on disk" : s.optional ? "optional" : "";
      return `<li data-step="${esc(s.id)}" class="${s.id === cur.id ? "on" : ""} ${st}">
        <span class="dot">${st === "done" ? "✓" : i + 1}</span>
        <span>${esc(s.title)}<span class="sub">${esc(sub)}</span></span></li>`;
    }).join("");
    $("#stepper").querySelectorAll("li").forEach(li =>
      li.addEventListener("click", () => goTo(li.dataset.step)));
  }

  function goTo(stepId) {
    state.step = stepId;
    save();
    history.replaceState(null, "", `#${stepId}`);
    renderStep();
    renderStepper();
    window.scrollTo({top: 0});
  }

  // --- step card -------------------------------------------------------------

  function fieldHtml(f) {
    const v = state.values[f.key];
    const id = `f-${f.key}`;
    const flag = f.flag ? `<span class="flag">${esc(f.flag)}</span>` : "";
    const help = f.help ? `<span class="help">${esc(f.help)}</span>` : "";
    const req = f.required ? " *" : "";
    if (f.kind === "flag") {
      return `<label class="f check"><input type="checkbox" id="${id}" data-key="${esc(f.key)}"
        ${v === true || v === "true" ? "checked" : ""}><span>${esc(f.label)} ${flag}</span></label>`;
    }
    let input;
    if (f.kind === "paths") {
      const lines = asLines(v);
      input = `<textarea id="${id}" data-key="${esc(f.key)}" rows="${Math.max(3, lines.length)}"
        spellcheck="false" placeholder="one path per line">${esc(lines.join("\n"))}</textarea>`;
    } else if (f.kind === "choice") {
      input = `<select id="${id}" data-key="${esc(f.key)}">${f.choices.map(c =>
        `<option ${c === v ? "selected" : ""}>${esc(c)}</option>`).join("")}</select>`;
    } else {
      input = `<input type="text" id="${id}" data-key="${esc(f.key)}" value="${esc(v)}"
        spellcheck="false" ${f.kind === "number" ? 'inputmode="decimal"' : ""}>`;
    }
    const wide = f.kind === "paths" ? " wide" : "";
    return `<label class="f${wide}"><span>${esc(f.label)}${req} ${flag}</span>${input}${help}</label>`;
  }

  function renderStep() {
    const step = currentStep();
    const steps = visibleSteps();
    const idx = steps.indexOf(step);
    const isPage = step.kind === "page";
    const isTranscribe = step.kind === "transcribe";
    const fields = step.fields.filter(fieldVisible);
    const script = step.script
      ? `<span class="script">${esc(step.cwd === "asr_annotation" ? "" : `../${step.cwd}/`)}${esc(step.script)}${step.subcommand ? " " + esc(step.subcommand) : ""}</span>`
      : "";
    $("#step").innerHTML = `<section class="card">
      <div class="step-kicker">Step ${idx + 1} of ${steps.length}${step.optional ? " · optional" : ""}</div>
      <div class="step-head"><h2>${esc(step.title)}</h2>${script}</div>
      <p class="about">${esc(step.about)}</p>
      <div class="form">${fields.map(fieldHtml).join("")}</div>
      ${isTranscribe ? `<div class="section-title">Models<span class="grow"></span>
        <button class="small" id="runMissing">Run missing</button></div><div id="models"></div>` : ""}
      ${isPage ? "" : `
      <div class="section-title">Terminal command
        <span class="muted" style="text-transform:none;letter-spacing:0;font-weight:400">
          from <code>asr_annotation/</code>, with <code>PY=${esc(spec.python)}</code></span>
        <span class="grow"></span><button class="small" id="copyCmd">Copy</button></div>
      <div class="cmd"><pre id="cmd">…</pre><ul class="errors" id="errors"></ul></div>
      <div class="run-row">
        <button class="primary" id="run">${isTranscribe ? "Run all" : "Run"}</button>
        <button class="danger" id="stop" hidden>Stop</button>
        <span class="meta" id="runMeta"></span>
      </div>
      <div class="section-title">Log<span class="grow"></span>
        <button class="small" id="historyBtn" hidden>Open saved log</button></div>
      <pre class="log" id="log"></pre>`}
      ${step.id === "annotate" ? `<div class="autofill">
        <div class="autofill-text"><b>Finish the queue</b>
          <p id="acText">Checking the annotation page…</p></div>
        <div class="autofill-actions">
          <button class="primary big" id="acRun">Autocomplete the rest and merge</button>
          <button id="acMerge" title="Merge without autocomplete: stops if a queue row is not annotated">Save and merge my annotations only</button>
        </div></div>` : ""}
      <div class="section-title">${isPage ? "Page" : "Outputs"}<span class="grow"></span>
        <button class="small" id="refreshOut">Refresh</button></div>
      <div class="outputs" id="outputs"><p class="muted">Checking…</p></div>
      <div class="nav-row">
        <button id="prev" ${idx === 0 ? "disabled" : ""}>← ${idx > 0 ? esc(steps[idx - 1].title) : "Back"}</button>
        <button id="next" ${idx === steps.length - 1 ? "disabled" : ""}>${idx < steps.length - 1 ? esc(steps[idx + 1].title) : "Done"} →</button>
      </div></section>`;

    outputSigs[step.id] = {};
    $("#step").querySelectorAll("[data-key]").forEach(el => {
      const ev = el.tagName === "SELECT" || el.type === "checkbox" ? "change" : "input";
      el.addEventListener(ev, () => {
        const f = step.fields.find(x => x.key === el.dataset.key);
        state.values[f.key] = f.kind === "flag" ? el.checked
          : f.kind === "paths" ? el.value.split("\n") : el.value;
        save();
        if (f.kind === "paths" && isTranscribe) renderModels();
        scheduleRefresh();
      });
    });
    $("#prev").addEventListener("click", () => idx > 0 && goTo(steps[idx - 1].id));
    $("#next").addEventListener("click", () => idx < steps.length - 1 && goTo(steps[idx + 1].id));
    $("#refreshOut").addEventListener("click", () => refresh());
    if (!isPage) {
      $("#copyCmd").addEventListener("click", copyCommand);
      $("#run").addEventListener("click", () => run());
      $("#stop").addEventListener("click", stop);
      $("#historyBtn").addEventListener("click", () => runs[step.id] && openLogDialog(runs[step.id].id));
    }
    clearInterval(acTimer);
    if (step.id === "annotate") {
      $("#acRun").addEventListener("click", () => finishQueue(true));
      $("#acMerge").addEventListener("click", () => finishQueue(false));
      acTimer = setInterval(renderAutofill, 1500);
      renderAutofill();
    }
    if (isTranscribe) {
      $("#runMissing").addEventListener("click", () => {
        const missing = (outputs[step.id] || []).filter(o => !o.exists).map(o => o.path);
        if (missing.length) run(missing);
      });
      renderModels();
    }
    renderRunState();
    refresh();
  }

  // --- annotate: autocomplete the rest ----------------------------------------------

  let acTimer = null;

  // The embedded annotation page's API (annotate_queue.py), once it has loaded
  function queuePage() {
    const frame = $("#outputs iframe");
    try { return frame && frame.contentWindow && frame.contentWindow.annotationQueue || null; }
    catch (_) { return null; }
  }

  function savedHumanRows() {
    const o = (outputs.annotate || []).find(o => o.path.endsWith("human_labels.csv"));
    return o && o.exists && o.preview ? o.preview.total : 0;
  }

  function renderAutofill() {
    const text = $("#acText"), btn = $("#acRun"), merge = $("#acMerge");
    if (!text) return;
    const page = queuePage();
    const busy = !!current;
    btn.disabled = merge.disabled = busy;
    if (!page) {
      const saved = savedHumanRows();
      const built = (outputs.annotate || []).some(o => o.kind === "html" && o.exists);
      let loaded = false;
      try {
        const doc = $("#outputs iframe").contentDocument;
        loaded = doc.readyState === "complete" && doc.URL !== "about:blank";
      } catch (_) { /* no iframe yet */ }
      const why = !built ? "There is no annotation page (build it in step 3)."
        : loaded ? "This annotation page is from an older version: rebuild it in step 3 so its " +
                   "annotations can be saved first (your work in the browser is kept)."
        : "Loading the annotation page…";
      text.textContent = `${why} Without it, autocomplete gives
        every queue row the models' ROVER vote${saved ? `, except the ${saved} rows in the saved
        human_labels.csv` : ""}.`;
      btn.textContent = "Autocomplete and merge";
      return;
    }
    const c = page.counts();
    const rest = c.queue - c.submitted;
    if (!c.queue) {
      text.textContent = "This build has no queue: every utterance is already in the auto tier.";
      btn.textContent = "Merge";
    } else if (!rest) {
      text.textContent = `All ${c.queue} queue rows are annotated. Nothing is left to autocomplete.`;
      btn.textContent = "Save and merge";
    } else {
      text.innerHTML = `<b>${c.submitted}</b> of ${c.queue} queue rows annotated on this page
        (only submitted rows count). Autocomplete gives the other <b>${rest}</b> the models'
        ROVER vote; your submitted annotations are always kept.`;
      btn.textContent = c.submitted ? `Autocomplete the remaining ${rest} and merge`
                                    : `Autocomplete all ${rest} and merge`;
    }
    merge.hidden = !c.queue || !rest;
    if (busy) text.innerHTML += ` <span class="muted">(waiting: ${esc(current.title)} is running)</span>`;
  }

  async function finishQueue(autocomplete) {
    const page = queuePage();
    try {
      if (page) {
        // Don't let an empty (or smaller) browser state replace labels saved earlier
        const exported = page.counts().exported, saved = savedHumanRows();
        let write = exported > 0;
        if (write && exported < saved) {
          write = confirm(`This page has ${exported} annotations, the saved human_labels.csv has ` +
            `${saved}. Replace the saved file with this page's ${exported}? ` +
            `(Cancel keeps the saved file; it is backed up as human_labels.prev.csv either way.)`);
        }
        if (write) await page.saveToServer();
      }
      state.values.autocomplete = autocomplete;
      save();
      const r = await api("/api/run", request({step: "merge"}));
      goTo("merge");
      attach(r);
    } catch (e) {
      alert(`Could not merge:\n${(e.messages || [e.message]).join("\n")}`);
    }
  }

  // --- transcribe: one row per CSV -----------------------------------------------

  function inferModel(path) {
    const stem = path.split("/").pop().replace(/\.[^.]*$/, "");
    const m = spec.models.find(m => stem.endsWith(m.name));
    return m ? m.model : "";
  }

  function renderModels() {
    const box = $("#models");
    if (!box) return;
    const paths = pathsOf(state.values.transcripts);
    const ids = state.values.model_ids || (state.values.model_ids = {});
    const outs = Object.fromEntries((outputs.transcribe || []).map(o => [o.path, o]));
    if (!paths.length) {
      box.innerHTML = `<p class="muted">Add transcript CSVs above, one per model.</p>`;
      return;
    }
    box.innerHTML = `<table class="models"><thead><tr><th>Transcript CSV</th><th>Model id</th>
      <th>On disk</th><th></th></tr></thead><tbody>${paths.map((p, i) => {
        const o = outs[p];
        const status = !o ? "…" : o.exists
          ? `<span class="exists">exists</span> · ${o.preview ? o.preview.total + " rows" : fmtSize(o.size)}`
          : `<span class="missing">missing</span>`;
        return `<tr><td class="path">${esc(p)}</td>
          <td><input type="text" data-row="${i}" value="${esc(ids[p] ?? inferModel(p))}"
            placeholder="Hugging Face model id" spellcheck="false"></td>
          <td>${status}</td>
          <td><button class="small" data-run="${i}">${o && o.exists ? "Re-run" : "Run"}</button></td></tr>`;
      }).join("")}</tbody></table>`;
    box.querySelectorAll("input[data-row]").forEach(el => el.addEventListener("input", () => {
      const p = paths[+el.dataset.row];
      if (el.value.trim() === inferModel(p)) delete ids[p];
      else ids[p] = el.value.trim();
      save();
      scheduleRefresh();
    }));
    box.querySelectorAll("button[data-run]").forEach(b => b.addEventListener("click", () => {
      const p = paths[+b.dataset.run];
      const o = outs[p];
      if (o && o.exists && !confirm(`${p} exists. Transcribe again and overwrite it?`)) return;
      run([p]);
    }));
    const missing = paths.filter(p => outs[p] && !outs[p].exists).length;
    const rm = $("#runMissing");
    rm.textContent = `Run missing (${missing})`;
    rm.disabled = !missing || !!current;
  }

  // --- command preview + outputs ----------------------------------------------

  let refreshTimer = null;
  function scheduleRefresh() {
    clearTimeout(refreshTimer);
    refreshTimer = setTimeout(refresh, 300);
  }

  let refreshSeq = 0;
  async function refresh() {
    const step = currentStep();
    const seq = ++refreshSeq;
    const body = request();
    const cmdP = step.kind === "page" ? null : api("/api/command", body).catch(e => ({error: e}));
    const outP = api("/api/outputs", body).catch(e => ({error: e}));
    const [cmd, out] = await Promise.all([cmdP, outP]);
    if (seq !== refreshSeq || currentStep().id !== step.id) return;
    if (cmd) {
      const errs = cmd.error ? cmd.error.messages || [cmd.error.message] : cmd.errors;
      $("#cmd").textContent = cmd.error ? "" : (cmd.commands.join("\n\n") || "(nothing to run)");
      $("#errors").innerHTML = errs.map(e => `<li>${esc(e)}</li>`).join("");
      renderRunState(errs.length > 0);
    }
    if (!out.error) {
      outputs = out.steps;
      renderOutputs();
      renderStepper();
      if (step.kind === "transcribe") renderModels();
    } else {
      $("#outputs").innerHTML = `<p class="muted">${esc(out.error.message)}</p>`;
    }
  }

  function copyCommand() {
    const text = $("#cmd").textContent;
    const done = () => { $("#copyCmd").textContent = "Copied"; setTimeout(() => {
      const b = $("#copyCmd"); if (b) b.textContent = "Copy"; }, 1200); };
    if (navigator.clipboard) navigator.clipboard.writeText(text).then(done);
    else {
      const ta = Object.assign(document.createElement("textarea"), {value: text});
      document.body.append(ta); ta.select(); document.execCommand("copy"); ta.remove(); done();
    }
  }

  function outBody(o, step) {
    if (!o.exists) return "";
    if (o.kind === "html") {
      return `<div class="out-body flush"><iframe src="${esc(o.url)}" loading="${step.kind === "page" ? "eager" : "lazy"}"
        class="${step.kind === "page" ? "tall" : ""}" title="${esc(o.label)}"></iframe></div>`;
    }
    if (o.kind === "png") {
      return `<div class="out-body"><a href="${esc(o.url)}" target="_blank">
        <img src="${esc(o.url)}" alt="${esc(o.label)}"></a></div>`;
    }
    if (o.kind === "text") {
      return `<div class="out-body"><pre class="text">${esc(o.text)}</pre></div>`;
    }
    if (o.kind === "csv" && o.preview) {
      const p = o.preview;
      return `<div class="out-body"><table class="preview"><thead><tr>${p.header.map(h =>
        `<th>${esc(h)}</th>`).join("")}</tr></thead><tbody>${p.rows.map(r => `<tr>${r.map(c =>
        `<td>${esc(c)}</td>`).join("")}</tr>`).join("")}</tbody></table>
        <div class="note">${p.total > p.rows.length ? `First ${p.rows.length} of ${p.total} rows.`
          : `${p.total} rows.`}</div></div>`;
    }
    return "";
  }

  function outHead(o) {
    const what = o.role === "input" ? "input" : "output";
    let state_;
    if (o.exists) {
      const rows = o.preview ? ` · ${o.preview.total} rows` : "";
      state_ = `<span class="exists">on disk</span> <span class="muted">${fmtSize(o.size)}${rows}</span>`;
    } else {
      state_ = `<span class="missing">${what === "input" ? "not found" : "not created yet"}</span>`;
    }
    const links = o.exists ? `<span class="links">${o.kind === "html" || o.kind === "png"
      ? `<a href="${esc(o.url)}" target="_blank">Open full page ↗</a>` : ""}
      <a href="${esc(o.url)}" download>Download</a></span>` : "";
    return `<div class="out-head"><b>${esc(o.label)}</b><code>${esc(o.path)}</code>${state_}${links}</div>`;
  }

  function renderOutputs() {
    const step = currentStep();
    const box = $("#outputs");
    const items = outputs[step.id] || [];
    if (!items.length) {
      const msg = step.id === "plant"
        ? "No parameters JSON set: this preset's planted CSV and key already exist, so this step can be skipped."
        : "This step writes no files of its own; its results are in the log.";
      box.innerHTML = `<p class="muted">${msg}</p>`;
      outputSigs[step.id] = {};
      return;
    }
    const sigs = outputSigs[step.id] || (outputSigs[step.id] = {});
    const keys = items.map((o, i) => `${i}:${o.kind}:${o.path}`);
    // Rebuild the containers only when the list itself changed
    if (box.dataset.keys !== keys.join("|")) {
      box.innerHTML = keys.map(k => `<div class="out" data-k="${esc(k)}"></div>`).join("");
      box.dataset.keys = keys.join("|");
      for (const k of Object.keys(sigs)) delete sigs[k];
    }
    items.forEach((o, i) => {
      const sig = JSON.stringify([o.exists, o.url, o.size, o.preview && o.preview.total]);
      if (sigs[keys[i]] === sig) return;   // unchanged: keep the iframe as it is
      sigs[keys[i]] = sig;
      box.children[i].innerHTML = outHead(o) + outBody(o, step);
    });
  }

  // --- running -----------------------------------------------------------------

  function renderRunState(hasErrors) {
    const step = currentStep();
    if (step.kind === "page" || !$("#run")) return;
    const run = runs[step.id];
    const mine = current && current.step === step.id && current.pipeline === spec.id;
    if (hasErrors !== undefined) $("#run").dataset.errors = hasErrors ? "1" : "";
    $("#run").disabled = !!current || $("#run").dataset.errors === "1";
    $("#run").title = current && !mine ? `Busy: ${current.title}` : "";
    $("#stop").hidden = !mine;
    $("#historyBtn").hidden = !run;
    let meta = "";
    if (current && !mine) meta = `Another job is running: ${esc(current.title)}.`;
    if (run) {
      meta = `${statusBadge(run.status)} ${run.status === "running" ? "started" : "last run"}
        ${esc(fmtTime(run.start))} · ${esc(duration(run))}${run.exit_code != null && run.exit_code !== 0
        ? ` · exit ${esc(run.exit_code)}` : ""}` + (current && !mine ? ` · ${meta}` : "");
    }
    $("#runMeta").innerHTML = meta;
    const log = logs[step.id];
    setLog($("#log"), log !== undefined ? log : run ? "Loading…" : "Not run yet.");
    if (run && log === undefined) loadLog(step.id, run.id);
  }

  async function loadLog(stepId, runId) {
    logs[stepId] = "";
    try {
      const r = await api(`/api/runs/${encodeURIComponent(runId)}`);
      if (!streams[stepId]) logs[stepId] = r.log || "(empty log)";
    } catch (e) {
      logs[stepId] = `Could not load the log: ${e.message}`;
    }
    if (currentStep().id === stepId) setLog($("#log"), logs[stepId]);
  }

  async function run(rows) {
    const step = currentStep();
    try {
      const r = await api("/api/run", request(rows ? {rows} : {}));
      attach(r);
    } catch (e) {
      logs[step.id] = `Not started:\n${(e.messages || [e.message]).join("\n")}`;
      if (currentStep().id === step.id) setLog($("#log"), logs[step.id]);
    }
  }

  async function stop() {
    if (current) await api(`/api/runs/${encodeURIComponent(current.id)}/stop`, {});
  }

  function attach(r) {
    const stepId = r.step;
    runs[stepId] = r;
    current = r;
    logs[stepId] = "";
    if (streams[stepId]) streams[stepId].close();
    const es = new EventSource(`/api/runs/${encodeURIComponent(r.id)}/stream`);
    streams[stepId] = es;
    es.onmessage = e => {
      logs[stepId] += JSON.parse(e.data).text;
      if (currentStep().id === stepId) setLog($("#log"), logs[stepId]);
    };
    es.addEventListener("end", e => {
      es.close();
      delete streams[stepId];
      runs[stepId] = JSON.parse(e.data);
      current = null;
      if (currentStep().id === stepId) renderRunState();
      refresh();
      pollBusy();
    });
    es.onerror = () => {
      // The stream restarts from the top of the log, so drop what we have and reconnect
      if (es.readyState === EventSource.CLOSED || streams[stepId] !== es) return;
      es.close();
      delete streams[stepId];
      setTimeout(() => { if (!streams[stepId] && current && current.id === r.id) attach(r); }, 1500);
    };
    renderRunState();
    renderStepper();
    pollBusy();
  }

  onBusyChange = cur => {
    // Another tab (or the terminal-free home page) started or finished a job
    const was = current && current.id;
    if (cur && cur.pipeline === spec.id && !streams[cur.step]) attach(cur);
    else if (!cur && was && !Object.keys(streams).length) { current = null; renderRunState(); refresh(); }
    else if (cur && cur.pipeline !== spec.id) { current = cur; renderRunState(); }
    else if (!cur && current && current.pipeline !== spec.id) { current = null; renderRunState(); }
  };

  function renderAll() {
    presetSel.value = state.preset;
    renderModes();
    renderStep();
    renderStepper();
  }

  // --- start -------------------------------------------------------------------

  const hash = location.hash.slice(1);
  if (hash && spec.steps.some(s => s.id === hash)) {
    const s = spec.steps.find(s => s.id === hash);
    if (!stepVisible(s) && s.modes) state.mode = s.modes[0];
    state.step = hash;
  }
  renderAll();
  api("/api/runs").then(({runs: all, current: cur}) => {
    for (const r of all) {          // newest first: keep the latest run of each step
      if (r.pipeline === spec.id && !runs[r.step]) runs[r.step] = r;
    }
    if (cur && cur.pipeline === spec.id) attach(cur);
    else { current = cur; renderRunState(); renderStepper(); }
  }).catch(() => {});
  window.addEventListener("focus", () => refresh());
}

// ---------------------------------------------------------------------------

setupDialog();
pollBusy();
setInterval(pollBusy, 4000);
if (document.body.dataset.page === "home") loadHistory();
if (document.body.dataset.page === "pipeline") pipelinePage();
