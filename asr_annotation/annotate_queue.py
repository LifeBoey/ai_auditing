"""
Build an HTML page for a human to annotate the review queue of pseudo_label.py,
instead of typing into review_queue.csv.

Input:
    <output-dir>/utterances.csv   from `pseudo_label.py build` (every row, its
                                  tier and each model's transcript)
    audio dir                     folder containing the audio (searched recursively)
                                  or an s3://bucket/prefix/ (audio_source.py)

The page lists the review and transcribe rows (the queue), with the auto rows build
picked for a spot check (--spot-check) spread through it, then, optionally, the other
auto rows. Each card has an audio player and the ROVER draft,
where every run of words the models did not all agree on is one clickable
phrase: its options are each model's reading of that stretch, with the ROVER
vote preselected. Phrases with less agreement than build's --min-agreement are
highlighted; the ones it accepted are shown faintly and can still be changed.
The chosen words fill a text box below, which can also be edited freely.
Submit confirms a card.

"Export annotations CSV" downloads human_labels.csv (file_name,annotation,tier,
edited) for `pseudo_label.py merge --human-labels`. Work is also kept in the
browser between visits, and an exported CSV can be imported again. When the
page is opened through the web app (webapp/), "Save to server" writes
human_labels.csv straight into the page's folder, where merge finds it.

Usage:
    python annotate_queue.py --output-dir pseudo_labels_nsc --audio-dir ../DATA/nsc_test

By default the page links to the audio files by relative path, so keep the HTML
where it was written (or pass --embed-audio for one large but portable file).
For S3 audio it links to presigned URLs (valid 7 days), or with --s3-links proxy
to the web app's /s3/ route (only plays when opened through the web app).
"""

import csv
import json
import argparse
from pathlib import Path

from detect_label_errors import join_tokens, rover_slots, vote, word_errors
from pseudo_label import build_settings, is_contested, label_style
from review_label_errors import S3_LINK_MODES, audio_src, find_audio, s3_links_note


def vote_order(hyps):
    """Index of the hypothesis behind each vote of a rover_slots slot: pivot first."""
    if len(hyps) == 1:
        return [0]
    pivot = min(range(len(hyps)), key=lambda k: sum(word_errors(hyps[k], h) for h in hyps))
    return [pivot] + [k for k in range(len(hyps)) if k != pivot]


def draft_parts(hyps, names, min_agreement):
    """
    The ROVER draft as a list of parts: a string for a run of unanimous words, or
    a phrase {"options": [{"text", "models"}], "check": bool} for a run of
    neighbouring non-unanimous slots. The first option is the ROVER vote; the
    others are each model's reading of the run ("" for no word). check is True
    when a slot in the run is contested at min_agreement.
    """
    voters = [names[k] for k in vote_order(hyps)]
    parts, run = [], []

    def flush():
        if not run:
            return
        winner = join_tokens([w for w in (vote(s)[0] for s in run) if w])
        readings = {}
        for i, name in enumerate(voters):
            readings.setdefault(join_tokens([s[i] for s in run if s[i]]), []).append(name)
        options = [{"text": winner, "models": readings.pop(winner, [])}]
        options += [{"text": t, "models": m} for t, m in readings.items()]
        parts.append({"options": options,
                      "check": any(is_contested(vote(s)[1], min_agreement) for s in run)})
        run.clear()

    for slot in rover_slots(hyps):
        word, share = vote(slot)
        if share < 1.0:
            run.append(slot)
            continue
        flush()
        if parts and isinstance(parts[-1], str):
            parts[-1] = join_tokens([parts[-1], word])
        else:
            parts.append(word)
    flush()
    return parts


def build_items(rows, audio_files, html_dir, embed, s3_links="presigned", language="en"):
    model_cols = [c for c in rows[0] if c.startswith("model_")]
    names = [c[len("model_"):] for c in model_cols]
    items, missing_audio = [], 0
    for row in rows:
        hyps = [label_style(row[c], language).split() for c in model_cols]
        path = audio_files.get(row["file_name"])
        if path is None:
            missing_audio += 1
        items.append({
            "file": row["file_name"],
            "tier": row["tier"],
            "spot": row.get("spot_check") == "1",
            "contested": int(row["num_contested"]),
            "label": row["label"],
            "audio": audio_src(path, html_dir, embed, s3_links) if path else None,
            "parts": draft_parts(hyps, names, float(row.get("min_agreement") or 1.0)),
            "models": [{"name": n, "text": row[c]} for n, c in zip(names, model_cols)],
        })
    return items, missing_audio


def build_annotation_page(output_dir, audio_dir, output_html=None, embed_audio=False,
                          s3_links="presigned"):
    """Write the annotation page for <output_dir>/utterances.csv."""
    out = Path(output_dir)
    with open(out / "utterances.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise SystemExit(f"{out / 'utterances.csv'} has no rows")

    output_html = Path(output_html) if output_html else out / "annotation.html"
    output_html.parent.mkdir(parents=True, exist_ok=True)
    items, missing_audio = build_items(rows, find_audio(audio_dir),
                                       output_html.parent.resolve(), embed_audio, s3_links,
                                       build_settings(out).get("language", "en"))

    data = {
        "title": out.resolve().name,
        "storageKey": f"annotate-queue:{out.resolve()}",
        "minAgreement": float(rows[0].get("min_agreement") or 1.0),
        "items": items,
    }
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    output_html.write_text(HTML_TEMPLATE.replace("__DATA__", payload), encoding="utf-8")

    queue = sum(i["tier"] != "auto" for i in items)
    spot = sum(i["spot"] for i in items)
    print(f"Wrote {output_html} ({queue} queue rows, {spot} spot checks, "
          f"{len(items) - queue - spot} other auto rows)")
    if missing_audio:
        print(f"Warning: no audio found under {audio_dir} for {missing_audio} files")
    note = s3_links_note(audio_dir, embed_audio, s3_links)
    if note:
        print(note)


HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Annotation Queue</title>
<style>
:root {
  --bg: #f6f7f9; --card: #ffffff; --text: #1d2330; --muted: #667085; --border: #e3e6eb;
  --accent: #3b5bdb; --accent-bg: #e7ecff; --bad-bg: #ffe3e3; --bad: #c92a2a;
  --good-bg: #d3f9d8; --good: #2b8a3e; --warn-bg: #fff3bf; --warn: #a66900; --soft: #eef0f3;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg: #14161b; --card: #1d2027; --text: #e6e8ec; --muted: #9aa3b2; --border: #2e323b;
    --accent: #7c9cff; --accent-bg: #252f52; --bad-bg: #4a1f22; --bad: #ff8787;
    --good-bg: #1d3b26; --good: #69db7c; --warn-bg: #42371a; --warn: #ffd43b; --soft: #262a33;
  }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--text);
  font: 15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
header { position: sticky; top: 0; z-index: 5; background: var(--card);
  border-bottom: 1px solid var(--border); padding: 10px 16px; }
.bar { max-width: 1000px; margin: 0 auto; display: flex; flex-wrap: wrap; gap: 8px 14px; align-items: center; }
h1 { font-size: 17px; margin: 0 8px 0 0; }
select, button, textarea { font: inherit; color: var(--text); background: var(--bg);
  border: 1px solid var(--border); border-radius: 6px; padding: 4px 8px; }
button { cursor: pointer; }
button:hover { border-color: var(--accent); }
.stats { color: var(--muted); font-size: 13px; }
.progress { width: 100%; height: 5px; background: var(--border); border-radius: 3px; overflow: hidden; }
.progress span { display: block; height: 100%; background: var(--good); }
.help { color: var(--muted); font-size: 12px; width: 100%; }
kbd { font: 11px ui-monospace, monospace; border: 1px solid var(--border); border-radius: 3px; padding: 0 4px; }
.key { display: inline-block; border-radius: 4px; padding: 0 5px; }
.key.check { background: var(--warn-bg); color: var(--warn); }
.key.soft { background: var(--soft); }
main { max-width: 1000px; margin: 16px auto; padding: 0 16px 80px; }
.card { background: var(--card); border: 1px solid var(--border); border-left: 5px solid var(--border);
  border-radius: 10px; padding: 14px 16px; margin-bottom: 14px; scroll-margin-top: 130px; }
.card.current { outline: 2px solid var(--accent); }
.card.done { border-left-color: var(--good); }
.top { display: flex; flex-wrap: wrap; gap: 8px 12px; align-items: center; }
.rank { color: var(--muted); font-variant-numeric: tabular-nums; }
.fname { font: 600 14px ui-monospace, monospace; }
.badge { font-size: 12px; border-radius: 999px; padding: 1px 9px; font-weight: 600; }
.badge.review { background: var(--accent-bg); color: var(--accent); }
.badge.transcribe { background: var(--bad-bg); color: var(--bad); }
.badge.auto { background: var(--good-bg); color: var(--good); }
.badge.spot { background: var(--soft); color: var(--text); border: 1px dashed var(--muted); }
.contested { color: var(--muted); font-size: 13px; }
audio { width: 100%; max-width: 440px; height: 36px; margin-left: auto; }
.noaudio { margin-left: auto; color: var(--bad); font-size: 13px; }
.label { font-size: 12px; font-weight: 600; text-transform: uppercase; letter-spacing: .04em;
  color: var(--muted); margin: 10px 0 3px; }
.sentence { font-size: 16px; line-height: 2.1; word-wrap: break-word; }
.sentence.stale .phrase { opacity: .45; }
.phrase { display: inline-flex; flex-wrap: wrap; gap: 2px; border-radius: 7px; padding: 2px;
  vertical-align: middle; line-height: 1.4; }
.phrase.check { background: var(--warn-bg); box-shadow: inset 0 0 0 1px var(--warn); }
.phrase.soft { background: var(--soft); }
.opt { font-size: 15px; padding: 1px 7px; border: 1px solid transparent; background: transparent;
  border-radius: 5px; }
.opt.on { background: var(--card); border-color: var(--accent); color: var(--accent); font-weight: 600; }
.opt em { color: var(--muted); font-size: 13px; }
.reset { font-size: 12px; text-transform: none; letter-spacing: 0; margin-left: 8px;
  color: var(--accent); cursor: pointer; font-weight: 400; }
textarea { width: 100%; min-height: 54px; resize: vertical; font-size: 15px; }
.actions { display: flex; gap: 10px; align-items: center; margin-top: 8px; }
.submit { background: var(--accent); color: #fff; border-color: var(--accent); font-weight: 600; padding: 5px 16px; }
.done .submit { background: var(--good-bg); color: var(--good); border-color: var(--good); }
.status { font-size: 13px; color: var(--muted); }
details summary { cursor: pointer; color: var(--muted); font-size: 13px; margin-top: 8px; }
.models div { font-size: 14px; margin: 2px 0; }
.models b { font-weight: 600; color: var(--muted); }
.more { text-align: center; padding: 10px 0 30px; }
.empty { text-align: center; color: var(--muted); padding: 40px; }
</style>
</head>
<body>
<header>
  <div class="bar">
    <h1>Annotation queue</h1>
    <label>Show <select id="filter">
      <option value="queue">queue (review + transcribe + spot checks)</option>
      <option value="review">review only</option>
      <option value="transcribe">transcribe only</option>
      <option value="spot">spot checks only</option>
      <option value="auto">auto labels (all)</option>
      <option value="all">everything</option>
    </select></label>
    <label><input type="checkbox" id="todo"> not yet submitted</label>
    <button id="saveServer" hidden title="Write human_labels.csv into this page's folder">Save to server</button>
    <button id="export">Export annotations CSV</button>
    <button id="import">Import CSV</button>
    <input type="file" id="importFile" accept=".csv" hidden>
    <span class="stats" id="stats"></span>
    <div class="progress"><span id="progress"></span></div>
    <div class="help">Click the right words in each phrase:
      <span class="key check">highlighted</span> = the models disagree, listen;
      <span class="key soft">faint</span> = most models agree, change only if wrong.
      Type in the box for anything else. &nbsp;
      <kbd>Ctrl</kbd>+<kbd>Enter</kbd> submit &nbsp; <kbd>j</kbd>/<kbd>k</kbd> next/prev &nbsp;
      <kbd>p</kbd> play/pause &nbsp; <kbd>r</kbd> replay</div>
  </div>
</header>
<main id="list"></main>
<script>
const DATA = __DATA__;
const ITEMS = DATA.items, BY_FILE = Object.fromEntries(ITEMS.map(it => [it.file, it]));
let state = {};
try { state = JSON.parse(localStorage.getItem(DATA.storageKey) || "{}"); } catch (e) {}
function save() { try { localStorage.setItem(DATA.storageKey, JSON.stringify(state)); } catch (e) {} }

const $ = (s, el = document) => el.querySelector(s);
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
// Scripts written without spaces (Chinese, Japanese, Thai, ...): no space between their characters
const NS_GAP = /([\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Thai}\p{Script=Lao}\p{Script=Khmer}\p{Script=Myanmar}]) (?=[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Thai}\p{Script=Lao}\p{Script=Khmer}\p{Script=Myanmar}])/gu;
const tidy = s => s.replace(NS_GAP, "$1");
const norm = s => tidy(String(s || "").toUpperCase().replace(/[^\p{L}\p{M}\p{N}' ]/gu, " ").split(/\s+/).filter(Boolean).join(" "));
const inQueue = it => it.tier !== "auto" || it.spot;

function st(file) {
  const it = BY_FILE[file];
  if (!state[file]) state[file] = {choices: it.parts.map(() => 0), text: null, edited: false, submitted: false};
  return state[file];
}
function assembled(it, choices) {
  return tidy(it.parts.map((p, i) => typeof p === "string" ? p : p.options[choices[i] || 0].text)
    .filter(Boolean).join(" "));
}
function currentText(it) {
  const s = st(it.file);
  return s.edited && s.text != null ? s.text : assembled(it, s.choices);
}

function phraseHtml(p, i, sel) {
  return `<span class="phrase ${p.check ? "check" : "soft"}">${p.options.map((o, j) =>
    `<button class="opt ${sel === j ? "on" : ""}" data-p="${i}" data-o="${j}" title="${esc(o.models.length
      ? "heard by " + o.models.join(", ") : "ROVER vote")}">${o.text ? esc(o.text) : "<em>(no word)</em>"}</button>`).join("")}</span>`;
}
function card(it, rank) {
  const s = st(it.file);
  const sentence = it.parts.map((p, i) => typeof p === "string" ? esc(p) : phraseHtml(p, i, s.choices[i] || 0)).join(" ");
  const nPhrases = it.parts.filter(p => typeof p !== "string").length;
  return `<section class="card ${s.submitted ? "done" : ""}" data-file="${esc(it.file)}">
  <div class="top">
    <span class="rank">#${rank}</span><span class="fname">${esc(it.file)}</span>
    <span class="badge ${it.tier}">${it.tier}</span>${it.spot ? '<span class="badge spot" title="The models agreed on this clip. It is checked by a person to measure how accurate the automatic labels are.">spot check</span>' : ""}
    <span class="contested">${it.contested} contested word${it.contested === 1 ? "" : "s"}</span>
    ${it.audio ? `<audio controls preload="none" src="${esc(it.audio)}"></audio>` : '<span class="noaudio">audio not found</span>'}
  </div>
  <div class="label">${nPhrases ? "Choose the right words" : "Draft (all models agree)"}</div>
  <div class="sentence ${s.edited ? "stale" : ""}">${sentence || "<em>(no draft)</em>"}</div>
  <div class="label">Annotation<span class="reset" ${s.edited ? "" : "hidden"}>reset to choices</span></div>
  <textarea spellcheck="false">${esc(currentText(it))}</textarea>
  <div class="actions"><button class="submit">${s.submitted ? "Submitted ✓" : "Submit"}</button>
    <span class="status">${status(it)}</span></div>
  <details class="models"><summary>Each model's transcript</summary>${it.models.map(m =>
    `<div><b>${esc(m.name)}</b> ${esc(m.text) || "<em>(empty)</em>"}</div>`).join("")}</details>
</section>`;
}
function status(it) {
  const s = state[it.file];
  if (!s || !s.submitted) return it.spot ? "spot check: the models agreed; correct it if it is wrong, then submit"
    : it.tier === "auto" ? "accepted automatically; submit only to confirm or correct" : "";
  if (it.tier === "auto") return norm(s.text) === norm(it.label) ? "checked, unchanged" : "corrected";
  return s.edited ? "submitted (typed)" : "submitted";
}

let visible = [], current = -1;
function render() {
  const filter = $("#filter").value, todo = $("#todo").checked;
  visible = ITEMS.filter(it => {
    if (filter === "queue" && !inQueue(it)) return false;
    if (filter === "spot" && !it.spot) return false;
    if (["review", "transcribe", "auto"].includes(filter) && it.tier !== filter) return false;
    return !(todo && state[it.file] && state[it.file].submitted);
  });
  const nAuto = ITEMS.filter(it => it.tier === "auto" && !it.spot).length;
  $("#list").innerHTML = (visible.length ? visible.map((it, i) => card(it, i + 1)).join("")
    : '<div class="empty">Nothing to show.</div>')
    + (filter === "queue" && nAuto ? `<div class="more"><button id="toAuto">Optional: look through the ${nAuto} other auto labels</button></div>` : "");
  current = -1;
  stats();
}
function stats() {
  const queue = ITEMS.filter(inQueue), auto = ITEMS.filter(it => it.tier === "auto");
  const done = queue.filter(it => state[it.file] && state[it.file].submitted).length;
  const checked = auto.filter(it => state[it.file] && state[it.file].submitted);
  const corrected = checked.filter(it => norm(state[it.file].text) !== norm(it.label)).length;
  const nSpot = auto.filter(it => it.spot).length;
  $("#stats").textContent = `${done} / ${queue.length} queue rows submitted`
    + (nSpot ? ` (${nSpot} are spot checks)` : "") + ` · ${checked.length} auto rows checked (${corrected} corrected)`;
  $("#progress").style.width = `${queue.length ? 100 * done / queue.length : 100}%`;
}
function refresh(cardEl) {
  const it = BY_FILE[cardEl.dataset.file], s = st(it.file);
  cardEl.querySelectorAll(".opt").forEach(b => b.classList.toggle("on", (s.choices[+b.dataset.p] || 0) === +b.dataset.o));
  $(".sentence", cardEl).classList.toggle("stale", s.edited);
  $(".reset", cardEl).hidden = !s.edited;
  cardEl.classList.toggle("done", s.submitted);
  $(".submit", cardEl).textContent = s.submitted ? "Submitted ✓" : "Submit";
  $(".status", cardEl).textContent = status(it);
}
function changed(cardEl) {
  const s = st(cardEl.dataset.file);
  if (s.submitted) { s.submitted = false; }
  save(); refresh(cardEl); stats();
}
function submit(cardEl) {
  const it = BY_FILE[cardEl.dataset.file], s = st(it.file), text = $("textarea", cardEl).value.trim();
  if (!norm(text)) { alert("The annotation is empty. Type what is said, or leave this row for later."); return; }
  Object.assign(s, {text, submitted: true});
  save(); refresh(cardEl); stats();
  const cards = [...document.querySelectorAll(".card")], i = cards.indexOf(cardEl);
  const next = cards.findIndex((c, k) => k > i && !(state[c.dataset.file] || {}).submitted);
  document.querySelectorAll("audio").forEach(a => a.pause());
  focusCard(next >= 0 ? next : i + 1);
}

$("#list").addEventListener("click", e => {
  if (e.target.id === "toAuto") { $("#filter").value = "auto"; render(); window.scrollTo(0, 0); return; }
  const cardEl = e.target.closest(".card"); if (!cardEl) return;
  focusCard([...document.querySelectorAll(".card")].indexOf(cardEl), false);
  const it = BY_FILE[cardEl.dataset.file], s = st(it.file), ta = $("textarea", cardEl);
  const opt = e.target.closest(".opt");
  if (opt) {
    s.choices[+opt.dataset.p] = +opt.dataset.o;
    if (!s.edited) ta.value = assembled(it, s.choices);
    changed(cardEl);
  } else if (e.target.closest(".reset")) {
    Object.assign(s, {edited: false, text: null}); ta.value = assembled(it, s.choices); changed(cardEl);
  } else if (e.target.closest(".submit")) {
    submit(cardEl);
  }
});
$("#list").addEventListener("input", e => {
  if (e.target.tagName !== "TEXTAREA") return;
  const cardEl = e.target.closest(".card"), it = BY_FILE[cardEl.dataset.file], s = st(it.file);
  s.text = e.target.value;
  s.edited = norm(s.text) !== norm(assembled(it, s.choices));
  changed(cardEl);
});
// Only one clip plays at a time.
document.addEventListener("play", e => document.querySelectorAll("audio").forEach(a => a !== e.target && a.pause()), true);

function focusCard(i, scroll = true) {
  const cards = document.querySelectorAll(".card");
  if (!cards.length) return;
  i = Math.max(0, Math.min(cards.length - 1, i));
  if (cards[current]) cards[current].classList.remove("current");
  current = i; cards[i].classList.add("current");
  if (scroll) cards[i].scrollIntoView({behavior: "smooth", block: "start"});
}
document.addEventListener("keydown", e => {
  const cards = document.querySelectorAll(".card");
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
    const cardEl = e.target.closest ? e.target.closest(".card") : null;
    if (cardEl || cards[current]) { e.preventDefault(); submit(cardEl || cards[current]); }
    return;
  }
  if (e.target.matches("input, textarea, select") || e.ctrlKey || e.metaKey || e.altKey) return;
  const c = cards[current], audio = c && $("audio", c);
  if (e.key === "j") { document.querySelectorAll("audio").forEach(a => a.pause()); focusCard(current + 1); }
  else if (e.key === "k") { document.querySelectorAll("audio").forEach(a => a.pause()); focusCard(current - 1); }
  else if (e.key === "p" && audio) { audio.paused ? audio.play() : audio.pause(); }
  else if (e.key === "r" && audio) { audio.currentTime = 0; audio.play(); }
  else return;
  e.preventDefault();
});

function exportCsv() {
  const q = s => `"${String(s ?? "").replace(/"/g, '""')}"`;
  const lines = [["file_name", "annotation", "tier", "edited"].join(",")];
  ITEMS.forEach(it => {
    const s = state[it.file];
    if (s && s.submitted) lines.push([it.file, s.text, it.tier, s.edited].map(q).join(","));
  });
  return lines.join("\n") + "\n";
}
$("#export").addEventListener("click", () => {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([exportCsv()], {type: "text/csv"}));
  a.download = "human_labels.csv"; a.click();
});

// Served by the web app (webapp/app.py): save human_labels.csv next to this page
async function saveToServer() {
  const res = await fetch("/api/save-human-labels", {
    method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({page_path: location.pathname, csv: exportCsv()}),
  });
  const body = await res.json();
  if (!res.ok) throw new Error(body.detail || res.statusText);
  return body.rows;
}
// For the web app's Annotate step (its Autocomplete button saves this page's work first)
window.annotationQueue = {
  saveToServer,
  counts: () => {
    const queue = ITEMS.filter(it => it.tier !== "auto"), spot = ITEMS.filter(it => it.spot);
    const sub = it => state[it.file] && state[it.file].submitted;
    return {queue: queue.length,
            submitted: queue.filter(sub).length,
            spot: spot.length, spot_done: spot.filter(sub).length,
            exported: ITEMS.filter(it => state[it.file] && state[it.file].submitted).length};
  },
};
if (location.protocol.startsWith("http")) {
  const btn = $("#saveServer");
  btn.hidden = false;
  btn.addEventListener("click", async () => {
    btn.disabled = true;
    try {
      btn.textContent = `Saved ${await saveToServer()} to server ✓`;
      setTimeout(() => { btn.textContent = "Save to server"; }, 3000);
    } catch (e) {
      alert("Save to server failed: " + e.message);
    } finally {
      btn.disabled = false;
    }
  });
}

function parseCSV(text) {
  const rows = []; let row = [], f = "", quoted = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (quoted) {
      if (c === '"') { if (text[i + 1] === '"') { f += '"'; i++; } else quoted = false; }
      else f += c;
    } else if (c === '"') quoted = true;
    else if (c === ",") { row.push(f); f = ""; }
    else if (c === "\n") { row.push(f); rows.push(row); row = []; f = ""; }
    else if (c !== "\r") f += c;
  }
  if (f || row.length) { row.push(f); rows.push(row); }
  return rows;
}
$("#import").addEventListener("click", () => $("#importFile").click());
$("#importFile").addEventListener("change", async e => {
  const file = e.target.files[0]; if (!file) return;
  const [head, ...rows] = parseCSV(await file.text());
  const fi = head.indexOf("file_name"), ai = head.indexOf("annotation");
  if (fi < 0 || ai < 0) { alert("The CSV needs file_name and annotation columns."); return; }
  let n = 0;
  rows.forEach(r => {
    const it = BY_FILE[r[fi]], text = (r[ai] || "").trim();
    if (!it || !norm(text)) return;
    const s = st(it.file);
    Object.assign(s, {text, edited: norm(text) !== norm(assembled(it, s.choices)), submitted: true});
    n++;
  });
  save(); render(); e.target.value = "";
  alert(`Imported ${n} annotations.`);
});

[$("#filter"), $("#todo")].forEach(el => el.addEventListener("change", render));
document.title = "Annotation Queue – " + DATA.title;
render();
</script>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(
        description="Build an HTML page to annotate the review queue of pseudo_label.py."
    )
    parser.add_argument("--output-dir", default="pseudo_labels",
                        help="The --output-dir given to `pseudo_label.py build`.")
    parser.add_argument("--audio-dir", required=True,
                        help="Folder with the audio files (searched recursively), or "
                             "s3://bucket/prefix/, or clearml://<dataset id>[/folder].")
    parser.add_argument("--output-html", default=None,
                        help="Where to write the page (default: <output-dir>/annotation.html).")
    parser.add_argument("--embed-audio", action="store_true",
                        help="Embed the audio in the HTML (large, but portable).")
    parser.add_argument("--s3-links", choices=S3_LINK_MODES, default="presigned",
                        help="S3 audio only: presigned URLs (valid 7 days, play anywhere that "
                             "reaches the endpoint) or proxy (/s3/... through the web app).")
    args = parser.parse_args()
    build_annotation_page(args.output_dir, args.audio_dir, args.output_html, args.embed_audio,
                          args.s3_links)


if __name__ == "__main__":
    main()
