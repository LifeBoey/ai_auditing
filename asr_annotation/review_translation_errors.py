"""
Build an HTML page for a human to review the output of detect_translation_errors.py.

Inputs:
    scores CSV             translation_scores.csv from detect_translation_errors.py
                           (it carries the language, source text and reference)
    audio dir              folder containing the audio (searched recursively), or
                           an s3://bucket/prefix/ (audio_source.py)
    translation CSVs       optional, one per model, to show every model's own
                           translation next to the consensus one

The page lists every utterance, most suspicious first (by --method; changeable
in the page). Each card has an audio player, the source-language text, the
reference translation and the consensus translation (the model translation
closest to the other models) with differing words highlighted, the suspect
words, and every method's score. The reviewer can mark each reference as
correct / wrong / unsure, type a corrected translation, and export their
verdicts as CSV. Verdicts are kept in the browser between visits.

Usage:
    python review_translation_errors.py --scores-csv label_error_scores/translation_scores.csv \\
        --audio-dir ../DATA/translation_test --translations translations/*.csv \\
        --output-html HTMLS_for_label_error_review/translation_review.html

By default the page links to the audio files by relative path, so keep the HTML
where it was written (or pass --embed-audio to put the audio inside the HTML,
which makes one large but portable file). For S3 audio the page links to
presigned URLs (valid 7 days), or with --s3-links proxy to the web app's /s3/ route.
"""

import json
import argparse
from pathlib import Path

from review_label_errors import (S3_LINK_MODES, read_csv, to_number, find_audio, audio_src,
                                 s3_links_note, word_diff)
from detect_translation_errors import METHODS, DEFAULT_METHOD, DEFAULT_THRESHOLDS, read_translations

# Score columns shown on every card, in this order, with a short description.
METRIC_COLUMNS = [
    ("rank_mean", "mean percentile rank of the ensembled methods"),
    ("rrf", "reciprocal rank fusion of the ensembled methods"),
    ("vote", "fraction of ensembled methods that flag the row"),
    ("chrf_mean", "1 - mean chrF vs the models"),
    ("chrf_best", "1 - chrF vs the closest model"),
    ("chrf_relative", "how much further from the models than they are from each other"),
    ("bleu_multi", "1 - BLEU with every model as a reference"),
    ("ter_min", "TER vs the closest model"),
    ("content_error_rate", "max(unsupported, missing) / content words"),
    ("content_relative", "unsupported + missing, minus the models' own unsupported words"),
    ("unsupported_words", "content words no model used"),
    ("missing_words", "content words every model used that the reference lacks"),
    ("length_deviation", "|log(reference length / model length)|"),
    ("model_agreement", "mean chrF between the models (how easy the audio is)"),
]


def build_items(scores, model_translations, audio_files, html_dir, embed,
                s3_links="presigned"):
    items, missing_audio = [], 0
    model_names = sorted({c[len("chrf_"):] for c in scores[0]
                          if c.startswith("chrf_") and c not in METHODS}
                         | set(model_translations))
    for row in scores:
        name = row["file_name"]
        reference = row.get("annotation", "")
        consensus = row.get("consensus_translation", "")
        ref_tokens, cons_tokens = word_diff(reference, consensus)

        models = []
        for model in model_names:
            text = model_translations.get(model, {}).get(name)
            models.append({
                "name": model,
                "chrf": to_number(row.get(f"chrf_{model}")),
                "tokens": word_diff(reference, text)[1] if text is not None else None,
            })

        path = audio_files.get(name)
        if path is None:
            missing_audio += 1
        items.append({
            "file": name,
            "language": row.get("language", ""),
            "audio": audio_src(path, html_dir, embed, s3_links) if path else None,
            "source": row.get("source_text", ""),
            "ref": ref_tokens,
            "cons": cons_tokens,
            "consModel": row.get("consensus_model", ""),
            "suspect": row.get("suspect_words", "").split(),
            "flagged": row.get("flagged", "").strip().lower() == "true",
            "metrics": {col: to_number(row.get(col)) for col, _ in METRIC_COLUMNS if col in row},
            "num_models": to_number(row.get("num_models")),
            "models": models,
        })
    return items, missing_audio


def build_review_page(scores_csv, audio_dir, output_html, translation_csvs=(),
                      method=DEFAULT_METHOD, embed_audio=False, s3_links="presigned"):
    """
    Write a self-contained HTML review page for every row of scores_csv.

    Args:
        scores_csv: translation_scores.csv from detect_translation_errors.py.
        audio_dir: Folder (or s3:// prefix) searched recursively for the audio files.
        output_html: Where the page is written.
        translation_csvs: Optional per-model translation CSVs (named by file stem).
        method: The method the scores were flagged by: the default sort, and
            highlighted on each card.
        embed_audio: Embed the audio as base64 instead of linking to it.
    """
    scores = read_csv(scores_csv)
    if not scores:
        raise SystemExit(f"{scores_csv} has no rows")
    model_translations = {Path(p).stem: read_translations(p) for p in translation_csvs}

    output_html = Path(output_html)
    output_html.parent.mkdir(parents=True, exist_ok=True)
    items, missing_audio = build_items(scores, model_translations, find_audio(audio_dir),
                                       output_html.parent.resolve(), embed_audio, s3_links)

    sort_keys = [method] + [c for c, _ in METRIC_COLUMNS if c != method and c in scores[0]]
    data = {
        "title": Path(scores_csv).name,
        "storageKey": f"translation-review:{Path(scores_csv).resolve()}",
        "metricInfo": [[c, d] for c, d in METRIC_COLUMNS],
        "sortKeys": sort_keys,
        "method": method,
        "threshold": DEFAULT_THRESHOLDS.get(method),
        "languages": sorted({i["language"] for i in items}),
        "items": items,
    }
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    output_html.write_text(HTML_TEMPLATE.replace("__DATA__", payload), encoding="utf-8")

    print(f"Wrote {output_html} ({len(items)} utterances, "
          f"{sum(i['flagged'] for i in items)} flagged)")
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
<title>Translation Review</title>
<style>
:root {
  --bg: #f6f7f9; --card: #ffffff; --text: #1d2330; --muted: #667085; --border: #e3e6eb;
  --accent: #3b5bdb; --bad-bg: #ffe3e3; --bad: #c92a2a; --good-bg: #d3f9d8; --good: #2b8a3e;
  --warn-bg: #fff3bf; --warn: #a66900; --bar: #94a3c4; --bar-hi: #e8590c;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg: #14161b; --card: #1d2027; --text: #e6e8ec; --muted: #9aa3b2; --border: #2e323b;
    --accent: #7c9cff; --bad-bg: #4a1f22; --bad: #ff8787; --good-bg: #1d3b26; --good: #69db7c;
    --warn-bg: #42371a; --warn: #ffd43b; --bar: #5c6884; --bar-hi: #ff922b;
  }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--text);
  font: 15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
header { position: sticky; top: 0; z-index: 5; background: var(--card);
  border-bottom: 1px solid var(--border); padding: 10px 16px; }
.bar { max-width: 1100px; margin: 0 auto; display: flex; flex-wrap: wrap; gap: 8px 14px; align-items: center; }
h1 { font-size: 17px; margin: 0 8px 0 0; }
select, input[type=search], button, textarea { font: inherit; color: var(--text); background: var(--bg);
  border: 1px solid var(--border); border-radius: 6px; padding: 4px 8px; }
button { cursor: pointer; }
button:hover { border-color: var(--accent); }
.stats { color: var(--muted); font-size: 13px; }
.help { color: var(--muted); font-size: 12px; width: 100%; }
kbd { font: 11px ui-monospace, monospace; border: 1px solid var(--border); border-radius: 3px; padding: 0 4px; }
main { max-width: 1100px; margin: 16px auto; padding: 0 16px 80px; }
.card { background: var(--card); border: 1px solid var(--border); border-radius: 10px;
  padding: 14px 16px; margin-bottom: 14px; scroll-margin-top: 110px; }
.card.current { outline: 2px solid var(--accent); }
.card.v-gt_ok { border-left: 5px solid var(--good); }
.card.v-gt_wrong { border-left: 5px solid var(--bad); }
.card.v-unsure { border-left: 5px solid var(--warn); }
.top { display: flex; flex-wrap: wrap; gap: 8px 12px; align-items: center; }
.rank { color: var(--muted); font-variant-numeric: tabular-nums; }
.fname { font: 600 14px ui-monospace, monospace; }
.badge { font-size: 12px; border-radius: 999px; padding: 1px 9px; font-weight: 600; }
.badge.flag { background: var(--bad-bg); color: var(--bad); }
.badge.ok { background: var(--good-bg); color: var(--good); }
.badge.lang { background: var(--bg); color: var(--muted); border: 1px solid var(--border); }
audio { width: 100%; max-width: 480px; height: 36px; margin-left: auto; }
.noaudio { margin-left: auto; color: var(--bad); font-size: 13px; }
.grid { display: grid; grid-template-columns: minmax(0, 1fr) 300px; gap: 16px; margin-top: 10px; }
@media (max-width: 820px) { .grid { grid-template-columns: minmax(0, 1fr); } audio { margin-left: 0; } }
.label { font-size: 12px; font-weight: 600; text-transform: uppercase; letter-spacing: .04em; color: var(--muted); margin: 8px 0 2px; }
.text { font-size: 16px; line-height: 1.7; overflow-wrap: anywhere; }
.text.src { color: var(--muted); font-size: 15px; }
.text.gt .chg { background: var(--bad-bg); color: var(--bad); border-radius: 3px; padding: 0 2px; }
.text .chg { background: var(--good-bg); color: var(--good); border-radius: 3px; padding: 0 2px; }
.models { font-size: 14px; }
.models .text { font-size: 14px; }
.suspect { display: flex; flex-wrap: wrap; gap: 4px; margin-top: 2px; }
.chip { font: 12px ui-monospace, monospace; border-radius: 4px; padding: 0 5px; }
.chip.plus { background: var(--bad-bg); color: var(--bad); }
.chip.minus { background: var(--good-bg); color: var(--good); }
table { width: 100%; border-collapse: collapse; font-size: 13px; font-variant-numeric: tabular-nums; }
td { padding: 2px 4px; border-bottom: 1px solid var(--border); }
td.num { text-align: right; white-space: nowrap; }
td.hi { color: var(--bad); font-weight: 700; }
tr.main td:first-child { font-weight: 700; }
.wbar { height: 7px; background: var(--border); border-radius: 4px; min-width: 60px; }
.wbar span { display: block; height: 100%; border-radius: 4px; background: var(--bar); }
.wbar span.hi { background: var(--bar-hi); }
.review { display: flex; flex-wrap: wrap; gap: 8px; align-items: flex-start; margin-top: 12px;
  border-top: 1px dashed var(--border); padding-top: 10px; }
.review button.on.gt_ok { background: var(--good-bg); color: var(--good); border-color: var(--good); }
.review button.on.gt_wrong { background: var(--bad-bg); color: var(--bad); border-color: var(--bad); }
.review button.on.unsure { background: var(--warn-bg); color: var(--warn); border-color: var(--warn); }
.review textarea { flex: 1 1 320px; min-height: 34px; resize: vertical; }
details summary { cursor: pointer; color: var(--muted); font-size: 13px; margin-top: 6px; }
.empty { text-align: center; color: var(--muted); padding: 40px; }
</style>
</head>
<body>
<header>
  <div class="bar">
    <h1>Translation review</h1>
    <label>Sort <select id="sort"></select></label>
    <label>Language <select id="language"><option value="">all</option></select></label>
    <label>Show <select id="filter">
      <option value="all">all</option>
      <option value="flagged">flagged only</option>
      <option value="unreviewed">not yet reviewed</option>
      <option value="gt_wrong">marked wrong</option>
      <option value="unsure">marked unsure</option>
    </select></label>
    <input type="search" id="search" placeholder="Search file or words">
    <button id="export">Export verdicts CSV</button>
    <span class="stats" id="stats"></span>
    <div class="help"><kbd>j</kbd>/<kbd>k</kbd> next/prev &nbsp; <kbd>p</kbd> play/pause &nbsp; <kbd>r</kbd> replay
      &nbsp; <kbd>1</kbd> reference correct &nbsp; <kbd>2</kbd> reference wrong &nbsp; <kbd>3</kbd> unsure &nbsp;
      Red = in the reference but not the model translation; green = in the model translation but not the reference.
      Wording differences are normal in translation: judge the meaning.</div>
  </div>
</header>
<main id="list"></main>
<script>
const DATA = __DATA__;
const VERDICTS = [["gt_ok", "Reference correct"], ["gt_wrong", "Reference wrong"], ["unsure", "Unsure"]];
let reviews = {};
try { reviews = JSON.parse(localStorage.getItem(DATA.storageKey) || "{}"); } catch (e) {}
function save() { try { localStorage.setItem(DATA.storageKey, JSON.stringify(reviews)); } catch (e) {} }

const $ = (s, el = document) => el.querySelector(s);
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
const fmt = v => v == null ? "–" : Number.isInteger(v) ? v : v.toFixed(3);
const plain = toks => toks.map(t => t[0]).join(" ");
const tokens = (toks, cls) => `<div class="text ${cls}">${toks.length ? toks.map(([w, c]) =>
  c ? `<span class="chg">${esc(w)}</span>` : esc(w)).join(" ") : "<em>(empty)</em>"}</div>`;

DATA.items.forEach((it, i) => { it.order = i; it.haystack = (it.file + " " + it.source + " " + plain(it.ref) + " " + plain(it.cons)).toLowerCase(); });
const sortSel = $("#sort");
sortSel.innerHTML = DATA.sortKeys.map(k => `<option value="${k}">${k} ↓</option>`).join("");
$("#language").innerHTML += DATA.languages.map(l => `<option value="${esc(l)}">${esc(l)}</option>`).join("");

function card(it, rank) {
  const r = reviews[it.file] || {};
  const m = it.metrics;
  const metricRows = DATA.metricInfo.filter(([k]) => k in m).map(([k, d]) =>
    `<tr title="${esc(d)}" class="${k === DATA.method ? "main" : ""}"><td>${k}</td><td class="num ${k === DATA.method && it.flagged ? "hi" : ""}">${fmt(m[k])}</td></tr>`).join("");
  const modelRows = it.models.map(md => {
    const c = md.chrf == null ? 0 : Math.max(0, Math.min(md.chrf, 1));
    return `<tr><td>${esc(md.name)}</td><td style="width:40%"><div class="wbar"><span class="${c < 0.4 ? "hi" : ""}" style="width:${c * 100}%"></span></div></td><td class="num">${fmt(md.chrf)}</td></tr>`;
  }).join("");
  const modelTexts = it.models.filter(md => md.tokens).map(md =>
    `<div class="label">${esc(md.name)} (chrF ${fmt(md.chrf)})</div>${tokens(md.tokens, "")}`).join("");
  return `<section class="card ${r.verdict ? "v-" + r.verdict : ""}" data-file="${esc(it.file)}">
  <div class="top">
    <span class="rank">#${rank}</span><span class="fname">${esc(it.file)}</span>
    <span class="badge lang">${esc(it.language)}</span>
    ${it.flagged ? '<span class="badge flag">flagged</span>' : '<span class="badge ok">not flagged</span>'}
    ${it.audio ? `<audio controls preload="none" src="${esc(it.audio)}"></audio>` : '<span class="noaudio">audio not found</span>'}
  </div>
  <div class="grid">
    <div>
      <div class="label">Source text (${esc(it.language)})</div><div class="text src" dir="auto">${esc(it.source) || "<em>(none)</em>"}</div>
      <div class="label">Reference translation</div>${tokens(it.ref, "gt")}
      <div class="label">Consensus translation (${esc(it.consModel)}, closest to the other ${(it.num_models ?? it.models.length) - 1} models)</div>${tokens(it.cons, "")}
      ${it.suspect.length ? `<div class="label">Suspect words</div><div class="suspect">${it.suspect.map(s =>
        `<span class="chip ${s[0] === "+" ? "plus" : "minus"}" title="${s[0] === "+" ? "in the reference, no model used it" : "every model used it, missing from the reference"}">${esc(s)}</span>`).join("")}</div>` : ""}
      ${modelTexts ? `<details class="models"><summary>Each model's translation</summary>${modelTexts}</details>` : ""}
    </div>
    <div>
      <div class="label">Scores (higher = more suspicious)</div><table>${metricRows}</table>
      <div class="label">chrF of reference vs each model</div><table>${modelRows}</table>
    </div>
  </div>
  <div class="review">
    ${VERDICTS.map(([v, l]) => `<button data-v="${v}" class="${v} ${r.verdict === v ? "on" : ""}">${l}</button>`).join("")}
    <button data-copy title="Copy the consensus translation into the correction box">Use consensus ↓</button>
    <textarea placeholder="Corrected translation / notes (optional)">${esc(r.correction || "")}</textarea>
  </div>
</section>`;
}

let visible = [], current = -1;
function render() {
  const key = sortSel.value, filter = $("#filter").value, lang = $("#language").value;
  const q = $("#search").value.trim().toLowerCase();
  visible = DATA.items.filter(it => {
    const v = (reviews[it.file] || {}).verdict;
    if (lang && it.language !== lang) return false;
    if (filter === "flagged" && !it.flagged) return false;
    if (filter === "unreviewed" && v) return false;
    if ((filter === "gt_wrong" || filter === "unsure") && v !== filter) return false;
    return !q || it.haystack.includes(q);
  }).sort((a, b) => ((b.metrics[key] ?? -1) - (a.metrics[key] ?? -1)) || a.order - b.order);
  $("#list").innerHTML = visible.length ? visible.map((it, i) => card(it, i + 1)).join("")
    : '<div class="empty">No utterances match.</div>';
  current = -1;
  stats();
}
function stats() {
  const n = DATA.items.length, done = DATA.items.filter(it => (reviews[it.file] || {}).verdict).length;
  const wrong = DATA.items.filter(it => (reviews[it.file] || {}).verdict === "gt_wrong").length;
  $("#stats").textContent = `${visible.length} shown · ${done}/${n} reviewed · ${wrong} marked wrong`;
}
function setReview(file, patch) {
  reviews[file] = Object.assign(reviews[file] || {}, patch);
  save(); stats();
}
function setVerdict(cardEl, v) {
  const file = cardEl.dataset.file, r = reviews[file] || {};
  const nv = r.verdict === v ? null : v;
  setReview(file, {verdict: nv});
  cardEl.className = "card" + (nv ? " v-" + nv : "") + (cardEl.classList.contains("current") ? " current" : "");
  cardEl.querySelectorAll("button[data-v]").forEach(b => b.classList.toggle("on", b.dataset.v === nv));
}

$("#list").addEventListener("click", e => {
  const cardEl = e.target.closest(".card"); if (!cardEl) return;
  focusCard([...document.querySelectorAll(".card")].indexOf(cardEl), false);
  const b = e.target.closest("button"); if (!b) return;
  if (b.dataset.v) setVerdict(cardEl, b.dataset.v);
  if ("copy" in b.dataset) {
    const it = DATA.items.find(x => x.file === cardEl.dataset.file), ta = $("textarea", cardEl);
    ta.value = plain(it.cons); setReview(it.file, {correction: ta.value});
  }
});
$("#list").addEventListener("input", e => {
  if (e.target.tagName === "TEXTAREA") setReview(e.target.closest(".card").dataset.file, {correction: e.target.value});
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
  if (e.target.matches("input, textarea, select") || e.ctrlKey || e.metaKey || e.altKey) return;
  const cards = document.querySelectorAll(".card"), c = cards[current], audio = c && $("audio", c);
  if (e.key === "j") { document.querySelectorAll("audio").forEach(a => a.pause()); focusCard(current + 1); }
  else if (e.key === "k") { document.querySelectorAll("audio").forEach(a => a.pause()); focusCard(current - 1); }
  else if (e.key === "p" && audio) { audio.paused ? audio.play() : audio.pause(); }
  else if (e.key === "r" && audio) { audio.currentTime = 0; audio.play(); }
  else if ("123".includes(e.key) && c) { setVerdict(c, VERDICTS[+e.key - 1][0]); }
  else return;
  e.preventDefault();
});

$("#export").addEventListener("click", () => {
  const q = s => `"${String(s ?? "").replace(/"/g, '""')}"`;
  const lines = [["file_name", "language", "verdict", "reference", "consensus", "correction", DATA.method, "flagged"].join(",")];
  DATA.items.forEach(it => {
    const r = reviews[it.file] || {};
    lines.push([it.file, it.language, r.verdict || "", plain(it.ref), plain(it.cons), r.correction || "",
      it.metrics[DATA.method] ?? "", it.flagged].map(q).join(","));
  });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([lines.join("\n") + "\n"], {type: "text/csv"}));
  a.download = "translation_review_verdicts.csv"; a.click();
});
[sortSel, $("#filter"), $("#language")].forEach(el => el.addEventListener("change", render));
$("#search").addEventListener("input", render);
document.title = "Translation Review – " + DATA.title;
render();
</script>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(
        description="Build an HTML page to review suspected reference-translation errors.")
    parser.add_argument("--scores-csv", default="label_error_scores/translation_scores.csv")
    parser.add_argument("--audio-dir", required=True,
                        help="Folder with the audio files (searched recursively), or "
                             "s3://bucket/prefix/, or clearml://<dataset id>[/folder].")
    parser.add_argument("--translations", nargs="*", default=[],
                        help="Optional per-model translation CSVs to show each model's output.")
    parser.add_argument("--method", default=DEFAULT_METHOD, choices=METHODS,
                        help="Method the scores were flagged by (default sort; highlighted).")
    parser.add_argument("--output-html",
                        default="HTMLS_for_label_error_review/translation_review.html")
    parser.add_argument("--embed-audio", action="store_true",
                        help="Embed audio in the HTML (portable, but large).")
    parser.add_argument("--s3-links", choices=S3_LINK_MODES, default="presigned",
                        help="S3 audio only: presigned URLs (valid 7 days, play anywhere that "
                             "reaches the endpoint) or proxy (/s3/... through the web app).")
    args = parser.parse_args()
    build_review_page(
        scores_csv=args.scores_csv,
        audio_dir=args.audio_dir,
        output_html=args.output_html,
        translation_csvs=args.translations,
        method=args.method,
        embed_audio=args.embed_audio,
        s3_links=args.s3_links,
    )


if __name__ == "__main__":
    main()
