# ASR annotation pipeline

Two jobs, using an ensemble of speech-recognition models:

1. **Audit:** you have transcripts (annotations) and want to find the wrong ones.
   - **A1:** audit your real annotations.
   - **A2:** test the audit itself: plant known errors into correct annotations and measure how many get caught, and at which threshold.
2. **Generate:** you have audio but no transcripts, and want to create them with as little human work as possible.

Both start the same way: transcribe the audio with several models, then combine their outputs with **ROVER**, a word-by-word majority vote between the models.

## One-time setup

Run everything in WSL, from `asr_annotation`. Use an environment with a working CUDA torch.

```bash
PY=~/your/venv/bin/python
~/your/venv/bin/pip install jiwer
```

## Step 1 (both jobs): transcribe with each model

Run this once per model. Each run writes `file_name,annotation` for every audio file in the folder.

```bash
$PY transcribe.py --model facebook/wav2vec2-large-960h-lv60-self \
    --audio-dir <AUDIO_DIR> --output-csv transcripts/wav2vec2_large.csv --device cuda --fp16

$PY transcribe.py --model facebook/hubert-large-ls960-ft \
    --audio-dir <AUDIO_DIR> --output-csv transcripts/hubert_large.csv --device cuda --fp16

$PY transcribe.py --model openai/whisper-large-v3-turbo \
    --audio-dir <AUDIO_DIR> --output-csv transcripts/whisper_turbo.csv --device cuda --fp16 \
    --language en --chunk-length-s 30
```

- **The model name decides where it runs:** any Hugging Face model id or local model folder runs on your GPU. A URL (`http://...`) sends the audio to a model server instead.
- **Use at least 3 models,** so that votes can break ties.

## Job A1: annotation audit

```
audio ─► transcribe.py ×3 ─► ROVER vote ─┐
                                         ├─► compare word by word ─► flagged rows
your annotations CSV ────────────────────┘
```

```bash
$PY detect_label_errors.py --ground-truth-csv <YOUR_LABELS.csv> \
    --transcripts transcripts/wav2vec2_large.csv transcripts/hubert_large.csv transcripts/whisper_turbo.csv
```

- **Input:** your labels as `file_name,annotation`.
- **Output:** `label_error_scores.csv`, worst first. Check the rows where `flagged` is True.
- **`suspect_words` shows why a row was flagged:**
  - `+WORD` is in the annotation, but no model heard it.
  - `-WORD` is missing from the annotation: every model heard a different word there, or most models heard some word where the annotation has none, even if they disagree on which (a likely deletion). Words the models only split apart ("CLASSROOMS" vs "CLASS ROOMS") don't count.
- **Default rule (`confident_error_rate`):** the number of such words divided by the number of words in the annotation. A row is flagged at 0.15 or more, e.g. 2 suspect words in a 10-word annotation. Change it with `--threshold`. The raw count is also written, as `confident_errors`.
- **Expect some false flags:** foreign-language speech, unusual names and compound words ("LOIN CLOTH" vs "LOINCLOTH") get flagged even when the annotation is right. Use your judgement.

**Review the results by listening:**
```bash
$PY review_label_errors.py --ground-truth-csv <YOUR_LABELS.csv> --audio-dir <AUDIO_DIR> \
    --transcripts transcripts/wav2vec2_large.csv transcripts/hubert_large.csv transcripts/whisper_turbo.csv --output-html label_error_review.html
```
- **Output:** `label_error_review.html`, one card per utterance, most suspicious first. Open it in a browser.
- **Each card has:** an audio player, the annotation and the ROVER transcript with differing words highlighted, the `suspect_words`, and the scores (including each model's WER). `--transcripts` is optional and adds each model's own transcript.
- **Mark each annotation** as correct, wrong or unsure, and optionally type a correction. Keys: `j`/`k` next/prev, `p` play/pause, `r` replay, `1`/`2`/`3` verdicts.
- **Save your work with "Export verdicts CSV".** Verdicts are also kept in the browser, but that is lost if site data is cleared.
- **Keep the HTML where it was written:** it links to the audio by relative path. Add `--embed-audio` for one portable (but large) file.

## Job A2: test the audit with planted errors

Use this to see how well the audit works on a kind of audio, and which metric and threshold to use for A1. Start from annotations you know are correct, corrupt some of them on purpose, and check how many corrupted rows the audit flags.

```
correct annotations ─► make_planted_errors.py ─► planted annotations CSV ─┐
                                              └► planted-key CSV ─────────┤
audio ─► transcribe.py ×3 (same as A1) ───────────────────────────────────┴─► detect_label_errors.py --planted-key
                                                                            ├─► review_label_errors.py
                                                                            └─► draw_precision_recall_curves.py
```

**1. Plant errors** with `make_planted_errors.py` in the `DATA` directory. Write the run's settings in a parameters JSON file, then pass it with `--params`:
```bash
cd ../DATA && $PY make_planted_errors.py --params nsc_planted_parameters.json
```
`nsc_planted_parameters.json` is an example to copy:
```json
{
  "source_csv": "nsc_noisy.csv",
  "output_csv": "nscp_noisy.csv",
  "key_csv": "planted_errors_key_nscp_noisy.csv",
  "num_errors": 25,
  "num_edits": 2,
  "seed": 42,
  "error_types": ["swap", "random_words", "substitute", "delete", "insert"]
}
```
- **`source_csv`:** the correct annotations (`file_name,annotation`).
- **`output_csv`:** the annotations with errors planted. This is the ground truth for every later step.
- **`key_csv`:** the answer key (`file_name,error_type,original,corrupted`).
- **`num_errors`:** how many rows are corrupted, spread evenly over `error_types`.
- **`num_edits`:** how many words `substitute`, `delete` and `insert` change.
- **`seed`:** the same seed plants the same errors every run.
- **`error_types`:** any of the following, from blatant to subtle:

| Error type | What it does |
|---|---|
| `swap` | replaces the annotation with another utterance's annotation |
| `random_words` | replaces every word with a random word from the corpus |
| `substitute` | replaces `num_edits` words with random words |
| `delete` | removes `num_edits` words (or substitutes, if the utterance is too short) |
| `insert` | inserts `num_edits` random words |

Notes:
- **Paths** are relative to the folder you run the command from.
- **A setting the JSON leaves out** takes the value shown above, and running without `--params` uses all of those values. A misspelt setting name stops the run with an error.

**2. Transcribe** exactly as in Step 1. The audio is unchanged, so if you already have transcripts of it from A1, reuse them.

**3. Detect,** with the planted annotations as the ground truth and the key passed in:
```bash
$PY detect_label_errors.py --ground-truth-csv ../DATA/nscp_noisy.csv \
    --transcripts transcripts/wav2vec2_large.csv transcripts/hubert_large.csv transcripts/whisper_turbo.csv \
    --planted-key ../DATA/planted_errors_key_nscp_noisy.csv
```
This writes `label_error_scores.csv` as in A1, then prints how well each metric found the planted errors:
- **`P@K`:** of the K highest-scoring rows (K = number of planted errors), the fraction that are planted.
- **`thr`, `flagged`, `prec`, `recall`:** the metric's threshold, how many rows it flags, and the precision and recall of those flags.
- **One column per error type:** how many of that type were caught, e.g. `4/5`.

**4. Review** by listening, as in A1, with the planted annotations as the ground truth:
```bash
$PY review_label_errors.py --ground-truth-csv ../DATA/nscp_noisy.csv --audio-dir <AUDIO_DIR> \
    --transcripts transcripts/wav2vec2_large.csv transcripts/hubert_large.csv transcripts/whisper_turbo.csv --output-html label_error_review.html
```
The page doesn't mark which rows were planted. To check a missed one, look up its `file_name` in the key and search for it on the page.

**5. Draw precision and recall across thresholds:**
```bash
$PY draw_precision_recall_curves.py --ground-truth-csv ../DATA/nscp_noisy.csv \
    --transcripts transcripts/wav2vec2_large.csv transcripts/hubert_large.csv transcripts/whisper_turbo.csv \
    --planted-key ../DATA/planted_errors_key_nscp_noisy.csv --title "NSC noisy"
```
This scores every row the same way as `detect_label_errors.py`. Then, so you don't have to pick a threshold, it tries every threshold from 0.00 to 1.00 in steps of 0.05 for each metric (`confident_error_rate`, `rover_wer`, `rover_cer`, `weighted_wer`, `min_model_wer`, `median_model_wer`). Every metric is a rate, so at 0 every row is flagged.

Outputs (`--output-png` and `--output-csv` change the names; `--title` names the run on the chart):
- **`precision_recall_curves.png`:** one panel per metric, with the threshold on the x-axis and precision, recall and F1 (the balance of the two) as curves. A dashed line marks the default threshold, and a circle marks the threshold with the best F1. Above each panel are precision, recall and F1 at both.
- **`precision_recall_points.csv`:** every point: metric, threshold, rows flagged, planted errors caught, precision, recall, F1. Precision is blank where a threshold flags nothing.
- **A summary table** printed to the terminal: the default and the best-F1 threshold of every metric.

**Reading the chart:** a higher threshold flags fewer rows, so precision rises and recall falls.
- **High recall:** if missing an error costs more than listening to extra rows, choose a threshold where recall stays near 1.0.
- **High precision:** if reviewer time is short, choose a threshold where precision is high.
- **Using it in A1:** pass the chosen metric and threshold to `detect_label_errors.py` with `--metric` and `--threshold`.

**Treat the best threshold as approximate:** with 25 planted errors, each one is worth 0.04 recall, so the best threshold can shift a step between runs. Noisy audio moves the rate metrics' best thresholds up, because the models' own mistakes raise those rates even on correct annotations.

## Job B: annotation generation (no labels yet)

```
audio ─► transcribe.py ×3 ─► ROVER vote ─► how many contested words?
                                              0 words   ─► auto     (done; optional spot-check)
                                              1–2 words ─► review   (human picks the disputed words)
                                              3+ words  ─► transcribe (human corrects the draft)
                                                               │
                                     annotate_queue.py page ─► Export human_labels.csv
                                                               │
                                     auto labels + human_labels.csv ─► merge ─► final_labels.csv
```

**1. Build:**
```bash
$PY pseudo_label.py build --output-dir pseudo_labels \
    --transcripts transcripts/wav2vec2_large.csv transcripts/hubert_large.csv transcripts/whisper_turbo.csv \
    --min-agreement 1.0
```
A word is **contested** when its share of the model votes is below `--min-agreement`:
- **`1.0` (default, strict):** every word the 3 models don't all agree on is contested.
- **`0.6` (lenient):** a word that 2 of 3 models agree on is accepted. On NSC this cut the queue from 277 to 157 of 353 rows.
- **The cost:** an error that 2 models share now gets through, and you can't measure how often without hand labels (see below).

The tier cut-offs are still `--auto-max-contested` (default 0) and `--review-max-contested` (default 2). Rows where a model gave no text, or where a digit survived, always go to transcribe.

`build` writes `auto_labels.csv`, `review_queue.csv` and `utterances.csv` into the output folder.

**2. Build the annotation page:**
```bash
$PY annotate_queue.py --output-dir pseudo_labels --audio-dir <AUDIO_DIR>
```
This writes `pseudo_labels/annotation.html`. Open it in a browser, and keep it where it was written, since it links to the audio by relative path; `--embed-audio` makes one portable (but large) file.

**3. Annotate on the page:**
- **Each card** has an audio player and the models' draft. Every stretch the models disagree on is a clickable phrase, whose options are each model's reading ("(no word)" = say nothing there). The ROVER vote is preselected, so a correct draft is just Submit.
  - **Highlighted phrases** are contested: listen to them.
  - **Faint phrases** were accepted by `--min-agreement`: change them only if they are wrong.
- **The text box** below shows the resulting annotation. Type in it for anything the options don't cover; "reset to choices" undoes your typing.
- **Submit** (`Ctrl`+`Enter`) confirms the card and jumps to the next unsubmitted one. Other keys: `j`/`k` next/prev, `p` play/pause, `r` replay.
- **Spot-check (optional):** at the end of the queue, a button lists the auto rows. Submitting one with changes records a correction.
- **Save your work with "Export annotations CSV"**, which downloads `human_labels.csv`. Work is also kept in the browser, but that is lost if site data is cleared. "Import CSV" loads an export back, e.g. to continue in another browser.
- **Any capitalisation or punctuation is fine.** It is converted to LibriSpeech style (uppercase, no punctuation) at merge.

**4. Merge:**
```bash
$PY pseudo_label.py merge --output-dir pseudo_labels --human-labels /mnt/c/Users/<you>/Downloads/human_labels.csv
```
This writes `pseudo_labels/final_labels.csv`. If you move the export into the output folder, you can leave out `--human-labels`.
- **Order of precedence:** a page annotation beats an auto label, so spot-check corrections are applied.
- **Unfinished queue:** it stops if any queue row has no annotation. Either:
  - add `--autocomplete` to give every row nobody annotated its ROVER vote (the `label` column of `review_queue.csv`). Human annotations always win, so you can annotate all, some or none of the queue. The autocompleted rows are listed in `autocompleted.csv`, and `evaluate_pseudo_labels.py` reports them as their own group. This is as accurate as the models: on NSC, autocompleting the whole queue gave 10% WER (clean) and 15% (noisy) over all rows, against about 2% for the auto tier alone.
  - or add `--allow-incomplete` to write only the finished rows.
- **Older route:** filling in the `human_annotation` column of `review_queue.csv` by hand still works, and merge reads both.

**Before trusting this on a new kind of audio,** hand-label about 100–200 of its utterances, then rerun `build` with `--true-labels <hand_labels.csv>`. The report shows how accurate the auto labels are at your `--min-agreement`. Use it to decide how lenient you can be.

**If true labels exist, score the merged output against them.** This also works on an incomplete merge:
```bash
$PY evaluate_pseudo_labels.py --output-dir pseudo_labels --true-labels <TRUE_LABELS.csv> [--output-csv evaluation.csv]
```
- **WER by where each label came from:** auto, auto corrected by a human, or human (review / transcribe). Each group also shows the ROVER draft's WER on the same rows, so you can see how much a human changed.
- **Unlabelled rows** are counted separately, together with the WER the full set would have if they kept their draft.
- **The worst-matching labelled rows** are printed for a closer look.
- **`--output-csv`** writes one row per utterance.

## Web app

The same two jobs as a local website: each step is a form over the script's flags, shows the terminal command above, runs it, streams its log, and embeds what it wrote (review and annotation pages, PR charts, CSV previews). Start it from `asr_annotation`, with the same `$PY`:

```bash
$PY -m pip install fastapi uvicorn jinja2   # once, if missing
$PY -m uvicorn webapp.app:app --host 127.0.0.1 --port 8000
```

Then open `http://localhost:8000` (also from the Windows browser).

- **Home:** links to Job A and Job B, plus the recent runs; click one to see its command and log.
- **Job A:** choose A1 or A2 at the top. A2 adds Plant errors (optional) and the PR curves, plus the `--planted-key` fields.
- **Job B:** transcribe, build, annotation page, annotate (the page embedded), merge, then evaluate (optional).
- **Presets** fill every path for the datasets above (LibriSpeech, NSC clean / noisy, planted or real); every field stays editable and is remembered in the browser. Steps share fields, so e.g. detect's `--output-csv` is review's `--scores-csv`.
- **Paths** are typed exactly as in the terminal, relative to `asr_annotation` (or `DATA` for planted errors). The app only reads and writes inside `auditing/`, and serves it read-only at `/files/`, so the pages find their audio.
- **One job at a time.** It keeps running if you close the tab; reopening the step reconnects to its log. Logs and the run history are in `webapp/runs/`.
- **Transcribe** lists one row per transcript CSV, with its model (from the name ending, editable) and whether it exists already. Run only the missing ones, or one at a time.
- **Save to server:** opened through the web app, the annotation page has a "Save to server" button that writes `human_labels.csv` into its output folder (the previous one is kept as `human_labels.prev.csv`), so `merge` finds it without `--human-labels`.
- **Autocomplete (Annotate step):** a panel above the page shows how many queue rows you have submitted. "Autocomplete the rest and merge" saves your work, then runs `merge --autocomplete`, so the rows you did not submit get the ROVER vote. It works whether you annotated all, part or none of the queue.

## Files

| File | What it does |
|---|---|
| `transcribe.py` | Transcribes an audio folder with one model and writes a CSV |
| `detect_label_errors.py` | Jobs A1 and A2: ROVER plus scoring of existing annotations; with `--planted-key`, also measures detection (A2) |
| `review_label_errors.py` | Jobs A1 and A2: HTML page to listen to each utterance and check its annotation, worst first |
| `draw_precision_recall_curves.py` | Job A2: precision, recall and F1 of every metric across a range of thresholds |
| `pseudo_label.py` | Job B: `build` (auto labels + review queue) and `merge` (final labels) |
| `annotate_queue.py` | Job B: HTML page to annotate the queue by clicking the right words, with export for `merge` |
| `evaluate_pseudo_labels.py` | Job B: scores `final_labels.csv` (complete or not) against true labels, by label source |
| `webapp/` | The web app (FastAPI): `app.py` routes, `steps.py` the steps, fields and presets, `runner.py` the job runner |
| `../DATA/make_planted_errors.py` | Job A2: plants known errors into a correct label set and writes the answer key, with settings from a parameters JSON |
| `../DATA/nsc_planted_parameters.json` | Job A2: example parameters for `make_planted_errors.py` (noisy NSC) |
| `ground_truth_transcribe_test.csv`, `planted_errors_key.csv` | Job A2 test set: 250 LibriSpeech labels with 25 planted errors, and their answer key |

## Known limits

- **Errors shared by all models get through:** the auto labels inherit mistakes all three models make, mostly homophones (PLAN/PLANE) and the spelling of names.
- **British vs. American spelling** isn't controlled (PROGRAM/PROGRAMME), and "O" vs "OH" also varies.
- **Numbers are spelled out** in the generated labels. If a digit survives the vote, the row is sent to a human.
