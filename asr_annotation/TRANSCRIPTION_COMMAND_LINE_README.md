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

- **The model name decides where it runs:** any Hugging Face model id or local model folder runs on your GPU. A URL (`http://...`) sends the audio to a model server instead (see [Model servers](#model-servers)).
- **Use at least 3 models,** so that votes can break ties.
- **`<AUDIO_DIR>` can be local or on MinIO:** a folder such as `../DATA/nsc_test`, or an S3 prefix such as `s3://audio-datasets/nsc_test/` (see [Audio on MinIO](#audio-on-minio)).

### Audio on MinIO

Every `--audio-dir` (`transcribe.py`, `translate.py`, `review_label_errors.py`, `annotate_queue.py`, `review_translation_errors.py`) also takes `s3://<bucket>/<prefix>/`. The audio is streamed into memory, and nothing is downloaded to disk. The MinIO server and its `audio-datasets` bucket (`nsc_test/`, `nsc_noisy/`, `nscp_noisy/`) are in `../DATA/hosting` (`docker compose up -d` there).

Set the credentials once per shell (the MinIO root user from `../DATA/hosting/docker-compose.yml`). The endpoint defaults to `http://localhost:9000`:
```bash
export AWS_ACCESS_KEY_ID=minioadmin AWS_SECRET_ACCESS_KEY=change-this-password
export AWS_ENDPOINT_URL_S3=http://localhost:9000   # only if MinIO is elsewhere
```

```bash
$PY transcribe.py --model http://localhost:7001 \
    --audio-dir s3://audio-datasets/nsc_test/ --output-csv transcripts/nsc_test_wav2vec2_large.csv
```

- **Only the audio comes from MinIO.** The CSVs (annotations, transcripts, scores, labels) stay local files.
- **The same audio gives the same transcripts:** on NSC clean, every transcript from MinIO matched the local-folder run exactly.
- **Review and annotation pages** need a link the browser can play. With S3 audio they choose one with `--s3-links`:
  - `presigned` (default): signed links straight to MinIO, valid for **7 days** (the S3 maximum). The page works anywhere the browser can reach MinIO, so rebuild it after a week.
  - `proxy`: links to the web app's `/s3/...` route, which fetches the audio from MinIO. They never expire, but only play when the page is opened through the web app.
  - `--embed-audio` still works, and puts the audio inside the page (NSC: about 70 MB).

### Model servers

`./start_model_servers.sh` serves the three models above, one per port, with `model_server.py`. Each takes about a minute to load, and all three together use about 6 GB of GPU memory:

| Port | Model | Settings |
|---|---|---|
| 7001 | `facebook/wav2vec2-large-960h-lv60-self` | fp16 |
| 7002 | `facebook/hubert-large-ls960-ft` | fp16 |
| 7003 | `openai/whisper-large-v3-turbo` | fp16, `--language en`, `--chunk-length-s 30` |

```bash
HF_HUB_OFFLINE=1 PY=$PY ./start_model_servers.sh   # start (logs in model_servers/)
./start_model_servers.sh status                    # up / loading / down per port
./start_model_servers.sh stop
```

- **Use one with `--model http://localhost:<port>`.** The server applies its own settings, so `--device`, `--fp16`, `--language` and `--chunk-length-s` are ignored for it. The transcripts are identical to running the model locally with the settings above.
- **They listen on `127.0.0.1` only** and have no authentication. Set `HOST=0.0.0.0` to reach them from other machines.
- **To serve another model,** set `ASR_MODEL` (and optionally `ASR_LANGUAGE`, `ASR_CHUNK_LENGTH_S`, `ASR_FP16`, `ASR_BATCH_SIZE`) and run `$PY -m uvicorn model_server:app --port <port>`.
- **API** (the one `transcribe.py` sends): `GET /health`; `POST /predict` with an `.npz` of `audio_0, audio_1, …` (16 kHz float32) and `sampling_rate`, returning `{"predictions": [...]}`.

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

The same jobs as a local website for people who don't use the terminal: pick a job and a dataset, and it walks you through the steps. Start it from `asr_annotation`, with the same `$PY`:

```bash
$PY -m pip install fastapi uvicorn jinja2   # once, if missing
$PY -m uvicorn webapp.app:app --host 127.0.0.1 --port 8000
```

Then open `http://localhost:8000` (also from the Windows browser).

**Jobs** (Home):

| Job | Steps | Command-line equivalent |
|---|---|---|
| **Check transcripts** | Choose dataset → Transcribe → Find errors → Review | Job A1 |
| **Create transcripts** | Choose dataset → Transcribe → Prepare the annotation queue → Annotate → Finish → Check accuracy (only if the dataset has transcripts) | Job B |
| **Calibrate the checker** (Developer mode) | Choose dataset → Plant errors → Transcribe → Find errors → Precision and recall → Review | Job A2 |

- **A run** is one job on one dataset. Home lists your runs; open one to carry on where you left off. Each step shows its result in plain words (e.g. "14 of 353 transcripts flagged", with the most suspicious ones), and the Review and Annotate steps show their page full width.
- **Transcripts** (page): every set of final transcripts a Create transcripts run has made, saved each time its Finish step succeeds and **kept even if the run is deleted**. Open one to search it, filter by where each transcript came from (accepted from the models, by a person, or the models' vote), play any clip, or download the CSV. **Add to <dataset>** makes them the dataset's transcripts when it has none; **Make a dataset from these** makes a new dataset with the same audio and these transcripts when it already has some. Either way you can then run Check transcripts on them; existing transcripts are never replaced.
- **Datasets** (page): named datasets, each with exactly one audio source, shown with a badge everywhere: **Local** (a folder inside `auditing/`, chosen from a folder browser) or **MinIO** (a bucket folder, chosen by browsing the bucket). A dataset can also have its existing transcripts (a CSV, local or in the bucket) and, for calibration, an answer key. Moving a dataset's audio discards its cached transcripts.
- **Connections** (page): MinIO connections (endpoint, access key, secret, with "Test connection"; the secret stays on the server) and model servers (with a live up / not answering dot).
- **Models** (Transcribe step): add as many as you like, each a **model server** or a **local model** (wav2vec2-large, HuBERT-large, Whisper-turbo, or any Hugging Face id). At least 2; 3 or more is better, so a vote can settle disagreements. A new run starts with the models last used on that dataset (or the three servers if they are all up, else the three local models).
- **Transcripts are reused:** a model's transcript of a dataset is kept, so another run on the same dataset with the same model skips it.
- **Advanced settings** (collapsed, on Find errors, Prepare and Plant): the score and threshold, how many models must agree, how many errors to plant, in plain words.
- **Out of date:** changing a setting or the models marks the steps made from them "Out of date"; run them again to update.
- **Annotate:** your work is saved to the server when you click Save progress, Save and finish, or leave the step. Finish then combines it with the accepted clips; clips nobody annotated get the models' vote, are left out, or stop the run, as you choose.
- **Developer mode** (switch in the header): shows each step's commands, files and logs, the run's folder, the Calibrate job, answer keys, local model settings (device, fp16, language), and "transcribe again" buttons.
- **One step runs at a time** (across all runs). It keeps running if you close the tab.
- **Where things are kept:** `asr_annotation/workspace/` (git-ignored): `datasets.json`, `connections.json`, and per dataset `transcripts/` (each model's cached transcripts), `transcript_sets/` (created transcripts, `<run>.csv` + `.json`) plus one folder per run (`<job>-<date>-<time>/`, with `run.json` and everything the scripts wrote). Task logs are in `webapp/runs/`. The first start seeds the NSC and LibriSpeech datasets, a "Local MinIO" connection (keys from `AWS_*` or `../DATA/hosting/docker-compose.yml`) and the three model servers.
- **No login:** bind it to `127.0.0.1` only. It reads local data only inside `auditing/`, served read-only at `/files/`; MinIO audio for the pages goes through `/s3/c/<connection>/...` with that connection's keys.

## Files

| File | What it does |
|---|---|
| `transcribe.py` | Transcribes an audio folder (local or `s3://`) with one model (local or a server URL) and writes a CSV |
| `audio_source.py` | Lists and reads audio from a local folder or an `s3://` prefix, and makes the pages' audio links |
| `model_server.py`, `start_model_servers.sh` | Serve one model over HTTP for `transcribe.py --model http://...`; the script runs the three pipeline models on ports 7001–7003 |
| `detect_label_errors.py` | Jobs A1 and A2: ROVER plus scoring of existing annotations; with `--planted-key`, also measures detection (A2) |
| `review_label_errors.py` | Jobs A1 and A2: HTML page to listen to each utterance and check its annotation, worst first |
| `draw_precision_recall_curves.py` | Job A2: precision, recall and F1 of every metric across a range of thresholds |
| `pseudo_label.py` | Job B: `build` (auto labels + review queue) and `merge` (final labels) |
| `annotate_queue.py` | Job B: HTML page to annotate the queue by clicking the right words, with export for `merge` |
| `evaluate_pseudo_labels.py` | Job B: scores `final_labels.csv` (complete or not) against true labels, by label source |
| `webapp/` | The web app (FastAPI): `app.py` routes, `jobs.py` the jobs and steps, `store.py` datasets, connections and runs, `external.py` MinIO and model servers, `transcripts.py` created transcripts, `runner.py` the task runner, `static/` the page |
| `../DATA/make_planted_errors.py` | Job A2: plants known errors into a correct label set and writes the answer key, with settings from a parameters JSON |
| `../DATA/nsc_planted_parameters.json` | Job A2: example parameters for `make_planted_errors.py` (noisy NSC) |
| `ground_truth_transcribe_test.csv`, `planted_errors_key.csv` | Job A2 test set: 250 LibriSpeech labels with 25 planted errors, and their answer key |

## Known limits

- **Errors shared by all models get through:** the auto labels inherit mistakes all three models make, mostly homophones (PLAN/PLANE) and the spelling of names.
- **British vs. American spelling** isn't controlled (PROGRAM/PROGRAMME), and "O" vs "OH" also varies.
- **Numbers are spelled out** in the generated labels. If a digit survives the vote, the row is sent to a human.
