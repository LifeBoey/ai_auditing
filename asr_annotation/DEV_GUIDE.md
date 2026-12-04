# ASR Annotation: Developer Guide

This guide is for developers who run the ASR annotation web app and tune how it checks and creates labels. It assumes you know ASR and its metrics. It only explains how the web app works and where its settings are.

Two words are used precisely here: a **label** is the reference text for a clip (what the app checks or creates), and a **transcript** is what one model outputs for a clip.

> **Read the [User Guide](USER_GUIDE.md) first.** It walks through **Check labels**, **Create labels** and the **Labels page** step by step. This guide doesn't repeat those walkthroughs. It covers what's extra: running the app, connections, developer mode, tuning, other languages, saving labels to ClearML, calibration, and where things are stored.

---

## 1. Who this is for

Read this if you:

- start the app and connect it to data and models;
- set up label creation for audio in a new language;
- choose the models, scores and thresholds the app uses;
- calibrate the label checker on a new kind of data;
- need to find the files a run produced, or work out why a step failed.

---

## 2. Starting the app

Run the app from the `asr_annotation/` folder, in the Python environment that has the pipeline's dependencies installed:

```bash
cd asr_annotation
python -m uvicorn webapp.app:app --host <host> --port <port>
```

Then open `http://<host>:<port>` in a browser.

| Option | Typical value | Notes |
|---|---|---|
| `--host` | `127.0.0.1` | Only this machine can open the app. Use `0.0.0.0` to let other machines on the network open it. |
| `--port` | `8000` | Any free port. |

So the address is `http://localhost:8000` with the defaults, but it depends on how you start the app. Give non-technical users the exact address. The User Guide tells them to use "the address you were given".

> ⚠️ **The app has no login.** Anyone who can reach the address can see the datasets, play the audio, and start or delete runs. Only listen on `0.0.0.0` on a network you trust.

**What must be reachable:**

- the ClearML instance (API server and file storage) for any ClearML dataset you use (section 3);
- the model catalogue for the models you use (section 3);
- a CUDA GPU, if you run models locally on this machine. The app warns you when it can't find a GPU: local models still work, but very slowly.

**Things to know:**

- The app runs **one step at a time**. Other steps wait, and their button says what is running.
- A step keeps running if you close the page. Reopen the run to see its progress again.
- After updating the app's code, restart the server. If the page looks out of date, hard-refresh the browser (Ctrl + Shift + R).

---

## 3. Connections

The **Connections** page (top menu) holds two kinds of connection: where the data is (**ClearML**) and where the models are (**Model catalogues**). Secrets are stored on the server and are never sent back to the browser.

### Data connections: ClearML

In this deployment the audio datasets live in a **ClearML instance**. The app reads a ClearML dataset **in place**: it never downloads or copies the dataset. It asks ClearML for the dataset's file list, then fetches each audio file's bytes straight out of ClearML's storage (the zip chunks on the file server, or S3) when a step or a browser needs it.

**Add the connection.** On **Connections** → **ClearML**, click **+ Add ClearML connection** and fill in:

| Field | Notes |
|---|---|
| Name | Any name, shown when choosing a dataset. |
| API server | The `api_server` address from `clearml.conf`, usually port 8008. Not the web page address. |
| Access key, Secret key | From the ClearML web page: **Settings → Workspace → Create new credentials**. |
| Dataset storage in S3 / MinIO | Optional. Only needed if the instance keeps dataset files in S3 rather than on its own file server, and this machine's environment doesn't already have the S3 keys. |

Click **Test connection** before you save. It logs in and counts the dataset versions it can see. If `~/clearml.conf` exists on the machine running the app, the app starts with a connection built from it.

**Add a dataset.** On **Datasets**, click **+ Add dataset**:

1. Under **Where is the audio?**, choose **ClearML**, and pick the connection.
2. Under **Dataset version**, click **Choose…**. The list shows every finished dataset version, as *project / name version*. Type in the filter box to narrow it down.
3. Click a version. Optionally open a folder inside it. Then click **Use this dataset** (or **Use this folder**).
4. If the dataset has labels, click **Choose…** under **Existing labels** and pick the labels CSV **In the dataset** (labels saved by the app are in `labels/`, see section 6). It can also come from this machine. Leave it empty for audio without labels: such a dataset can only be used with **Create labels**.

A dataset is pinned to the **version** you chose, by its ClearML ID, so its results don't change when someone uploads a newer version. To use a newer version, add it as a new dataset. A version that builds on an earlier one (an overlay) is read whole: its own files and every file it inherits.

> Only **finished** (finalized) dataset versions are listed. A version still being uploaded can't be used.

**The audio cache.** Each audio file read from ClearML is kept in a local cache, so the next step or the next run on the same audio doesn't fetch it again. The cache has a size cap: when it's full, the files used least recently are removed. A dataset bigger than the cap still works, it is just fetched again on the next pass. Files are stored by their content hash and checked against it on every read, so a file shared by several versions is stored once and a damaged file is fetched again. Set the cache on the machine running the app, before starting it:

| Environment variable | Default | Notes |
|---|---|---|
| `CLEARML_AUDIO_CACHE_DIR` | `~/.cache/asr_annotation/clearml` | Where the cache is. |
| `CLEARML_AUDIO_CACHE_GB` | `20` | The cap, in GB. `0` turns the cache off: every read goes to ClearML. |

A dataset can also be a **local folder** on the machine running the app, inside the repository folder. You choose where a dataset's audio lives when you add it, and can't change it later: add a new dataset instead.

**Every dataset has:**

| Field | Required | Notes |
|---|---|---|
| Name | Yes | What users see in the dataset list. |
| Dataset version or audio folder | Yes | Searched recursively for audio files (`.wav`, `.flac`, `.mp3`, `.ogg`, `.m4a`). |
| Existing labels | For **Check labels** and **Calibrate** | A CSV with `file_name,annotation` columns (other columns are ignored). `file_name` is the clip's name, see below. |
| Answer key | Only for **Calibrate**, and only in developer mode | The key for labels that already have errors planted in them (section 7). |
| Notes | No | Shown under the name. |

> If you change where a dataset's audio comes from, the app clears that dataset's cached model transcripts, so later runs transcribe it again.

**Clip names.** Every CSV names a clip in its `file_name` column. A clip is named by its **file name** (`000010001.WAV`), unless two clips in the dataset share a file name, as in `train/utt_0001.wav` and `test/utt_0001.wav`. Then **every** clip in the dataset is named by its **path inside the dataset folder** (`train/utt_0001.wav`). Nested folders with unique file names, such as LibriSpeech, keep plain file names. When you choose one folder of a dataset (say `test`), paths are counted from that folder. A labels CSV may use either form wherever it is unambiguous.

### Model catalogues

In this deployment the models are served by a **model catalogue**: a gateway that lists the registered models and transcribes audio with any of them. The app sends each clip to the catalogue and names the model to use. It doesn't need to know where or how the model runs.

**Add the connection.** On **Connections** → **Model catalogues**, click **+ Add model catalogue**, give it a name and the gateway's address (for example `http://<gateway host>:8700`), and click **Test**. The test lists the speech models the catalogue has registered. Listing models never starts one.

**Use its models.** In a run's **Transcribe** step, click **+ Add model**. You see every speech model in the catalogue, with:

| Shown | Meaning |
|---|---|
| **●** green | Verified by the catalogue. |
| **●** grey | Registered, but not yet verified, or being verified. You can use it. |
| **●** red | Failed the catalogue's verification. It can't be used. |
| Tags | The catalogue's tags for the model. |
| *finetune of …* | The model is derived from another one in the catalogue. |
| Languages | The languages the catalogue says the model takes. Models that don't take the run's language are greyed out (section 6). |

A new run starts with up to three verified models that take its language, preferring models that aren't finetunes of each other. After that, the app remembers the last list used on each dataset.

> **What to expect from the catalogue**
>
> - **The first clip is slow.** The catalogue loads a model when it is first called, which can take tens of seconds, and it keeps one model on the GPU at a time. The app sends one clip first to start the model, then the rest a few at a time. Transcribe runs the models one after the other, so each model is loaded once.
> - **The app retries.** A clip that fails because the catalogue is busy, restarting or unreachable is retried a few times, with growing pauses, before the step fails.
> - **A model can change under the same name.** The catalogue gives no version or build number, so the app can't tell when a model behind a name has been rebuilt. If it has, use **Redo** for that model (developer mode) so its cached transcripts are replaced.
> - **A finetune and its base agree too easily.** If a run has both, the Transcribe step warns you: they tend to make the same mistakes, so their agreement counts for less.

> **What the app needs from a catalogue**
>
> - `GET /api/models?task=asr` lists the speech models: `id`, `display_name`, `tags`, `parent_id`, and `capabilities.status` and `capabilities.languages`.
> - `POST /v1/audio/transcriptions` (the OpenAI form) transcribes one clip: a multipart upload with `file` (the app sends 16 kHz WAV), `model`, and `language` when the run has one. It returns `{"text": "..."}`.
>
> If a model refuses the `language` field, the app sends the clip again without it.

**A stand-in catalogue for development.** `start_mock_gateway.sh` (in `asr_annotation/`) starts a small catalogue on this machine at `http://localhost:8700`, serving three English-capable Hugging Face models (wav2vec2, HuBERT and Whisper) on the local GPU, and behaving like the real one: models start on their first clip, and one is loaded at a time. Run `./start_mock_gateway.sh start`, `status` or `stop`. The app's default catalogue connection points to it.

### Local models

In developer mode, a run can also load a model on this machine's GPU instead of using the catalogue: **+ Add model** → **Local model**. Pick a listed model, or choose **Other** and enter any Hugging Face CTC or Whisper model id. The **Transcribe** step then also shows **Local model settings**: device and half precision.

---

## 4. Developer mode

Turn on the **Developer** switch at the top right. It's remembered in that browser. Developer mode adds:

| Where | What you get |
|---|---|
| Home | The **Calibrate the checker** job (section 7). |
| Run header | The run's folder on disk. |
| Every step with a task | A **Developer** panel with the exact commands the step will run, the files it writes (with links once they exist), and the log, live while it runs and saved afterwards. |
| Transcribe | **Redo** for each model, **Transcribe again with every model**, local models, **Local model settings**, and **Comparing transcripts** (the text normaliser, section 6). |
| Prepare | The spot check's minimum and maximum number of clips. |
| Datasets | The **Answer key** field. |

The step pages and their results are the same in both modes. Developer mode only shows more.

---

## 5. Fine tuning the checker

The checker is the **Find errors** step of **Check labels** (and of **Calibrate**). It does three things:

1. It combines the models' transcripts into one by **ROVER** (word-level majority vote over aligned words).
2. It scores each label against them.
3. It flags the labels whose score is at or above the threshold.

All text is normalised before comparison. For English that is Whisper's English normaliser, so "Mr." vs "MISTER" or "1990" vs "NINETEEN NINETY" don't count as errors. For other languages it is language-neutral (section 6).

### Choosing the models

- **At least two** models are required. **Three or more** lets ROVER break ties, and is strongly recommended.
- Use models with **different architectures or training data**. Their errors are less correlated, so their agreement means more.
- A model weak on your domain (accent, noise, vocabulary) adds noise to every score. Calibrate (section 7) with and without it.
- The model list is per run, but the app remembers the last list used on each dataset and fills it in for the next run on that dataset.

### Choosing the score

In **Find errors** → **Advanced settings** → **How to score a label**:

| Option on screen | Score | What it measures |
|---|---|---|
| Words the models agree are wrong (recommended) | `confident_error_rate` | `max(unsupported, missing) / label words`. *Unsupported* words are label words no model produced. *Missing* words are words every model produced that the label changed, or where most models heard a word the label omits. Only words the models agree on count, so audio the models struggle with isn't blamed on the label. |
| Word difference from the models' combined transcript | `rover_wer` | WER of the label against the ROVER transcript. |
| Character difference from the models' combined transcript | `rover_cer` | CER against the ROVER transcript. |
| Word difference, weighted by how much the models agree | `weighted_wer` | Like `rover_wer`, but each disagreement is weighted by the vote share of that word (unanimous = 1.0, 3 of 5 = 0.6). |
| Word difference from the closest model | `min_model_wer` | WER against the single closest model. If the label is right, usually at least one good model matches it. |
| Word difference from the typical model | `median_model_wer` | Median WER across models. |

### Choosing the threshold

**Flag a label when its score is at least** sets the threshold. Leave it empty for the default:

- `0.15` for `confident_error_rate`, which is about 2 wrong words in a 13-word label;
- `0.25` for every other score.

Lower the threshold to catch more errors at the cost of more false flags, and raise it to flag less. Don't guess: calibrate (section 7) and take the threshold from the curves.

Changing the score or threshold marks **Find errors** (and anything after it) **Out of date**. Run it again. The models' transcripts are reused, so this takes seconds.

### Reading the results

The **Why** column in **Most suspicious** shows the evidence. Red words are unsupported: they're in the label, but no model heard them. Amber words are missing: they were heard by the models, but aren't in the label. The review page shows each label next to every model's transcript, each model's WER, and all the scores, so you can see why a clip was flagged.

---

## 6. Fine tuning label creation

**Create labels** puts each clip into a tier by its number of **contested words**: ROVER words whose share of the model votes is below the agreement level.

| Tier | Default rule | What happens |
|---|---|---|
| **Accepted automatically** | 0 contested words | The ROVER output becomes the label. No person sees it. |
| **Quick review** | 1–2 contested words | A person picks between the models' options for the contested words only. |
| **Type it out** | 3 or more contested words, or a model returned no text, or a digit was left in the output | A person types the label, starting from the ROVER draft. |

Agreement is judged on normalised text, so formatting differences between models don't count as disagreements. The label text itself comes from a separate vote over uppercase, punctuation-free text, apostrophes kept. Digits send a clip to **Type it out** because labels spell numbers out, and how to say a number is for a person to decide.

### Settings

In **Prepare the annotation queue** → **Advanced settings**:

| Setting on screen | Default | Effect |
|---|---|---|
| **Accept a word when** | Every model agrees (strict) | *Most models agree (lenient)* counts a word as agreed when at least 60% of the models voted for it. Fewer clips go to a person, but an error that two models share gets through. |
| **Accept a clip without a person when its disputed words are at most** | 0 | Raise it to accept clips with a few contested words automatically. Each step up trades annotation effort for label accuracy. |
| **Pick-the-word review when disputed words are at most** | 2 | Clips above this go to **Type it out**. |

| **Spot-check this percentage of the accepted clips** | 5 | See **The spot check** below. 0 turns it off. In developer mode you can also set the minimum (20) and maximum (100) number of clips. |

In **Finish**, **Clips nobody annotated** decides whether unannotated queue clips get the models' vote, are left out, or block the finish. Spot-check clips nobody checked keep their accepted label whatever you choose.

### The spot check

Audio that arrives without labels gives you nothing to measure the accepted labels against. The spot check fills that gap. **Prepare** picks a random sample of the **Accepted automatically** clips (5% of them by default, at least 20 and at most 100) and puts them in the annotation queue as well, spread evenly through it, so a sample gets checked wherever the annotator stops. On the annotation page they are marked **spot check**.

The annotator corrects a spot-check clip if it's wrong and submits it either way. **Finish** then reports how many were checked and corrected, and the accepted labels' WER on them. A correction replaces the accepted label in the final set. Read the result as an estimate for the whole **Accepted automatically** tier: if it's too high, tighten the settings above and **Prepare** again.

With a few dozen clips the estimate is rough: no errors in 20 clips is consistent with an error rate of several percent. Raise the percentage, or the minimum in developer mode, when you need a firmer number, for example on the first run in a new language.

### Checking the trade-off

The defaults were chosen on clean read English (LibriSpeech dev-clean), where the auto tier came out at about 0.4% WER. On new data, the spot check gives you a running estimate. For a firmer one, when you can label a sample yourself:

1. Hand-label a sample of 100–200 clips. Add it as a dataset with those labels.
2. Run **Create labels** on it. The run ignores the existing labels until **Check accuracy**.
3. Annotate the queue, or leave it unannotated and fill with the models' vote, then **Finish**.
4. Run **Check accuracy**. It reports WER for each tier, plus the WER the models' vote alone would have had on the same clips.

If the **Accepted automatically** WER is too high, tighten **Accept a word when** or lower **Accept a clip without a person…**. If the queue is too large and the human tiers barely improve on the models' draft, loosen them. Changing these settings marks **Prepare** and everything after it **Out of date**. Saved annotations are kept, but the queue can change.

### Other languages

The **Transcribe** step has a **Language of the audio** setting, shown to everyone. The default is English. Choose another language from the list, type any language code under **Another language**, or choose **Detect automatically**. A run has one language. Speech that mixes languages is best given its main one; expect more of it to end up in the queue.

The language changes four things:

| What | English | Other languages |
|---|---|---|
| Models | Every model is asked for English. | Each model is asked for the language. A catalogue model that lists its languages and doesn't list this one is greyed out in **+ Add model**, and a run with such a model won't transcribe until it's removed. A model that lists no languages is assumed to take any. |
| Comparing | Whisper's English normaliser. | A language-neutral normaliser: Unicode clean-up, lowercase, no punctuation, accents and vowel signs kept. Number words and digits aren't reconciled, so "6" against "six" is a disagreement. |
| Units | Words. | Words, except Chinese, Japanese, Thai, Lao, Khmer and Myanmar, which don't put spaces between words: they are compared, voted on and scored **character by character**. For them, every "word" in the scores and settings is a character, and WER is in effect CER. |
| Label text | Uppercase A–Z, digits and apostrophes, no punctuation. | The same style in the language's own script: uppercase where the script has case, no punctuation. Characters of the scripts above are written without spaces between them. |

With **Detect automatically**, each model decides the language, and the comparison is language-neutral even if the audio is English. Choose the language when you know it.

Changing the language marks the models' transcripts as not made for this run (they are cached per language), and everything after **Transcribe** out of date.

> **The thresholds were tuned on English.** Nothing in the method is English-specific, but how many disputed words a clip may have and still be accepted was only checked on English. The first time you create labels in a language, keep the strict settings and check the spot-check result before you loosen anything.

### Saving labels to ClearML

For a ClearML dataset, **Create labels** has a **Save to ClearML** step after **Finish**. It adds the final labels to the dataset as a **new version**:

- The new version builds on the version the run used, so it has every file of that version, unchanged, plus the labels file. Nothing is removed.
- It gets the next patch number after the dataset's highest version (1.0.1 → 1.0.2), the tags `auto` and `asr-annotation`, and the message you enter as its description.
- The labels go to `labels/asr_annotation.csv`, or `labels/<folder>/asr_annotation.csv` if the run used one folder of the dataset (then `file_name` is counted from that folder).
- The labels CSV has the columns `file_name`, `annotation`, `source` and `language`. `source` is `auto` (the models agreed), `person` (annotated by a person, or an accepted label a person corrected) or `vote` (a queue clip nobody annotated, filled with the models' vote).

Saving happens only when you click **Save to ClearML**. If you **Finish** again later, the step is marked **Out of date**; saving again adds another version on top of the one this run saved, with the labels file replaced.

If someone added a newer version of the dataset after the run started, the step stops and tells you, because the new version would build on the older one and leave out the newer one's changes. Under **If the dataset has a newer version than this run's**, you can choose to save anyway.

To check the saved labels later, add the new version as a dataset with its labels file as **Existing labels**, and run **Check labels** on it.

---

## 7. Calibrate

**Calibrate the checker** (developer mode only) measures how well **Find errors** catches errors on *your* data. It does this by corrupting known-good labels on purpose and counting how many the checker finds.

It needs a dataset whose labels you trust. Its steps are: **Choose dataset**, **Plant errors**, **Transcribe**, **Find errors**, **Precision and recall**, **Review**.

### Plant errors

Under **Error settings**:

| Setting | Default | Notes |
|---|---|---|
| Labels to corrupt | 25 | How many labels get errors. |
| Words changed per corrupted label | 2 | Used by the replace, remove and insert error kinds. |
| Random seed | 42 | The same seed plants the same errors, so runs are comparable. |
| Kinds of error | all | **Swap** in another clip's label; **Replace every word**; **Replace a few words**; **Remove a few words**; **Insert a few words**. |

The step keeps an **answer key** and shows a sample of each change before and after.

If the dataset already has an **answer key** (labels with errors planted earlier), choose **Use the dataset's answer key** instead of planting new errors.

### Reading the results

- **Find errors** now also shows **planted errors caught (X / Y)**, which is recall, and the share **of flags that are planted errors**, which is precision.
- **Precision and recall** tries every threshold for every score. It draws the curves, and lists the **best threshold for each score** by F1, with its precision and recall.
- **Review** lets you look at what was flagged.

> Precision here is a lower bound. A flag that isn't a planted error may be a real error that was already in the "clean" labels. Review the top false positives before you conclude that a score is noisy.

### Choosing a threshold from it

1. Pick the score and threshold that fit your goal. Use the best F1 by default. If missing an error costs more than reviewing a clip, choose a lower threshold with higher recall.
2. Set them in **Check labels** → **Find errors** → **Advanced settings**. Settings are per run, so set them in each new **Check labels** run.
3. Planted errors are cleaner than real ones. If you can, repeat with several seeds and error kinds, and prefer a threshold that holds up across them.

---

## 8. Advanced settings reference

All settings are per run, and are saved as soon as you change them. Changing one marks the step that uses it, and every step after it, **Out of date**. The Save to ClearML settings don't mark anything out of date.

| Step | Setting | Default | Developer mode only |
|---|---|---|---|
| Plant errors | Errors to check against | Plant new errors (or the dataset's answer key, if it has one) | Calibrate only |
| Plant errors | Labels to corrupt | 25 | Calibrate only |
| Plant errors | Words changed per corrupted label | 2 | Calibrate only |
| Plant errors | Random seed | 42 | Calibrate only |
| Plant errors | Kinds of error | all five | Calibrate only |
| Transcribe | Language of the audio | English | |
| Transcribe | Text normaliser | By language | Yes |
| Transcribe | Device for local models | `cuda` | Yes |
| Transcribe | Half precision for local models | on | Yes |
| Find errors | How to score a label | Words the models agree are wrong | |
| Find errors | Flag a label when its score is at least | empty (0.15, or 0.25 for other scores) | |
| Prepare | Accept a word when | Every model agrees (strict) | |
| Prepare | Accept a clip without a person when its disputed words are at most | 0 | |
| Prepare | Pick-the-word review when disputed words are at most | 2 | |
| Prepare | Spot-check this percentage of the accepted clips | 5 | |
| Prepare | Spot checks: at least / at most | 20 / 100 | Yes |
| Finish | Clips nobody annotated | Use the models' vote | |
| Save to ClearML | Message for the new version | empty (names the run) | |
| Save to ClearML | If the dataset has a newer version than this run's | Stop and tell me | |

---

## 9. Where things are saved

Everything the app keeps is under `asr_annotation/workspace/`:

```
workspace/
  datasets.json                 the datasets
  connections.json              the connections, secrets included
  <dataset>/
    models.json                 the last model list used on this dataset
    transcripts/                each model's transcript of the dataset, shared by every run
      <model>.csv               file_name,annotation
      <model>.json              what made it (model, language)
    transcript_sets/            the sets shown on the Labels page
      <run>.csv                 the final labels
      <run>.json                counts, models, settings, WER
    <job>-<date>-<time>/        one run
      run.json                  models, settings, and each step's last task
      labels.csv                the labels under check (clean_labels.csv for Calibrate)
      queue/                    Create labels: the annotation queue and its results
        build.json              the language and settings Prepare used
        utterances.csv          every clip, its tier, and whether it is a spot check
        human_labels.csv        the saved annotations
        final_labels.csv        file_name,annotation,source,language
        spot_check.csv          the checked spot-check clips: accepted and checked labels
      saved.json                Save to ClearML: the version it saved
      …                         everything else the steps write: scores.csv, review.html, …
```

> `connections.json` holds credentials in plain text. Keep it out of version control. `workspace/` is git-ignored.

### Transcript caching

Transcribing is by far the slowest step, so each model's transcript of a dataset is made **once** and reused by every run on that dataset. A transcript is identified by the dataset, the model and the language:

- by the catalogue and the model's name for a catalogue model;
- by the Hugging Face id for a local model.

So:

- Adding a model to a run transcribes only that model.
- A run in another language transcribes again; switching back reuses the earlier transcripts.
- If a catalogue model is rebuilt under the same name, or you want to re-transcribe for another reason, use **Redo** (one model) or **Transcribe again with every model** in developer mode.
- Changing a dataset's audio folder or labels clears its cached transcripts.

### "Out of date"

Each step records what it was made from:

| Step | Depends on |
|---|---|
| Find errors, Precision and recall | Transcribe, Plant errors |
| Prepare | Transcribe |
| Finish | Prepare, Annotate |
| Check accuracy, Save to ClearML | Finish |

When a step runs again, or its settings change, every step that depends on it, directly or indirectly, is marked **Out of date** until it runs again. **Transcribe** is never out of date, because its output depends only on the audio and the model. Saving new annotations marks **Finish** out of date.

### Review verdicts and annotations

- **Review verdicts** are kept in the reviewer's browser until they click **Export verdicts CSV**. The server never sees them.
- **Annotations** are kept in the browser *and* written to the run folder as `human_labels.csv` on **Save progress**, **Save and finish**, or leaving the step. If the page has fewer annotations than the server (for example, after working in another browser), the app asks before replacing them and keeps a backup.

### Labels sets

**Finish** saves its result to `transcript_sets/`, and **Check accuracy** adds the WER. Deleting a run keeps its set. A set can't be deleted while a dataset uses it as its labels. These sets are local to the machine running the app; **Save to ClearML** is how labels reach the dataset itself.

---

## 10. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| A step shows **Failed** | The step's command exited with an error. | Open the **Developer** panel and read the end of the log. The command is shown above it, so you can run it yourself in a terminal to debug. |
| Local model fails on import with a Keras / TensorFlow error | `transformers` picked up an incompatible TensorFlow. | The pipeline sets `USE_TF=0` itself. If you see this, check that you started the app from `asr_annotation/` with the right environment. |
| A model has a red dot | The catalogue can't be reached, the model is no longer registered, it failed verification, or it doesn't take the run's language. | Hover over the dot for the reason. Click **Test** on the catalogue's connection for the error, and check the address and the network. |
| The first clip of a model takes long, or Transcribe pauses between models | The catalogue is loading the model (a cold start). | Wait. If the catalogue is restarting, the app retries before failing. |
| Transcribe won't start: a model "doesn't take" the language | The catalogue lists the model's languages, and the run's language isn't one. | Remove the model, or change the language. |
| Save to ClearML stops: "There is a newer version" | Someone added a version of the dataset after this run's. | Choose to save anyway under **If the dataset has a newer version…**, or run **Create labels** on the newest version. |
| Transcribe is very slow with local models | No GPU, or the wrong device. | Check **Device for local models**, and the warning at the top of the step. Prefer catalogue models on machines without a GPU. |
| Dataset can't be added, or a run won't start | The audio folder is empty or unreachable, or the labels CSV has the wrong columns. | The error message names the problem. Use **Test connection** for ClearML data. Labels need `file_name,annotation`. |
| Labels don't match the audio | `file_name` in the CSV doesn't match the clip names. | Use the clip names from section 3: the file name with its extension or, if file names repeat in the dataset, the path inside the dataset folder. |
| Audio won't play on the review or annotation page | The app can't reach the audio. | For ClearML data, check the connection still tests OK and the file storage is reachable from the machine running the app. For local data, the folder must be inside the repository. |
| The UI doesn't show a change, or shows something stale | The browser cached the old page. | Hard-refresh (Ctrl + Shift + R). Restart the server after code changes. |
| Every button says another step is running | One step runs at a time. | Wait, or open the running step from the **Running** marker and click **Stop**. |
| A step that was running shows **Not started** (or its old result) after a server restart | Stopping the server interrupts the running step; it isn't resumed. | Run the step again. Finished model transcripts are kept, so Transcribe only redoes the models that hadn't finished. |
