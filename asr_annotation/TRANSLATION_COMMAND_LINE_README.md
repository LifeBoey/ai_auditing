# Speech-translation annotation audit

Find wrong **reference translations**: English translations of foreign-language speech. It uses an ensemble of speech-translation models.

- **A1:** audit your real references.
- **A2:** test the audit itself: plant known errors into correct references and measure how many get caught, and at which threshold.

The models only ever hear the **audio**. The source-language text is never translated. It only appears on the review page, as context.

**How it differs from the ASR audit:** a sentence has many correct translations ("She's crying" / "She is crying"), so the models can't vote word by word the way ROVER does. Instead, each reference is compared with every model's translation using sentence-level similarity (chrF, BLEU, TER from `sacrebleu`). A reference is suspicious when it is far from translations that the models agree on.

## One-time setup

Run everything in WSL, from `asr_annotation`, with the same environment as the ASR audit (it has CUDA torch, transformers and sacrebleu):

```bash
PY=~/aiverify/khaslana/bin/python
```

**Downloading models behind the corporate proxy:** Python doesn't trust the proxy's certificate by default, so point it at the system certificates when a model must be downloaded:
```bash
export REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt
```
After that, `HF_HUB_OFFLINE=1` uses the cached models without going online.

## Data

- **`../DATA/translation_ground_truth.csv`:** 350 rows, 50 each of Arabic, German, Spanish, French, Italian, Portuguese and Russian. The columns used are `file_name`, `language`, `language_code`, `source_text` and `english_reference`.
- **`../DATA/translation_test/`:** the audio. It also holds 50 Japanese clips that have no reference. `--languages-csv` skips them.

## Step 1 (A1 and A2): translate with each model

Run this once per model. Each run writes `file_name,language,translation` for every file listed in `--languages-csv`.

```bash
$PY translate.py --model openai/whisper-large-v3 --audio-dir ../DATA/translation_test \
    --languages-csv ../DATA/translation_ground_truth.csv \
    --output-csv translations/whisper_large_v3.csv --device cuda --fp16

$PY translate.py --model facebook/seamless-m4t-v2-large --audio-dir ../DATA/translation_test \
    --languages-csv ../DATA/translation_ground_truth.csv \
    --output-csv translations/seamless_m4t_v2_large.csv --device cuda --fp16

$PY translate.py --model facebook/hf-seamless-m4t-medium --audio-dir ../DATA/translation_test \
    --languages-csv ../DATA/translation_ground_truth.csv \
    --output-csv translations/seamless_m4t_medium.csv --device cuda --fp16
```

- **The model name decides how it runs:**
  - a Whisper model (`openai/whisper-*`) translates with `task="translate"`, and is told the spoken language from `language_code`.
  - a name containing `seamless` runs SeamlessM4T (v1 or v2) speech-to-text into English. It detects the spoken language itself.
  - a URL (`http://...`) sends the audio to a model server with the same API as `transcribe.py` (e.g. `asr_testing/app_seamless.py`).
- **`--audio-dir` can also be an S3 / MinIO prefix** (`s3://<bucket>/<prefix>/`), for `translate.py` and `review_translation_errors.py` alike. Credentials, endpoint and the review page's `--s3-links` are explained in "Audio on MinIO" in `TRANSCRIPTION_COMMAND_LINE_README.md`. The translation audio isn't uploaded to MinIO yet.
- **Don't use `whisper-large-v3-turbo`:** it was trained without translation data and mostly transcribes instead.
- **`--languages-csv`** also limits the run to the files it lists. Without it, every audio file is translated and Whisper guesses the language.
- **`--num-beams`** (default 5) is the beam search width. On a 16 GB GPU each model takes a few minutes for the 350 clips.
- **Use at least 3 models.** `chrf_relative`, `content_error_rate`'s missing words and the consensus translation all depend on the models agreeing with each other.

## Job A1: annotation audit

```
audio ─► translate.py ×3 ─► model translations ─┐
                                                ├─► compare sentence by sentence ─► ranked, flagged rows
your references CSV ────────────────────────────┘
```

```bash
$PY detect_translation_errors.py --ground-truth-csv <YOUR_REFERENCES.csv> \
    --translations translations/whisper_large_v3.csv translations/seamless_m4t_v2_large.csv translations/seamless_m4t_medium.csv \
    --output-csv label_error_scores/translation_scores.csv
```

- **Input:** your references, as a CSV with `file_name`, `language`, `source_text` and the reference column (`english_reference`; change it with `--reference-column`).
- **Output:** `translation_scores.csv`, worst first. Check the rows where `flagged` is True.
- **Every method scores so that higher = more suspicious:**

| Method | What it measures |
|---|---|
| `chrf_mean` | 1 − mean chrF of the reference vs each model (chrF is character n-gram overlap, so it tolerates small wording changes) |
| `chrf_best` | 1 − chrF vs the closest model: a correct reference is usually close to at least one model |
| `chrf_relative` | how much further the reference is from the models than the models are from each other. Audio the models disagree on isn't blamed on the reference |
| `bleu_multi` | 1 − sentence BLEU, with every model's translation as one of several references |
| `ter_min` | TER (word edits / words) vs the closest model |
| `content_error_rate` | `max(unsupported, missing)` / content words in the reference. **Unsupported:** reference words that no model used. **Missing:** words every model used that the reference lacks. Function words are skipped, words are lightly stemmed, and every negation ("not", "never", "don't") counts as "not" |
| `content_relative` | unsupported + missing words (a count), minus how many unsupported words each model has against the other models. It only counts word-choice differences beyond the models' own. The best single method on the test set |
| `length_deviation` | `|log(reference length / median model length)|`, in characters |
| `rank_mean` (default) | ensemble: mean percentile rank over the methods in `--ensemble-of` (0 = least, 1 = most suspicious) |
| `rrf` | ensemble: reciprocal rank fusion, which rewards rows near the top for several methods. 1 = ranked first by all |
| `vote` | ensemble: fraction of the methods that flag the row at their own default threshold |

- **`suspect_words` shows why a row was flagged:** `+word` is in the reference but no model used it. `-word` was used by every model but is missing from the reference. `+not` / `-not` points to an added or dropped negation.
- **`consensus_translation`** is the model translation closest to the other models' translations (the medoid).
- **Choose the method and threshold** with `--method` and `--threshold`. The defaults are in `DEFAULT_THRESHOLDS`, calibrated on the A2 test set below.
- **`--ensemble-of`** chooses which single methods the ensembles combine. The default is `chrf_relative bleu_multi ter_min content_error_rate content_relative`: one each of the sentence-level chrF, BLEU and TER, plus both word-level methods. Adding the near-duplicates `chrf_mean`/`chrf_best` or `length_deviation` lowered AP.
- **`--per-language`** ranks within each language for the ensembles, so a language the models translate badly doesn't fill the top of the list. On the test set it lowered AP (0.58 vs 0.63), because the planted errors are spread evenly over the languages. Try it if one language dominates your flags. The `agreement` column of the A2 report shows how hard each language is for the models.
- **Expect some false flags:** free or idiomatic translations, names the models misspell, and audio the models mishear all score as suspicious even when the reference is right. Judge the meaning.

**Review the results by listening:**
```bash
$PY review_translation_errors.py --scores-csv label_error_scores/translation_scores.csv \
    --audio-dir ../DATA/translation_test \
    --translations translations/whisper_large_v3.csv translations/seamless_m4t_v2_large.csv translations/seamless_m4t_medium.csv \
    --output-html HTMLS_for_label_error_review/translation_review.html
```
- **Output:** one card per utterance, most suspicious first. Open it in a browser.
- **Each card has:** an audio player and the source-language text. Below them are the reference and the consensus translation, with the words they differ on highlighted. Then come the suspect words, every method's score, and the chrF of the reference against each model. "Each model's translation" expands every model's own output (`--translations` is optional).
- **Filter by language, sort by any method,** or search.
- **Mark each reference** as correct, wrong or unsure, and optionally type a correction ("Use consensus ↓" copies the consensus translation in). Keys: `j`/`k` next/prev, `p` play/pause, `r` replay, `1`/`2`/`3` verdicts.
- **Save your work with "Export verdicts CSV".** Verdicts are also kept in the browser, but that is lost if site data is cleared.
- **Pass `--method`** if you flagged with a method other than `rank_mean`. It becomes the page's default sort, and its row is highlighted.
- **Keep the HTML where it was written:** it links to the audio by relative path. Add `--embed-audio` for one portable (but large) file.

## Job A2: test the audit with planted errors

```
correct references ─► make_planted_translation_errors.py ─► planted CSV ─┐
                                                         └► key CSV ─────┤
audio ─► translate.py ×3 (same as A1) ───────────────────────────────────┴─► detect_translation_errors.py --planted-key
                                                                          ├─► review_translation_errors.py
                                                                          └─► draw_translation_precision_recall.py
```

**1. Plant errors**, in the `DATA` directory:
```bash
cd ../DATA && $PY make_planted_translation_errors.py --params translation_planted_parameters.json && cd ../asr_annotation
```
`translation_planted_parameters.json`:
```json
{
  "source_csv": "translation_ground_truth.csv",
  "output_csv": "translation_planted.csv",
  "key_csv": "planted_errors_key_translation.csv",
  "reference_column": "english_reference",
  "num_errors": 45,
  "num_edits": 2,
  "seed": 42,
  "error_types": ["swap", "random_words", "untranslated", "truncate", "substitute",
                  "delete", "insert", "negate", "entity"]
}
```
- **`output_csv`:** the ground truth with errors planted. It has all the source columns, and only the reference column changed.
- **`key_csv`:** the answer key (`file_name,language,error_type,original,corrupted`).
- **`num_errors`:** how many rows are corrupted. They are spread evenly over the languages, and the error types evenly over the rows (45 = 5 of each type, 6–7 per language).
- **`num_edits`:** how many words `substitute`, `delete` and `insert` change.
- **`seed`:** the same seed plants the same errors every run.
- **`error_types`:** any of the following, from blatant to subtle:

| Error type | What it does |
|---|---|
| `swap` | replaces the reference with another utterance's reference in the same language |
| `random_words` | replaces every word with a random word from the corpus |
| `untranslated` | replaces the reference with the source-language text |
| `truncate` | keeps only the first half of the words |
| `substitute` | replaces `num_edits` words with random corpus words |
| `delete` | removes `num_edits` words |
| `insert` | inserts `num_edits` random corpus words |
| `negate` | removes a negation ("don't" → "do", "never" → "always") or adds one after the first auxiliary verb ("is" → "is not") |
| `entity` | changes one number, name or pronoun ("he" → "she", "seven" → "six", "Clarke" → "Caxton") |

A type is only planted in rows it applies to (e.g. `negate` needs a negation or an auxiliary verb). The key therefore always names the error that was actually made. A setting the JSON leaves out takes the value above, and a misspelt setting stops the run with an error.

**2. Translate** as in Step 1. The audio is unchanged, so translations from A1 can be reused.

**3. Detect,** with the planted references as the ground truth and the key passed in:
```bash
$PY detect_translation_errors.py --ground-truth-csv ../DATA/translation_planted.csv \
    --translations translations/whisper_large_v3.csv translations/seamless_m4t_v2_large.csv translations/seamless_m4t_medium.csv \
    --planted-key ../DATA/planted_errors_key_translation.csv \
    --output-csv label_error_scores/translation_scores_planted.csv
```
This writes the scores as in A1, then prints:
- **For every method:**
  - `P@K`: precision of the K highest-scoring rows, where K = number of planted errors.
  - `AP`: average precision of the whole ranking.
  - `thr`, `flagged`, `prec`, `recall`: the threshold, how many rows it flags, and the precision and recall of those flags.
  - one column per error type: how many of that type are caught.
- **Per language, for `--method`:** planted, flagged, caught, precision, recall, and the models' mutual agreement.

**4. Review** as in A1, with the planted scores CSV. The page doesn't mark which rows were planted. To check a missed one, look up its `file_name` in the key and search for it on the page.

**5. Draw precision and recall:**
```bash
$PY draw_translation_precision_recall.py --ground-truth-csv ../DATA/translation_planted.csv \
    --translations translations/whisper_large_v3.csv translations/seamless_m4t_v2_large.csv translations/seamless_m4t_medium.csv \
    --planted-key ../DATA/planted_errors_key_translation.csv \
    --output-prefix precision_recall_curves/translation_planted --title "Translation, planted"
```
This scores every row the same way as `detect_translation_errors.py`. The methods aren't on a common scale, so it writes:
- **`<prefix>_pr.png`:** one panel per method, ordered by AP. Each shows the method's precision–recall curve over the whole ranking, with the other methods in grey behind it and a circle at the default threshold. No threshold is needed to compare methods here.
- **`<prefix>_thresholds.png`:** one panel per method. Each plots precision, recall and F1 against that method's threshold, over its own range. A dashed line marks the default threshold and a circle marks the best-F1 threshold.
- **`<prefix>_error_types.png`:** how many of each error type land in each method's top K. This shows which methods catch the subtle errors (`negate`, `entity`).
- **`<prefix>_points.csv`** (every threshold point) and **`<prefix>_summary.csv`** (per method: AP, P@K, default and best-F1 threshold, recall@K per error type). These are the same numbers in table form.
- **a summary table** printed to the terminal.

**Reading the charts:**
- **High recall:** if missing an error costs more than reviewing extra rows, choose a threshold where recall stays near 1.0.
- **High precision:** if reviewer time is short, choose a threshold where precision is high.
- **Using it in A1:** pass the chosen method and threshold to `detect_translation_errors.py` with `--method` and `--threshold`.

**Treat the best threshold as approximate:** with 45 planted errors, each one is worth about 0.02 recall.

## Results on the planted test set

The 350 references, with 45 errors planted by `translation_planted_parameters.json` (seed 42), checked against the three models above. The default thresholds are these runs' best-F1 thresholds, rounded.

| Method | AP | P@K | Default threshold | Flagged | Precision | Recall |
|---|---|---|---|---|---|---|
| `rank_mean` (default) | 0.63 | 0.53 | 0.85 | 31 | 0.74 | 0.51 |
| `rrf` | 0.62 | 0.56 | 0.55 | 39 | 0.62 | 0.53 |
| `vote` | 0.59 | 0.58 | 0.6 | 41 | 0.61 | 0.56 |
| `content_relative` | 0.57 | 0.53 | 4 | 39 | 0.59 | 0.51 |
| `bleu_multi` | 0.52 | 0.53 | 0.85 | 48 | 0.50 | 0.53 |
| `chrf_relative` | 0.47 | 0.49 | 0.3 | 38 | 0.55 | 0.47 |
| `ter_min` | 0.47 | 0.44 | 0.6 | 60 | 0.40 | 0.53 |
| `content_error_rate` | 0.46 | 0.58 | 0.6 | 47 | 0.55 | 0.58 |
| `chrf_best` | 0.45 | 0.51 | 0.55 | 54 | 0.48 | 0.58 |
| `chrf_mean` | 0.40 | 0.47 | 0.6 | 62 | 0.42 | 0.58 |
| `length_deviation` | 0.40 | 0.38 | 0.3 | 40 | 0.42 | 0.38 |

- **Blatant errors are caught; subtle ones mostly aren't.** `swap`, `random_words`, `untranslated` and `truncate` land in the ensembles' top 45 nearly every time (19 of 20). `delete`, `insert`, `substitute`, `negate` and `entity` mostly don't (5 of 25 for `rank_mean`). The models disagree with each other by about 30% chrF on a typical sentence, so a two-word change, or a he→she, falls inside the normal variation.
- **For more recall,** lower the threshold: `rank_mean ≥ 0.7` flags 81 rows for 0.69 recall, and `≥ 0.55` flags 149 for 0.82.
- **Per language,** Arabic is hardest. Whisper often mistranslates it (e.g. "Do you have a pen?" → "Hello, everyone."), so the models agree least there (agreement 0.65) and fewer of its planted errors are caught.
- **On the original, unplanted references** (A1), `rank_mean ≥ 0.85` flags 28 rows. The top ones are correct but free translations ("Stay out." vs "do not interfere") or model mistakes ("I bought a watch." vs "stretch it out"). Expect most A1 flags to need only a quick listen.

## Files

| File | What it does |
|---|---|
| `translate.py` | Translates an audio folder into English with one speech-translation model and writes a CSV |
| `detect_translation_errors.py` | Jobs A1 and A2: scores every reference against the model translations with every method; with `--planted-key`, also measures detection (A2) |
| `review_translation_errors.py` | Jobs A1 and A2: HTML page to listen to each utterance and check its reference, worst first |
| `draw_translation_precision_recall.py` | Job A2: PR curves, threshold sweeps and per-error-type recall of every method |
| `../DATA/make_planted_translation_errors.py` | Job A2: plants known errors into the correct references and writes the answer key, with settings from a parameters JSON |
| `../DATA/translation_planted_parameters.json` | Job A2: example parameters for `make_planted_translation_errors.py` |

## Known limits

- **Errors all models share get through:** a reference that matches a mistake all three models make won't be flagged. This is most often names and rare words the models mishear.
- **Paraphrases look like errors:** a correct but free translation scores far from literal model output. `chrf_relative` and the ensembles soften this, but don't remove it.
- **Subtle meaning changes are the hardest:** a flipped pronoun or number changes one word, so string similarity barely moves. `content_error_rate` (`+word`/`-word`) catches some of them.
- **Similarity is lexical only (sacrebleu):** a synonym counts as a different word. A semantic metric (e.g. COMET or sentence embeddings) could be added as another method later.
