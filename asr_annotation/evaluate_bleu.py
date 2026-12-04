import os
import pandas as pd
import sacrebleu
from tqdm import tqdm
from faster_whisper import WhisperModel


# =========================
# SETTINGS
# =========================

BENCHMARK_DIR = "benchmark"

# "tiny" = smaller/faster
# "base" = better accuracy
MODEL_SIZE = "small"

# CPU
# DEVICE = "cpu"
# COMPUTE_TYPE = "int8"

# For NVIDIA GPU:
DEVICE = "cuda"
COMPUTE_TYPE = "float16"


LANGUAGE_CODES = {
    "arabic": "ar",
    "german": "de",
    "spanish": "es",
    "french": "fr",
    "italian": "it",
    "japanese": "ja",
    "portuguese": "pt",
    "russian": "ru",
}


# =========================
# LOAD METADATA
# =========================

metadata_file = os.path.join(
    BENCHMARK_DIR,
    "metadata.csv"
)

if not os.path.exists(metadata_file):
    raise FileNotFoundError(
        f"Could not find {metadata_file}"
    )

df = pd.read_csv(metadata_file)

print(f"Found {len(df)} audio files.")
print("Metadata columns:")
print(list(df.columns))
print()


# =========================
# FIND REQUIRED COLUMNS
# =========================

# Automatically find the audio column
possible_audio_columns = [
    "audio_path",
    "audio_file",
    "audio",
    "file",
    "path"
]

audio_column = None

for column in possible_audio_columns:
    if column in df.columns:
        audio_column = column
        break

if audio_column is None:
    raise ValueError(
        "Could not find the audio column in metadata.csv.\n"
        f"Available columns: {list(df.columns)}"
    )


# Find language column
possible_language_columns = [
    "language",
    "lang"
]

language_column = None

for column in possible_language_columns:
    if column in df.columns:
        language_column = column
        break

if language_column is None:
    raise ValueError(
        "Could not find the language column."
    )


# Find English reference column
possible_reference_columns = [
    "english_reference",
    "translation",
    "reference",
    "target_text"
]

reference_column = None

for column in possible_reference_columns:
    if column in df.columns:
        reference_column = column
        break

if reference_column is None:
    raise ValueError(
        "Could not find the English reference column.\n"
        f"Available columns: {list(df.columns)}"
    )


print(f"Using audio column:      {audio_column}")
print(f"Using language column:   {language_column}")
print(f"Using reference column:  {reference_column}")
print()


# =========================
# LOAD WHISPER
# =========================

print(f"Loading Whisper {MODEL_SIZE}...")

model = WhisperModel(
    MODEL_SIZE,
    device=DEVICE,
    compute_type=COMPUTE_TYPE
)

print("Model loaded.")
print()


# =========================
# TRANSLATE AUDIO
# =========================

predictions = []

for _, row in tqdm(
    df.iterrows(),
    total=len(df),
    desc="Translating"
):

    audio_path = str(row[audio_column])
    language_name = str(row[language_column])

    # Handle relative paths
    if not os.path.isabs(audio_path):
        if not os.path.exists(audio_path):
            audio_path = os.path.join(
                BENCHMARK_DIR,
                audio_path
            )

    if not os.path.exists(audio_path):
        print(
            f"\nWARNING: Audio not found: "
            f"{audio_path}"
        )
        predictions.append("")
        continue

    language_code = LANGUAGE_CODES.get(
        language_name
    )

    if language_code is None:
        print(
            f"\nWARNING: Unknown language: "
            f"{language_name}"
        )
        predictions.append("")
        continue

    try:

        segments, info = model.transcribe(
            audio_path,
            language=language_code,
            task="translate",
            beam_size=5,
            condition_on_previous_text=False
        )

        translated_text = " ".join(
            segment.text.strip()
            for segment in segments
        ).strip()

        predictions.append(
            translated_text
        )

    except Exception as e:

        print(
            f"\nERROR processing "
            f"{audio_path}: {e}"
        )

        predictions.append("")


# =========================
# SAVE PREDICTIONS
# =========================

df["model_translation"] = predictions

results_file = "translation_results.csv"

df.to_csv(
    results_file,
    index=False
)

print()
print(
    f"Saved predictions to: "
    f"{results_file}"
)
print()


# =========================
# BLEU EVALUATION
# =========================

print("=" * 60)
print("BLEU RESULTS")
print("=" * 60)

all_predictions = []
all_references = []


for language in df[language_column].unique():

    language_df = df[
        df[language_column] == language
    ].copy()

    # Remove failed translations
    language_df = language_df[
        language_df["model_translation"]
        .fillna("")
        .str.strip() != ""
    ]

    predictions_lang = (
        language_df["model_translation"]
        .tolist()
    )

    references_lang = (
        language_df[reference_column]
        .fillna("")
        .tolist()
    )

    if len(predictions_lang) == 0:
        print(
            f"{language:12s} "
            f"No valid predictions"
        )
        continue

    bleu = sacrebleu.corpus_bleu(
        predictions_lang,
        [references_lang]
    )

    print(
        f"{language:12s} "
        f"BLEU: {bleu.score:6.2f} "
        f"({len(predictions_lang)} samples)"
    )

    all_predictions.extend(
        predictions_lang
    )

    all_references.extend(
        references_lang
    )


# =========================
# OVERALL BLEU
# =========================

if len(all_predictions) == 0:
    raise RuntimeError(
        "No successful translations were produced."
    )

overall_bleu = sacrebleu.corpus_bleu(
    all_predictions,
    [all_references]
)

print("=" * 60)

print(
    f"OVERALL BLEU: "
    f"{overall_bleu.score:.2f}"
)

print("=" * 60)

print()
print(
    "BLEU is a 0-100 score. "
    "Higher is better."
)
