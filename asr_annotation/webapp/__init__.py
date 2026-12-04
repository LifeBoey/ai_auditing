"""The ASR annotation web app. The scripts' modules (audio_source, detect_label_errors, ...)
live one folder up, in asr_annotation/, so that folder is put on sys.path here."""

import sys
from pathlib import Path

_ASR = str(Path(__file__).resolve().parents[1])
if _ASR not in sys.path:
    sys.path.insert(0, _ASR)
