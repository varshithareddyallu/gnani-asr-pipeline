"""All paths and thresholds in one place, so every run is reproducible and tunable."""
from pathlib import Path

# ---------- paths ----------
RAW_DIR = Path("data/raw")              # original audio, never modified
OUT_DIR = Path("output")
WORK_DIR = OUT_DIR / "work"             # intermediate files (cached between runs)
STD_DIR = WORK_DIR / "standardized"     # 16 kHz mono tracks
SEG_DIR = OUT_DIR / "segments"          # final utterance clips

AUDIO_EXTS = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".opus", ".aac", ".webm"}

# ---------- audio format ----------
TARGET_SR = 16000                       # ASR standard: covers the speech band (up to 8 kHz)
STEREO_SAME_CORR = 0.95                 # channels this correlated = duplicated mono, not two speakers
SILENT_CHANNEL_DB = -50                 # a channel quieter than this (RMS dBFS) is treated as empty

# ---------- segmentation ----------
MIN_SEG_S = 0.5                         # shorter clips are dropped (too little audio to learn from)
MAX_SEG_S = 15.0                        # longer clips are split at the quietest point
MIN_SPLIT_S = 4.0                       # never cut a piece shorter than this when splitting
MERGE_GAP_S = 0.6                       # join same-speaker pieces separated by a pause shorter than this
LONG_TRACK_S = 60.0                     # tracks longer than this get speaker diarization
VAD_THRESHOLD = 0.5
VAD_MIN_SPEECH_MS = 250
VAD_MIN_SILENCE_MS = 300
VAD_PAD_MS = 100
DIARIZATION_MODEL = "pyannote/speaker-diarization-3.1"
OVERLAP_FLAG_RATIO = 0.2                # >20% of a clip overlapped by another speaker -> review
OVERLAP_REJECT_RATIO = 0.5              # >50% overlapped -> drop: mostly short back-channels
                                        # ("haan", "ok") over another speaker — little training
                                        # value, costly to fix by hand (310 clips = 0.11 h here)

# ---------- language ID ----------
# Languages we expect in Indian conversational audio. Whisper's scores are
# renormalised over this set, so a short clip is not labelled e.g. Welsh.
CANDIDATE_LANGS = ["hi", "en", "kn", "te", "ta", "ml", "mr", "bn", "gu", "pa", "or", "ur"]
MMS_LID_MODEL = "facebook/mms-lid-126"
MMS_ASR_MODEL = "facebook/mms-1b-all"   # second, Indian-language cross-checker
INDIC_CHECK_LANGS = {"kn", "ta", "bn", "gu", "hi", "te", "ml", "mr", "pa", "or", "ur"}
LID_RELIABLE_S = 3.0                    # clips shorter than this borrow the speaker's main language
LID_RELIABLE_CONF = 0.85              # below this, a clip takes its speaker's main language
LID_TRUST_CONF = 0.90                   # MMS-LID this sure overrides a disagreeing Whisper

# ---------- ASR ----------
WHISPER_MODEL = "mlx-community/whisper-turbo"
ASR_PAD_S = 0.4                         # silence added around each clip before ASR
PRISMA_URL = "https://api.vachana.ai/stt/v3"
PRISMA_MODEL = "prisma-v3.0"
PRISMA_FORMAT = "verbatim"          # spoken form, no number conversion (ITN)
PRISMA_LANGS = {"hi", "en", "kn", "te", "ta", "ml", "mr", "bn", "gu", "pa", "or"}

# ---------- validation ----------
HALLUCINATION_PHRASES = [
    "thank you for watching", "thanks for watching", "please subscribe", "like and subscribe",
    "subscribe to my channel", "subtitles by", "amara.org", "transcribed by", "copyright",
]
MAX_WORDS_PER_S = 6.0                   # faster than any human speech -> invented text
MAX_CHARS_PER_S = 30.0
MIN_CHARS_PER_S = 0.8                   # (for clips > 3 s) too little text -> words were missed
REPEAT_RATIO_MAX = 0.5                  # >50% repeated 3-grams -> decoding loop
COMPRESSION_RATIO_MAX = 2.4             # Whisper's own loop signal
NO_SPEECH_PROB_MAX = 0.6
SCRIPT_MATCH_MIN = 0.5                  # at least half the letters in the language's script (or Latin)
SNR_LOW_DB = 10.0
CLIP_RATIO_MAX = 0.01                   # >1% clipped samples = distorted audio

ACCEPT_SCORE = 0.75
REJECT_SCORE = 0.40
AGREE_CER_GOOD = 0.15                   # two systems this close = transcript very likely right
AGREE_CER_BAD = 0.40                    # this far apart = at least one is wrong (floor)
AGREE_CER_MARGIN = 0.25                 # per language: flag CER above that language's median + this
AGREE_CER_MAX = 0.70                    # ...but never tolerate more than this
AGREE_MIN_SAMPLES = 20                  # clips with both transcripts needed to calibrate a language
CROSS_CHECK_MAX_MEDIAN_CER = 0.60       # if Whisper's median CER vs Prisma is worse than this for a
                                        # language, Whisper is not a usable reference there
# flags recorded for information that do not by themselves send a clip to review:
#  - Whisper's language guess agreed with MMS-LID on 0% of Kannada, 1.6% of Gujarati and
#    1.2% of Bengali clips in this data, so its disagreement carries no information
#  - a Whisper decoding loop says nothing about the Prisma transcript that is kept
INFO_FLAGS = {"single_asr_only", "lid_models_disagree", "whisper_repetition_loop",
              "no_valid_cross_check", "weak_reference_disagrees", "language_inferred_from_speaker"}

# How useful Whisper is as an independent check, per language, measured on the run
# itself as its median CER against Prisma:
#   strong (<= REF_STRONG_CER)   disagreement sends the clip to review   (Hindi: 0.18)
#   weak   (<= CROSS_CHECK_MAX_MEDIAN_CER)  disagreement only lowers the ranking
#                                 (Kannada 0.31, Tamil 0.47, Bengali 0.51 — the human audit
#                                  found 17/17 strongly-disagreeing Kannada clips correct)
#   none   (worse)                Whisper is ignored                      (Gujarati: 1.0)
REF_STRONG_CER = 0.25
# The cross-checker is chosen per language among {whisper, mms}: by accuracy against
# human-verified transcripts where at least VERIFIED_MIN clips exist (audit/audit.csv,
# verdict "correct"), otherwise by median agreement with Prisma (a weaker proxy).
VERIFIED_MIN = 15
# Human effort goes to clips with real red flags, plus a random quality-control
# sample of accepted clips so precision keeps being measured on every language.
# Languages with no valid cross-check get a larger sample.
QA_SAMPLE_RATE = 0.05
QA_SAMPLE_RATE_UNVERIFIED = 0.20

SPLIT_RATIOS = {"train": 0.8, "dev": 0.1, "test": 0.1}   # split by speaker, never by clip
