"""Stage 5 — Decide whether each transcript is good enough to train on.

Every clip gets independent signals:
  agreement      character error rate (CER) between Whisper and Prisma
  asr confidence Whisper's average log-probability and no-speech probability
  speaking rate  words / characters per second (too fast = invented text, too slow = missed speech)
  repetition     repeated 3-grams, Whisper's compression ratio (decoding loops)
  script         are the letters in the script of the detected language (or Latin, for code-mixing)?
  known phrases  "thank you for watching" and other stock hallucinations
  audio quality  estimated SNR, clipping, overlap with another speaker

Hard failures reject a clip outright. Otherwise the signals are combined into a
0–1 score; high scores are accepted, low scores rejected, and the middle — or any
clip whose signals contradict each other — goes to human review with the reasons.
"""
import json
import math
import re
import unicodedata
from pathlib import Path

import numpy as np

from . import config as C
from .utils import frame_energy, read_jsonl, read_wav

SCRIPTS = {
    "hi": "DEVANAGARI", "mr": "DEVANAGARI", "kn": "KANNADA", "te": "TELUGU", "ta": "TAMIL",
    "ml": "MALAYALAM", "bn": "BENGALI", "gu": "GUJARATI", "pa": "GURMUKHI", "or": "ORIYA",
    "ur": "ARABIC", "en": "LATIN",
}


# ---------------- text signals ----------------

def normalize(text: str) -> str:
    """Lower-case, drop punctuation, collapse spaces — so we compare words, not formatting."""
    text = unicodedata.normalize("NFC", text or "").lower()
    text = "".join(ch if not unicodedata.category(ch).startswith("P") else " " for ch in text)
    return re.sub(r"\s+", " ", text).strip()


def edit_distance(a, b) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def cer(ref: str, hyp: str) -> float:
    """Character error rate, ignoring spaces (Indic word boundaries vary between systems)."""
    r, h = ref.replace(" ", ""), hyp.replace(" ", "")
    if not r:
        return 0.0 if not h else 1.0
    return edit_distance(r, h) / len(r)


def wer(ref: str, hyp: str) -> float:
    r, h = ref.split(), hyp.split()
    if not r:
        return 0.0 if not h else 1.0
    return edit_distance(r, h) / len(r)


def script_of(ch: str) -> str | None:
    if not ch.isalpha():
        return None
    try:
        return unicodedata.name(ch).split()[0]
    except ValueError:
        return None


def script_match(text: str, lang: str) -> float:
    """Share of letters written in the language's script; Latin also counts
    (Indian speech is often code-mixed with English)."""
    want = SCRIPTS.get(lang)
    letters = [s for s in (script_of(c) for c in text) if s]
    if not letters or not want:
        return 1.0 if not letters else 0.0
    return sum(s in (want, "LATIN") for s in letters) / len(letters)


def code_mixed(text: str, lang: str) -> bool:
    letters = [s for s in (script_of(c) for c in text) if s]
    if lang == "en" or not letters:
        return False
    latin = sum(s == "LATIN" for s in letters) / len(letters)
    return 0.1 < latin < 0.9


def repeat_ratio(text: str) -> float:
    w = text.split()
    if len(w) < 6:
        return 0.0
    grams = [tuple(w[i:i + 3]) for i in range(len(w) - 2)]
    return 1 - len(set(grams)) / len(grams)


def has_stock_phrase(text: str) -> bool:
    return any(p in text for p in C.HALLUCINATION_PHRASES)


# ---------------- audio signals ----------------

def snr_db(audio: np.ndarray, sr: int, noise_power: float | None) -> float:
    """Estimated SNR: power of the clip's louder (speech) frames divided by the
    background-noise power measured in the non-speech parts of the whole recording."""
    e = frame_energy(audio, sr)
    speech = float(np.mean(e[e >= np.median(e)]))
    noise = noise_power if noise_power else float(np.percentile(e, 10))
    return float(np.clip(10 * math.log10(speech / max(noise, 1e-12)), -10, 60))


# ---------------- decision ----------------

def score_clip(seg: dict, w: dict, p: dict | None, audio: np.ndarray, sr: int,
               ref: dict | None = None, ref_text: str | None = None) -> dict:
    """ref = this language's cross-check quality: {"tier": strong|weak|none, "threshold": cer}.
    None (language not calibrated) behaves like a strong reference with the default threshold."""
    ref = ref or {"tier": "strong", "threshold": C.AGREE_CER_BAD, "checker": "whisper"}
    lang, dur = w["language"], seg["duration_s"]
    wt = normalize(w["whisper_text"])
    pt = normalize(p["prisma_text"]) if p and p.get("prisma_text") is not None else None
    # the cross-check transcript: whichever checker was chosen for this language
    rt = normalize(ref_text) if ref_text is not None else wt

    # choose the transcript: Prisma (Gnani's production model for Indian languages)
    # when it returned clean text in the right script, otherwise Whisper
    use_prisma = pt is not None and pt and script_match(pt, lang) >= C.SCRIPT_MATCH_MIN
    text = p["prisma_text"].strip() if use_prisma else w["whisper_text"]
    nt = pt if use_prisma else wt

    words, chars = len(nt.split()), len(nt.replace(" ", ""))
    sig = {
        "agreement_cer": round(cer(pt, rt), 3) if pt is not None else None,
        "agreement_wer": round(wer(pt, rt), 3) if pt is not None else None,
        "words_per_s": round(words / dur, 2),
        "chars_per_s": round(chars / dur, 2),
        "repeat_ratio": round(max(repeat_ratio(wt), repeat_ratio(pt or "")), 3),
        "script_match": round(script_match(nt, lang), 3),
        "code_mixed": code_mixed(nt, lang),
        "snr_db": round(snr_db(audio, sr, seg.get("track_noise_power")), 1),
        "clipping_ratio": round(float(np.mean(np.abs(audio) > 0.99)), 5),
    }

    hard, soft = [], []
    if not nt:
        hard.append("empty_transcript")
    if has_stock_phrase(wt) or (pt and has_stock_phrase(pt)):
        hard.append("stock_hallucination_phrase")
    whisper_loop = repeat_ratio(wt) > C.REPEAT_RATIO_MAX or w["whisper_compression_ratio"] > C.COMPRESSION_RATIO_MAX
    if use_prisma:
        if repeat_ratio(pt) > C.REPEAT_RATIO_MAX:
            hard.append("repetition_loop")
        elif whisper_loop:
            soft.append("whisper_repetition_loop")        # info only: the kept transcript is Prisma's
    elif whisper_loop:
        hard.append("repetition_loop")
    if nt and sig["script_match"] < C.SCRIPT_MATCH_MIN:
        hard.append(f"wrong_script_for_{lang}")
    if sig["words_per_s"] > C.MAX_WORDS_PER_S or sig["chars_per_s"] > C.MAX_CHARS_PER_S:
        hard.append("too_much_text_for_duration")
    if nt and dur > 3 and sig["chars_per_s"] < C.MIN_CHARS_PER_S:
        soft.append("too_little_text_possible_missed_speech")
    if w["whisper_no_speech_prob"] > C.NO_SPEECH_PROB_MAX and nt:
        soft.append("whisper_thinks_no_speech")
    if sig["agreement_cer"] is not None and use_prisma:
        if ref["tier"] == "none":
            soft.append("no_valid_cross_check")              # info: Whisper unusable for this language
        elif sig["agreement_cer"] > ref["threshold"]:
            soft.append("asr_systems_disagree" if ref["tier"] == "strong" else "weak_reference_disagrees")
    if pt is None:
        soft.append("single_asr_only")
    if seg["overlap_ratio"] > C.OVERLAP_REJECT_RATIO:
        hard.append("heavy_overlap")
    elif seg["overlap_ratio"] > C.OVERLAP_FLAG_RATIO:
        soft.append("overlapping_speech")
    if sig["snr_db"] < C.SNR_LOW_DB:
        soft.append("low_snr")
    if sig["clipping_ratio"] > C.CLIP_RATIO_MAX:
        soft.append("clipped_audio")
    # Whisper's own language guess is unreliable for Kannada (it never said "kn" in
    # testing), so its disagreement only matters when MMS-LID is itself unsure
    if (w.get("lid_model") == "mms-lid-126" and w.get("whisper_lid_language") not in (None, lang)
            and (w.get("lid_confidence") or 0) < C.LID_TRUST_CONF):
        soft.append("lid_models_disagree")
    main = w.get("speaker_main_language")
    if main and lang != main:
        soft.append(f"language_differs_from_speaker_{main}")
    if w.get("lid_method") == "speaker_smoothed":
        soft.append("language_inferred_from_speaker")

    # combined confidence (each part 0..1)
    asr_conf = math.exp(max(w["whisper_avg_logprob"], -5.0))
    snr_part = min(max((sig["snr_db"] - 5) / 20, 0.0), 1.0)
    lid_part = w["lid_confidence"] if w.get("lid_confidence") is not None else 0.7
    rate_ok = 0.0 if "too_little_text_possible_missed_speech" in soft else 1.0
    overlap_part = 1 - min(seg["overlap_ratio"], 1.0)
    if use_prisma and ref["tier"] != "strong":
        # Whisper's agreement and its own log-probability say little about a Prisma
        # transcript in a language Whisper handles poorly: score on audio and LID evidence
        weak_agree = 1 - min(sig["agreement_cer"], 1.0) if (sig["agreement_cer"] is not None and ref["tier"] == "weak") else None
        score = 0.35 * snr_part + 0.30 * lid_part + 0.20 * rate_ok + 0.15 * overlap_part
        if weak_agree is not None:
            score = 0.85 * score + 0.15 * weak_agree      # small ranking weight only
    else:
        agree = (1 - min(sig["agreement_cer"], 1.0)) if sig["agreement_cer"] is not None else asr_conf
        # Whisper's log-probability only describes Whisper; with another checker, agreement stands in
        conf_part = asr_conf if ref.get("checker", "whisper") == "whisper" else agree
        score = (0.40 * agree + 0.20 * conf_part + 0.15 * snr_part + 0.10 * lid_part
                 + 0.10 * rate_ok + 0.05 * overlap_part)

    # resolving disagreements between signals
    strong_agree = sig["agreement_cer"] is not None and sig["agreement_cer"] <= C.AGREE_CER_GOOD
    blocking = [s for s in soft if s not in C.INFO_FLAGS]
    # with only one ASR system there is no cross-check, so the bar is higher
    accept_bar = C.ACCEPT_SCORE + (0.05 if pt is None else 0.0)
    if hard:
        status = "rejected"
    elif score < C.REJECT_SCORE:
        status = "rejected"
    elif score >= accept_bar and not blocking:
        status = "accepted"
    elif strong_agree and set(blocking) <= {"low_snr", "language_inferred_from_speaker"}:
        # two independent systems wrote the same text, so noise or a borrowed
        # language label alone is not a reason to throw it away
        status = "accepted"
    else:
        status = "needs_review"

    soft_blocking = [s for s in soft if s not in C.INFO_FLAGS]
    reject_reasons = hard if hard else (["low_confidence_score"] + soft_blocking if status == "rejected" else [])
    return {
        "transcript": text,
        "transcript_normalized": normalize(text),
        "transcript_source": "prisma" if use_prisma else "whisper",
        "whisper_text": w["whisper_text"],
        "prisma_text": p.get("prisma_text") if p else None,
        **sig,
        "confidence": round(score, 3),
        "status": status,
        "reject_reasons": reject_reasons,
        "review_reasons": (soft_blocking or ["borderline_confidence"]) if status == "needs_review" else [],
        "quality_flags": soft,
    }


def audio_hash(audio: np.ndarray) -> str:
    """Fingerprint of the exact samples, to find the same audio stored twice."""
    import hashlib
    return hashlib.md5((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()).hexdigest()


def mark_duplicates(rows: list[dict]) -> int:
    """Identical audio must not appear twice (it would leak between train and test).
    The first copy is kept; later copies are rejected."""
    seen, n = {}, 0
    for r in sorted(rows, key=lambda r: (-r["confidence"], r["segment_id"])):
        h = r["audio_md5"]
        if h in seen:
            r["status"] = "rejected"
            r["reject_reasons"] = [f"duplicate_of_{seen[h]}"]
            r["review_reasons"] = []
            n += 1
        else:
            seen[h] = r["segment_id"]
    return n


def load_verified() -> set[str]:
    """Clips a person listened to and judged 'correct' (audit/audit.csv). For these,
    the kept (Prisma) transcript is human-verified ground truth."""
    import csv
    path = Path("audit/audit.csv")
    if not path.exists():
        return set()
    with open(path, encoding="utf-8") as f:
        return {r["segment_id"] for r in csv.DictReader(f) if r["verdict"] == "c"}


def choose_references(whisper: list[dict], prisma: dict, mms: dict, verified: set[str]) -> dict:
    """Pick the cross-checker for each language and measure how good it is.

    Candidates: Whisper and MMS-1B-all. Where at least VERIFIED_MIN human-verified
    clips exist, the checker with the lowest median CER against those verified
    transcripts wins ("human_verified"). Elsewhere the one closest to Prisma wins
    ("agreement_proxy" — weaker: it shows resemblance to Prisma, not correctness).
    The winner's median CER against Prisma over all clips sets its tier:
    strong (disagreement -> review), weak (ranking only) or none (ignored)."""
    by_lang: dict[str, dict] = {}
    for w in whisper:
        p = prisma.get(w["segment_id"])
        if not (p and p.get("prisma_text")):
            continue
        pt = normalize(p["prisma_text"])
        d = by_lang.setdefault(w["language"], {"whisper": [], "mms": [], "whisper_v": [], "mms_v": []})
        cands = {"whisper": w["whisper_text"], "mms": (mms.get(w["segment_id"]) or {}).get("mms_text")}
        for name, text in cands.items():
            if text is None:
                continue
            c = cer(pt, normalize(text))
            d[name].append(c)
            if w["segment_id"] in verified:
                d[name + "_v"].append(c)
    out = {}
    for lang, d in by_lang.items():
        med = {n: float(np.median(d[n])) for n in ("whisper", "mms") if len(d[n]) >= C.AGREE_MIN_SAMPLES}
        if not med:
            continue
        med_v = {n: float(np.median(d[n + "_v"])) for n in med if len(d[n + "_v"]) >= C.VERIFIED_MIN}
        if len(med_v) == len(med):
            checker, how = min(med_v, key=med_v.get), "human_verified"
        else:
            checker, how = min(med, key=med.get), "agreement_proxy"
        m = med[checker]
        tier = "strong" if m <= C.REF_STRONG_CER else "weak" if m <= C.CROSS_CHECK_MAX_MEDIAN_CER else "none"
        out[lang] = {"checker": checker, "selection": how, "tier": tier, "median_cer": round(m, 3),
                     "threshold": round(float(np.clip(m + C.AGREE_CER_MARGIN, C.AGREE_CER_BAD, C.AGREE_CER_MAX)), 3),
                     "median_cer_all": {n: round(v, 3) for n, v in med.items()},
                     "median_cer_verified": {n: round(v, 3) for n, v in med_v.items()},
                     "verified_clips": len(d["whisper_v"])}
    return out


def _ref_text(w: dict, m: dict | None, ref: dict | None) -> str | None:
    if ref and ref.get("checker") == "mms" and m and m.get("mms_text") is not None:
        return m["mms_text"]
    return w["whisper_text"]


def _both_cers(w: dict, p: dict | None, m: dict | None) -> dict:
    if not (p and p.get("prisma_text")):
        return {"cer_vs_whisper": None, "cer_vs_mms": None}
    pt = normalize(p["prisma_text"])
    return {"cer_vs_whisper": round(cer(pt, normalize(w["whisper_text"])), 3),
            "cer_vs_mms": round(cer(pt, normalize(m["mms_text"])), 3) if m and m.get("mms_text") is not None else None}


def run() -> list[dict]:
    segs = {s["segment_id"]: s for s in read_jsonl(C.WORK_DIR / "segments.jsonl")}
    whisper = read_jsonl(C.WORK_DIR / "whisper.jsonl")
    prisma = {r["segment_id"]: r for r in read_jsonl(C.WORK_DIR / "prisma_cache.jsonl")}
    mms = {r["segment_id"]: r for r in read_jsonl(C.WORK_DIR / "mms_cache.jsonl")}
    bad = choose_references(whisper, prisma, mms, load_verified())
    print("validate: cross-checker per language")
    for lang, r in sorted(bad.items()):
        print(f"  {lang}: {r['checker']:<7} {r['tier']:<6} median CER {r['median_cer']}  "
              f"(all: {r['median_cer_all']}, verified: {r['median_cer_verified']}, chosen by {r['selection']})")
    with open(C.OUT_DIR / "cross_checkers.json", "w", encoding="utf-8") as f:
        json.dump(bad, f, indent=2)
    rows = []
    for w in whisper:
        seg = segs[w["segment_id"]]
        audio, sr = read_wav(seg["audio_path"])
        rows.append({**seg, **{k: w[k] for k in ("language", "lid_confidence", "lid_method", "speaker_main_language", "lid_top3",
                                                     "lid_model", "whisper_lid_language", "whisper_lid_confidence") if k in w},
                     "sample_rate": sr, "channels": 1,
                     "whisper_avg_logprob": w["whisper_avg_logprob"],
                     "whisper_no_speech_prob": w["whisper_no_speech_prob"],
                     "whisper_compression_ratio": w["whisper_compression_ratio"],
                     "audio_md5": audio_hash(audio),
                     "cross_check_tier": (bad.get(w["language"]) or {}).get("tier", "uncalibrated"),
                     "cross_checker": (bad.get(w["language"]) or {}).get("checker", "whisper"),
                     "mms_text": (mms.get(w["segment_id"]) or {}).get("mms_text"),
                     **_both_cers(w, prisma.get(w["segment_id"]), mms.get(w["segment_id"])),
                     **score_clip(seg, w, prisma.get(w["segment_id"]), audio, sr, bad.get(w["language"]),
                                  _ref_text(w, mms.get(w["segment_id"]), bad.get(w["language"])))})
    dups = mark_duplicates(rows)
    print(f"validate: {len(rows)} clips scored, {dups} exact duplicates removed")
    return rows
