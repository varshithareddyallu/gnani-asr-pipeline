"""Stage 3 — Language ID + first transcript.

Language ID uses a dedicated acoustic model, Meta's MMS-LID (126 languages,
including Kannada, Telugu, Tamil, Malayalam, Bengali). Whisper's own language
guess is kept only as a second opinion: in testing it labelled Kannada speech as
Gujarati, Tamil or English, then wrote Kannada words in the wrong script or
translated them into English — with high confidence. Whisper is therefore always
told which language to transcribe.

Language ID is hardest on short turns ("haan", "ok"), so it is done in two passes:
  1. MMS-LID scores every clip; scores are renormalised over the languages we
     expect in Indian audio (CANDIDATE_LANGS).
  2. Each speaker's main language is computed from their long, confident clips.
     A short or low-confidence clip that disagrees is re-labelled to the speaker's
     language and re-transcribed with that language forced. Code-mixing is kept:
     a clip is only overridden when Whisper itself is unsure.
"""
import numpy as np
from tqdm import tqdm

from . import config as C
from .utils import append_jsonl, read_jsonl, read_wav, write_jsonl

CACHE = C.WORK_DIR / "whisper_cache.jsonl"
_model = None
_lid_ok = True
_mms = None

# MMS-LID labels are ISO 639-3; Whisper and Prisma use ISO 639-1
ISO3 = {"hin": "hi", "eng": "en", "kan": "kn", "tel": "te", "tam": "ta", "mal": "ml", "mar": "mr",
        "ben": "bn", "guj": "gu", "pan": "pa", "ory": "or", "ori": "or", "urd": "ur"}


def _mms_probs(audio: np.ndarray) -> dict | None:
    """Acoustic language ID with facebook/mms-lid-126 (first 20 s of the clip)."""
    global _mms
    if _mms is False:
        return None
    try:
        import torch
        from transformers import AutoFeatureExtractor, Wav2Vec2ForSequenceClassification
        if _mms is None:
            fe = AutoFeatureExtractor.from_pretrained(C.MMS_LID_MODEL)
            model = Wav2Vec2ForSequenceClassification.from_pretrained(C.MMS_LID_MODEL).eval()
            dev = "mps" if torch.backends.mps.is_available() else "cpu"
            _mms = (fe, model.to(dev), dev)
        fe, model, dev = _mms
        x = fe(audio[: C.TARGET_SR * 20], sampling_rate=C.TARGET_SR, return_tensors="pt")
        with torch.no_grad():
            logits = model(**{k: v.to(dev) for k, v in x.items()}).logits[0]
        p = torch.softmax(logits.float().cpu(), dim=-1).numpy()
        out = {}
        for i, prob in enumerate(p):
            code = ISO3.get(model.config.id2label[i])
            if code:
                out[code] = out.get(code, 0.0) + float(prob)
        return out
    except Exception as ex:
        print(f"\n[MMS-LID unavailable, falling back to Whisper language ID] {type(ex).__name__}: {ex}")
        _mms = False
        return None


def _language_probs(audio: np.ndarray) -> dict | None:
    """Whisper's language probabilities for one clip (None if the API differs)."""
    global _model, _lid_ok
    if not _lid_ok:
        return None
    try:
        import mlx.core as mx
        from mlx_whisper.audio import N_FRAMES, N_SAMPLES, log_mel_spectrogram, pad_or_trim
        from mlx_whisper.transcribe import ModelHolder
        _model = ModelHolder.get_model(C.WHISPER_MODEL, mx.float16)
        mel = log_mel_spectrogram(audio, n_mels=_model.dims.n_mels, padding=N_SAMPLES)
        mel = pad_or_trim(mel, N_FRAMES, axis=-2).astype(mx.float16)
        _, probs = _model.detect_language(mel)
        if isinstance(probs, list):
            probs = probs[0]
        return {k: float(v) for k, v in probs.items()}
    except Exception as ex:
        print(f"\n[language probabilities unavailable, using Whisper's top guess] {ex}")
        _lid_ok = False
        return None


def _transcribe(audio: np.ndarray, language: str | None) -> dict:
    import mlx_whisper
    from mlx_whisper.tokenizer import LANGUAGES
    if language not in LANGUAGES:
        language = None
    # Whisper tends to drop the first word when speech starts at sample 0,
    # so give it a little silence on both sides (the saved clip is unchanged)
    pad = np.zeros(int(C.TARGET_SR * C.ASR_PAD_S), dtype=np.float32)
    audio = np.concatenate([pad, audio, pad])
    r = mlx_whisper.transcribe(
        audio, path_or_hf_repo=C.WHISPER_MODEL, language=language,
        temperature=(0.0, 0.2, 0.4, 0.6),      # greedy first; retry warmer only if the output loops
        condition_on_previous_text=False,      # stops one bad guess spreading
    )
    segs = r.get("segments") or []
    w = [max(s["end"] - s["start"], 0.01) for s in segs] or [1.0]
    avg = lambda key, default: float(np.average([s.get(key, default) for s in segs], weights=w)) if segs else default
    return {
        "text": (r.get("text") or "").strip(),
        "language": r.get("language"),
        "avg_logprob": round(avg("avg_logprob", -5.0), 4),
        "no_speech_prob": round(avg("no_speech_prob", 1.0), 4),
        "compression_ratio": round(max([s.get("compression_ratio", 0.0) for s in segs] or [0.0]), 3),
    }


def _pick_language(probs: dict | None, fallback: str | None) -> tuple[str, float | None]:
    if not probs:
        return fallback or "unknown", None
    cand = {k: probs.get(k, 0.0) for k in C.CANDIDATE_LANGS}
    total = sum(cand.values()) or 1.0
    lang = max(cand, key=cand.get)
    return lang, round(cand[lang] / total, 4)


def run() -> list[dict]:
    segments = read_jsonl(C.WORK_DIR / "segments.jsonl")
    done = {r["segment_id"]: r for r in read_jsonl(CACHE)}   # resume after a crash

    # pass 1: language scores + transcript in the detected language
    for seg in tqdm(segments, desc="whisper pass 1"):
        if seg["segment_id"] in done:
            continue
        audio, _ = read_wav(seg["audio_path"])
        mms = _mms_probs(audio)
        wprobs = _language_probs(audio)
        w_lang, w_conf = _pick_language(wprobs, None)
        probs = mms or wprobs
        lang, conf = _pick_language(probs, None)
        res = _transcribe(audio, lang if probs else None)
        if not probs:
            lang = res["language"] or "unknown"
        top = lambda d: [[k, round(v, 3)] for k, v in sorted(d.items(), key=lambda kv: -kv[1])[:3]] if d else None
        row = {"segment_id": seg["segment_id"], "lid_language": lang, "lid_confidence": conf,
               "lid_model": "mms-lid-126" if mms else "whisper",
               "lid_top3": top({k: probs.get(k, 0.0) for k in C.CANDIDATE_LANGS}) if probs else None,
               "whisper_lid_language": w_lang if wprobs else res["language"],
               "whisper_lid_confidence": w_conf,
               **{f"whisper_{k}": v for k, v in res.items() if k != "language"}}
        done[seg["segment_id"]] = row
        append_jsonl(CACHE, row)

    # pass 2: each speaker's main language from long, confident clips (weighted by duration)
    by_spk: dict[str, dict[str, float]] = {}
    for seg in segments:
        r = done[seg["segment_id"]]
        conf = r["lid_confidence"] if r["lid_confidence"] is not None else 1.0
        if seg["duration_s"] >= C.LID_RELIABLE_S and conf >= C.LID_RELIABLE_CONF:
            d = by_spk.setdefault(seg["speaker_id"], {})
            d[r["lid_language"]] = d.get(r["lid_language"], 0.0) + seg["duration_s"]
    spk_lang = {s: max(d, key=d.get) for s, d in by_spk.items() if d}

    out, changed = [], 0
    for seg in tqdm(segments, desc="whisper pass 2"):
        r = dict(done[seg["segment_id"]])
        main = spk_lang.get(seg["speaker_id"])
        unsure = seg["duration_s"] < C.LID_RELIABLE_S or (r["lid_confidence"] or 1.0) < C.LID_RELIABLE_CONF
        r["speaker_main_language"] = main
        r["language"], r["lid_method"] = r["lid_language"], "whisper"
        if main and unsure and r["lid_language"] != main:
            audio, _ = read_wav(seg["audio_path"])
            res = _transcribe(audio, main)
            r.update({f"whisper_{k}": v for k, v in res.items() if k != "language"})
            r["language"], r["lid_method"] = main, "speaker_smoothed"
            changed += 1
        out.append(r)
    write_jsonl(C.WORK_DIR / "whisper.jsonl", out)
    print(f"whisper: {len(out)} clips, {changed} short/uncertain clips re-labelled to their speaker's language")
    return out
