"""Stage 4b — A second, Indian-language cross-checker: Meta MMS-1B-all.

Whisper turned out to be a weak reference for Kannada, Tamil and Bengali and a
useless one for Gujarati. MMS-1B-all is a CTC speech model with a small adapter per
language (1,100+ languages, including all the Indian languages in this data), so it
gives a second independent transcript that validation can choose instead of
Whisper, language by language (see validate.choose_references).

Clips are processed grouped by language so each adapter is loaded once. Results are
cached in output/work/mms_cache.jsonl, so the stage can be stopped and resumed.
"""
import numpy as np
from tqdm import tqdm

from . import config as C
from .utils import append_jsonl, read_jsonl, read_wav

CACHE = C.WORK_DIR / "mms_cache.jsonl"
ISO3 = {"kn": "kan", "ta": "tam", "bn": "ben", "gu": "guj", "hi": "hin", "te": "tel",
        "ml": "mal", "mr": "mar", "pa": "pan", "or": "ory", "ur": "urd", "en": "eng"}


def run() -> list[dict]:
    import torch
    from transformers import AutoProcessor, Wav2Vec2ForCTC

    segments = {s["segment_id"]: s for s in read_jsonl(C.WORK_DIR / "segments.jsonl")}
    whisper = read_jsonl(C.WORK_DIR / "whisper.jsonl")
    done = {r["segment_id"] for r in read_jsonl(CACHE)}
    by_lang: dict[str, list[str]] = {}
    for w in whisper:
        if w["segment_id"] not in done and w["language"] in C.INDIC_CHECK_LANGS:
            by_lang.setdefault(w["language"], []).append(w["segment_id"])
    if not by_lang:
        print("indic_check: nothing to do")
        return read_jsonl(CACHE)

    processor = AutoProcessor.from_pretrained(C.MMS_ASR_MODEL)
    model = Wav2Vec2ForCTC.from_pretrained(C.MMS_ASR_MODEL).eval()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model.to(device)

    for lang, ids in by_lang.items():
        code = ISO3[lang]
        try:
            processor.tokenizer.set_target_lang(code)
            model.load_adapter(code)
        except Exception as ex:
            print(f"\n[indic_check] no MMS adapter for {lang} ({code}): {ex}")
            for sid in ids:
                append_jsonl(CACHE, {"segment_id": sid, "mms_text": None, "mms_status": "no_adapter"})
            continue
        for sid in tqdm(ids, desc=f"MMS {lang}"):
            audio, sr = read_wav(segments[sid]["audio_path"])
            pad = np.zeros(int(sr * C.ASR_PAD_S), dtype=np.float32)
            x = processor(np.concatenate([pad, audio, pad]), sampling_rate=sr, return_tensors="pt")
            with torch.no_grad():
                try:
                    logits = model(**{k: v.to(device) for k, v in x.items()}).logits
                except RuntimeError:                       # an op missing on the Apple GPU
                    model.to("cpu")
                    device = "cpu"
                    logits = model(**x).logits
            text = processor.decode(torch.argmax(logits, dim=-1)[0].cpu())
            append_jsonl(CACHE, {"segment_id": sid, "mms_text": text.strip(), "mms_status": "ok"})
    rows = read_jsonl(CACHE)
    print(f"indic_check: {sum(r['mms_status'] == 'ok' for r in rows)}/{len(rows)} clips transcribed by MMS")
    return rows
