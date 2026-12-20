"""Stage 4 — Second, independent transcript from Gnani's Prisma v3 STT.

Two different systems rarely make the *same* mistake, so agreement between
Whisper and Prisma is the strongest automatic accuracy check we have.
The API allows one active request per key: calls are sequential, retried on
HTTP 429, and cached so the stage can be stopped and resumed.
"""
import json
import os
import random
import time
import uuid

import requests
from tqdm import tqdm

from . import config as C
from .utils import append_jsonl, read_jsonl

CACHE = C.WORK_DIR / "prisma_cache.jsonl"


def _call(path: str, langs: str, key: str) -> tuple[int, dict]:
    for attempt in range(4):
        with open(path, "rb") as f:
            r = requests.post(
                C.PRISMA_URL,
                headers={"X-API-Key-ID": key, "X-API-Request-ID": str(uuid.uuid4()),
                         "User-Agent": "gnani-asr-pipeline/1.0"},
                data={"model": C.PRISMA_MODEL, "language_code": langs, "format": C.PRISMA_FORMAT},
                files={"audio_file": (os.path.basename(path), f, "audio/wav")},
                timeout=60,
            )
        if r.status_code != 429:
            break
        time.sleep(1.5 * (attempt + 1))
    try:
        return r.status_code, r.json()
    except json.JSONDecodeError:
        return r.status_code, {"raw": r.text[:300]}


def _padded_copy(path: str) -> str:
    """Same clip with ASR_PAD_S of silence at both ends (helps the first word)."""
    import tempfile
    import numpy as np
    from .utils import read_wav, write_wav
    audio, sr = read_wav(path)
    pad = np.zeros(int(sr * C.ASR_PAD_S), dtype=np.float32)
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
    write_wav(tmp, np.concatenate([pad, audio, pad]), sr)
    return tmp


def transcribe(path: str, lang: str, key: str) -> dict:
    code = f"{lang}-IN"
    langs = code if lang == "en" else f"{code},en-IN"      # allow code-mixed English
    t0 = time.perf_counter()
    padded = _padded_copy(path)
    try:
        status, data = _call(padded, langs, key)
        if status != 200 and "," in langs:                  # retry with a single language
            status, data = _call(padded, code, key)
    finally:
        os.remove(padded)
    ok = status == 200 and data.get("success", True)
    return {
        "prisma_text": (data.get("transcript") or "").strip() if ok else None,
        "prisma_status": "ok" if ok else f"http_{status}",
        "prisma_error": None if ok else str(data)[:200],
        "prisma_latency_s": round(time.perf_counter() - t0, 3),
    }


def run(limit: int | None = None) -> list[dict]:
    key = os.getenv("GNANI_API_KEY", "").strip()
    if not key:
        print("prisma: GNANI_API_KEY not set in .env — skipping (validation will use Whisper-only signals)")
        return []
    segments = {s["segment_id"]: s for s in read_jsonl(C.WORK_DIR / "segments.jsonl")}
    whisper = read_jsonl(C.WORK_DIR / "whisper.jsonl")
    done = {r["segment_id"] for r in read_jsonl(CACHE)}
    todo = [w for w in whisper if w["segment_id"] not in done]
    if limit is not None:
        # random but fixed sample (seed 42), so every file and speaker is represented
        random.Random(42).shuffle(todo)
        todo = todo[:max(0, limit - len(done))]
    for w in tqdm(todo, desc="prisma"):
        seg = segments[w["segment_id"]]
        if w["language"] not in C.PRISMA_LANGS:
            row = {"prisma_text": None, "prisma_status": f"unsupported_language_{w['language']}"}
        else:
            row = transcribe(seg["audio_path"], w["language"], key)
        append_jsonl(CACHE, {"segment_id": w["segment_id"], **row})
    rows = read_jsonl(CACHE)
    ok = sum(r["prisma_status"] == "ok" for r in rows)
    print(f"prisma: {ok}/{len(rows)} clips transcribed")
    return rows
