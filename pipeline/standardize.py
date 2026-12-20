"""Stage 1 — Standardize.

Every input file becomes one or more 16 kHz, mono, 16-bit PCM "tracks".
Stereo files are inspected first:
  * two different speakers (agent / customer)  -> one track per channel (free speaker separation)
  * the same signal on both channels           -> mixed down to one track
  * one channel silent                         -> keep only the live channel
"""
import numpy as np
from tqdm import tqdm

from . import config as C
from .utils import ffprobe, load_audio, load_channels, rms_db, write_jsonl, write_wav


def classify_stereo(ch: np.ndarray) -> str:
    """Decide what a 2-channel file really contains."""
    levels = [rms_db(c) for c in ch]
    if min(levels) < C.SILENT_CHANNEL_DB:
        return "one_channel_silent"
    n = min(ch.shape[1], C.TARGET_SR * 120)          # first 2 minutes is enough to decide
    a, b = ch[0, :n], ch[1, :n]
    corr = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else 1.0
    return "duplicate_mono" if corr > C.STEREO_SAME_CORR else "split_speakers"


def run(limit: int | None = None) -> list[dict]:
    files = sorted(p for p in C.RAW_DIR.rglob("*") if p.suffix.lower() in C.AUDIO_EXTS)
    if limit:
        files = files[:limit]
    tracks = []
    for path in tqdm(files, desc="standardize"):
        info = ffprobe(path)
        base = path.stem
        common = {
            "source_file": str(path.relative_to(C.RAW_DIR)),
            "orig_codec": info["codec"],
            "orig_sample_rate": info["sample_rate"],
            "orig_channels": info["channels"],
            "orig_bit_depth": info["bit_depth"],
        }
        if info["channels"] >= 2:
            ch = load_channels(path, C.TARGET_SR, info["channels"])[:2]
            mode = classify_stereo(ch)
            if mode == "split_speakers":
                outs = [(f"{base}_ch{i}", ch[i], i) for i in range(2)]
            elif mode == "one_channel_silent":
                live = int(np.argmax([rms_db(c) for c in ch]))
                outs = [(base, ch[live], live)]
            else:
                outs = [(base, ch.mean(axis=0), None)]
        else:
            mode = "mono"
            outs = [(base, load_audio(path, C.TARGET_SR), None)]

        for track_id, audio, channel in outs:
            out_path = C.STD_DIR / f"{track_id}.wav"
            write_wav(out_path, audio, C.TARGET_SR)
            tracks.append({
                "track_id": track_id,
                "track_path": str(out_path),
                "source_channel": channel,
                "channel_mode": mode,
                "duration_s": round(len(audio) / C.TARGET_SR, 3),
                "clipping_ratio": round(float(np.mean(np.abs(audio) > 0.99)), 5),
                "level_dbfs": round(rms_db(audio), 1),
                **common,
            })
    write_jsonl(C.WORK_DIR / "tracks.jsonl", tracks)
    modes = {}
    for t in tracks:
        modes[t["channel_mode"]] = modes.get(t["channel_mode"], 0) + 1
    print(f"standardize: {len(files)} files -> {len(tracks)} tracks  {modes}")
    return tracks
