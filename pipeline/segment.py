"""Stage 2 — Segment long recordings into single-speaker utterances.

1. VAD (Silero) finds where anyone is speaking.
2. Diarization (pyannote) says WHO speaks when — only for long single-channel
   tracks; stereo tracks that were split by channel already have one speaker each.
3. Speech is intersected with each speaker's turns, pieces of the same speaker
   separated by short pauses are merged, and anything longer than MAX_SEG_S is
   cut at its quietest point, so clips end in pauses rather than mid-word.
4. Clips overlapped by another speaker are measured and flagged, not silently kept.
"""
import os

import numpy as np
from tqdm import tqdm

from . import config as C
from .utils import frame_energy, read_jsonl, read_wav, write_jsonl, write_wav

Interval = tuple[float, float]


# ---------------- pure interval logic (tested without models) ----------------

def intersect(a: list[Interval], b: list[Interval]) -> list[Interval]:
    out, i, j = [], 0, 0
    while i < len(a) and j < len(b):
        s, e = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if e > s:
            out.append((s, e))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def overlap_seconds(seg: Interval, others: list[Interval]) -> float:
    return sum(max(0.0, min(seg[1], e) - max(seg[0], s)) for s, e in others)


def merge_turns(pieces: list[tuple[float, float, str]], max_gap: float, max_len: float):
    """Join consecutive pieces of the same speaker if the pause is short and
    nobody else spoke in between. `pieces` must be sorted by start time."""
    merged: list[list] = []
    for s, e, spk in pieces:
        if merged and merged[-1][2] == spk and s - merged[-1][1] <= max_gap and e - merged[-1][0] <= max_len:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e, spk])
    return [tuple(m) for m in merged]


def split_long(s: float, e: float, audio: np.ndarray, sr: int) -> list[Interval]:
    """Cut an interval longer than MAX_SEG_S at the lowest-energy frame,
    keeping every piece at least MIN_SPLIT_S long."""
    out = []
    while e - s > C.MAX_SEG_S:
        lo, hi = s + C.MIN_SPLIT_S, min(s + C.MAX_SEG_S, e - C.MIN_SPLIT_S)
        if hi <= lo:
            cut = s + C.MAX_SEG_S
        else:
            win = audio[int(lo * sr):int(hi * sr)]
            en = frame_energy(win, sr)
            cut = lo + float(np.argmin(en)) * 0.010 + 0.0125   # 10 ms hop, centre of 25 ms frame
        out.append((s, cut))
        s = cut
    out.append((s, e))
    return out


def background_noise(audio: np.ndarray, sr: int, speech: list[Interval]) -> float:
    """Mean power of the non-speech parts of a track (used for SNR).
    Falls back to the quietest 5% of frames when there is almost no silence."""
    mask = np.ones(len(audio), dtype=bool)
    for s, e in speech:
        mask[int(s * sr):int(e * sr)] = False
    if mask.sum() >= 0.5 * sr:
        return float(np.mean(frame_energy(audio[mask], sr)))
    return float(np.percentile(frame_energy(audio, sr), 5))


# ---------------- models ----------------

_vad = None
_diar = None


def vad_intervals(audio: np.ndarray, sr: int) -> list[Interval]:
    global _vad
    import torch
    from silero_vad import get_speech_timestamps, load_silero_vad
    if _vad is None:
        _vad = load_silero_vad(onnx=True)   # ONNX: works with any torch version
    ts = get_speech_timestamps(
        torch.from_numpy(audio), _vad, sampling_rate=sr, threshold=C.VAD_THRESHOLD,
        min_speech_duration_ms=C.VAD_MIN_SPEECH_MS, min_silence_duration_ms=C.VAD_MIN_SILENCE_MS,
        speech_pad_ms=C.VAD_PAD_MS,
    )
    return [(t["start"] / sr, t["end"] / sr) for t in ts]


def _load_diarizer():
    import torch
    from pyannote.audio import Pipeline
    token = os.getenv("HF_TOKEN")
    last = None
    for name in (C.DIARIZATION_MODEL, "pyannote/speaker-diarization-community-1"):
        try:
            try:
                pipe = Pipeline.from_pretrained(name, token=token)
            except TypeError:                       # older pyannote versions
                pipe = Pipeline.from_pretrained(name, use_auth_token=token)
            if pipe is not None:
                if torch.backends.mps.is_available():
                    pipe.to(torch.device("mps"))    # Apple GPU
                print(f"\n[diarization] using {name}")
                return pipe
        except Exception as ex:
            last = ex
    raise RuntimeError(f"no diarization model accessible (accept its terms on huggingface.co): {last}")


def diarize(audio: np.ndarray, sr: int):
    """Returns {speaker_label: [intervals]} or None if pyannote is unavailable."""
    global _diar
    if _diar is False:
        return None
    import torch
    try:
        if _diar is None:
            _diar = _load_diarizer()
        inp = {"waveform": torch.from_numpy(audio)[None, :], "sample_rate": sr}
        try:
            out = _diar(inp)
        except Exception:                            # some ops are missing on the Apple GPU
            _diar.to(torch.device("cpu"))
            out = _diar(inp)
        ann = getattr(out, "speaker_diarization", out)   # pyannote 4.x wraps the result
        turns: dict[str, list[Interval]] = {}
        for turn, _, spk in ann.itertracks(yield_label=True):
            turns.setdefault(spk, []).append((float(turn.start), float(turn.end)))
        return turns
    except Exception as ex:                          # keep the pipeline running without it
        print(f"\n[diarization disabled] {type(ex).__name__}: {ex}")
        _diar = False
        return None


# ---------------- stage ----------------

def run() -> list[dict]:
    tracks = read_jsonl(C.WORK_DIR / "tracks.jsonl")
    segments, dropped = [], {"too_short": 0, "no_speech_tracks": 0}
    for t in tqdm(tracks, desc="segment"):
        audio, sr = read_wav(t["track_path"])
        speech = vad_intervals(audio, sr)
        if not speech:
            dropped["no_speech_tracks"] += 1
            continue
        noise_power = background_noise(audio, sr, speech)

        method, turns = "single_speaker", None
        if t["channel_mode"] == "split_speakers":
            method = "stereo_channel"
        elif t["duration_s"] > C.LONG_TRACK_S:
            turns = diarize(audio, sr)
            method = "pyannote" if turns else "single_speaker_fallback"

        if turns:
            pieces = []
            for spk, ivs in turns.items():
                for s, e in intersect(speech, sorted(ivs)):
                    pieces.append((s, e, spk))
            pieces.sort()
        else:
            pieces = [(s, e, "SPEAKER_00") for s, e in speech]

        merged = merge_turns(pieces, C.MERGE_GAP_S, C.MAX_SEG_S)
        n = 0
        for s, e, spk in merged:
            for a, b in split_long(s, e, audio, sr):
                if b - a < C.MIN_SEG_S:
                    dropped["too_short"] += 1
                    continue
                others = [iv for k, ivs in (turns or {}).items() if k != spk for iv in ivs]
                ov = overlap_seconds((a, b), others) / (b - a) if others else 0.0
                n += 1
                spk_short = spk.replace("SPEAKER_", "spk")
                seg_id = f"{t['track_id']}_{spk_short}_{n:04d}"
                path = C.SEG_DIR / f"{seg_id}.wav"
                write_wav(path, audio[int(a * sr):int(b * sr)], sr)
                segments.append({
                    "segment_id": seg_id,
                    "audio_path": str(path),
                    "track_id": t["track_id"],
                    "source_file": t["source_file"],
                    "source_channel": t["source_channel"],
                    "start_s": round(a, 3),
                    "end_s": round(b, 3),
                    "duration_s": round(b - a, 3),
                    "speaker_id": f"{t['track_id']}_{spk_short}",
                    "segmentation_method": method,
                    "overlap_ratio": round(min(ov, 1.0), 3),
                    "track_noise_power": noise_power,
                    "orig_sample_rate": t["orig_sample_rate"],
                    "orig_channels": t["orig_channels"],
                    "orig_bit_depth": t["orig_bit_depth"],
                    "channel_mode": t["channel_mode"],
                })
    write_jsonl(C.WORK_DIR / "segments.jsonl", segments)
    total = sum(s["duration_s"] for s in segments) / 60
    print(f"segment: {len(segments)} clips, {total:.1f} min of speech, dropped {dropped}")
    return segments
