"""Stage 6 — Write the dataset.

output/manifest.jsonl        every clip with all metadata and its status (accepted / needs_review / rejected)
output/dataset/{train,dev,test}.jsonl
                             accepted clips only, split BY SPEAKER so no voice appears in two splits
output/needs_review.csv      the human-review queue, with the reasons and both transcripts
output/summary.json          hours, counts, language mix, top rejection/review reasons
output/run_config.json       thresholds and package versions used, for reproducibility
"""
import csv
import hashlib
import json
import platform
from collections import Counter
from importlib import metadata

from . import config as C
from .utils import write_jsonl

FIELD_ORDER = [
    "segment_id", "audio_path", "transcript", "transcript_normalized", "language", "status", "confidence",
    "duration_s", "sample_rate", "channels", "speaker_id",
    "source_file", "source_channel", "start_s", "end_s", "segmentation_method", "overlap_ratio",
    "lid_confidence", "lid_model", "lid_method", "speaker_main_language", "lid_top3",
    "whisper_lid_language", "whisper_lid_confidence", "code_mixed",
    "transcript_source", "whisper_text", "prisma_text", "agreement_cer", "agreement_wer",
    "whisper_avg_logprob", "whisper_no_speech_prob", "whisper_compression_ratio",
    "words_per_s", "chars_per_s", "repeat_ratio", "script_match", "snr_db", "clipping_ratio",
    "orig_sample_rate", "orig_channels", "orig_bit_depth", "channel_mode",
    "audio_md5", "cross_checker", "cross_check_tier", "mms_text", "cer_vs_whisper", "cer_vs_mms", "reject_reasons", "review_reasons", "quality_flags", "qa_sample",
]


def split_for(speaker_id: str) -> str:
    h = int(hashlib.md5(speaker_id.encode()).hexdigest(), 16) % 100 / 100
    edge = 0.0
    for name, ratio in C.SPLIT_RATIOS.items():
        edge += ratio
        if h < edge:
            return name
    return "train"


def _versions() -> dict:
    out = {"python": platform.python_version()}
    for pkg in ("numpy", "torch", "silero-vad", "pyannote.audio", "mlx-whisper", "requests"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def qa_selected(r: dict) -> bool:
    """Deterministic random quality-control sample of ACCEPTED clips (hash of the id),
    larger where no independent cross-check exists."""
    rate = C.QA_SAMPLE_RATE_UNVERIFIED if r["cross_check_tier"] in ("none", "uncalibrated") else C.QA_SAMPLE_RATE
    h = int(hashlib.md5(("qa" + r["segment_id"]).encode()).hexdigest(), 16) % 10000 / 10000
    return r["status"] == "accepted" and h < rate


def run(rows: list[dict]) -> dict:
    rows = [{k: r.get(k) for k in FIELD_ORDER} for r in rows]
    for r in rows:
        r["qa_sample"] = qa_selected(r)
    for r in rows:
        r["split"] = split_for(r["speaker_id"]) if r["status"] == "accepted" else None
    write_jsonl(C.OUT_DIR / "manifest.jsonl", rows)

    for name in C.SPLIT_RATIOS:
        write_jsonl(C.OUT_DIR / "dataset" / f"{name}.jsonl",
                    [{k: r[k] for k in ("segment_id", "audio_path", "transcript", "transcript_normalized", "language",
                                        "duration_s", "speaker_id", "confidence")}
                     for r in rows if r["split"] == name])

    review = [r for r in rows if r["status"] == "needs_review" or r["qa_sample"]]
    review.sort(key=lambda r: r["confidence"], reverse=True)      # easiest fixes first
    with open(C.OUT_DIR / "needs_review.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["segment_id", "queue", "audio_path", "language", "duration_s", "confidence",
                    "review_reasons", "transcript", "whisper_text", "prisma_text", "corrected_transcript"])
        for r in review:
            w.writerow([r["segment_id"], "qa_sample" if r["qa_sample"] else "review", r["audio_path"], r["language"], r["duration_s"], r["confidence"],
                        "; ".join(r["review_reasons"]) or "random quality check of an accepted clip", r["transcript"], r["whisper_text"], r["prisma_text"], ""])

    hours = lambda rs: round(sum(r["duration_s"] for r in rs) / 3600, 3)
    by_status = {s: [r for r in rows if r["status"] == s] for s in ("accepted", "needs_review", "rejected")}
    summary = {
        "clips": len(rows),
        "speech_hours": hours(rows),
        "by_status": {s: {"clips": len(rs), "hours": hours(rs)} for s, rs in by_status.items()},
        "accepted_hours_by_language": {
            lang: round(sum(r["duration_s"] for r in by_status["accepted"] if r["language"] == lang) / 3600, 3)
            for lang in sorted({r["language"] for r in by_status["accepted"]})},
        "clips_by_language": dict(Counter(r["language"] for r in rows).most_common()),
        "accepted_by_split": dict(Counter(r["split"] for r in by_status["accepted"])),
        "human_workload": {
            "needs_review_clips": len(by_status["needs_review"]),
            "qa_sample_clips": sum(r["qa_sample"] for r in rows),
            "share_of_clips_pct": round(100 * (len(by_status["needs_review"]) + sum(r["qa_sample"] for r in rows)) / len(rows), 1),
        },
        "cross_checker_by_language": dict(sorted({r["language"]: f'{r["cross_checker"]} ({r["cross_check_tier"]})' for r in rows}.items())),
        "speakers": len({r["speaker_id"] for r in rows}),
        "top_reject_reasons": dict(Counter(x for r in rows for x in r["reject_reasons"]).most_common(10)),
        "top_review_reasons": dict(Counter(x for r in rows for x in r["review_reasons"]).most_common(10)),
        "transcript_source": dict(Counter(r["transcript_source"] for r in rows)),
        "duration_s": {"min": min(r["duration_s"] for r in rows), "max": max(r["duration_s"] for r in rows),
                       "mean": round(sum(r["duration_s"] for r in rows) / len(rows), 2)},
    }
    with open(C.OUT_DIR / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    cfg = {k: v for k, v in vars(C).items() if k.isupper()}
    cfg = {k: (str(v) if not isinstance(v, (int, float, str, list, dict, bool, type(None))) else v)
           for k, v in cfg.items()}
    with open(C.OUT_DIR / "run_config.json", "w", encoding="utf-8") as f:
        json.dump({"config": cfg, "versions": _versions()}, f, indent=2, default=str)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary
