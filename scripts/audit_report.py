"""Turn audit/audit.csv into the numbers that say how good the dataset is.

  auto-accept precision  share of auto-accepted clips a human judged usable (correct or minor errors)
  review hit rate        share of review-queue clips that really needed a human (wrong transcripts)
  by transcript source   Prisma vs Whisper
  by agreement           how often transcripts are usable at each Whisper-Prisma CER level,
                         which is how the AGREE_CER thresholds should be set
"""
import csv
import json
from collections import defaultdict

rows = [r for r in csv.DictReader(open("audit/audit.csv", encoding="utf-8")) if r["verdict"] != "s"]
# judge each audited clip against the pipeline's CURRENT decision, so the audit stays
# valid after thresholds are re-tuned (the decision at audit time is kept as status_at_audit)
current = {}
for line in open("output/manifest.jsonl", encoding="utf-8"):
    m = json.loads(line)
    current[m["segment_id"]] = m["status"]
for r in rows:
    r["status_at_audit"] = r["status"]
    r["status"] = current.get(r["segment_id"], r["status"])
usable = lambda rs: sum(r["verdict"] in ("c", "m") for r in rs)
pct = lambda a, b: round(100 * a / b, 1) if b else None


def block(rs):
    return {"judged": len(rs), "correct": sum(r["verdict"] == "c" for r in rs),
            "minor": sum(r["verdict"] == "m" for r in rs), "wrong": sum(r["verdict"] == "w" for r in rs),
            "usable_pct": pct(usable(rs), len(rs))}


acc = [r for r in rows if r["status"] == "accepted"]
rev = [r for r in rows if r["status"] == "needs_review"]
report = {
    "auto_accepted": block(acc),
    "needs_review": {**block(rev), "really_needed_human_pct": pct(sum(r["verdict"] == "w" for r in rev), len(rev))},
    "by_language": {l: block([r for r in rows if r["language"] == l]) for l in sorted({r["language"] for r in rows})},
    "by_transcript_source": {s: block([r for r in rows if r["transcript_source"] == s])
                             for s in sorted({r["transcript_source"] for r in rows})},
}
bands = defaultdict(list)
for r in rows:
    if r["agreement_cer"] not in ("", "None"):
        c = float(r["agreement_cer"])
        band = "<=0.15" if c <= 0.15 else "0.15-0.30" if c <= 0.30 else "0.30-0.50" if c <= 0.50 else ">0.50"
        bands[band].append(r)
report["by_whisper_prisma_cer"] = {b: block(rs) for b, rs in sorted(bands.items())}

json.dump(report, open("audit/audit_report.json", "w"), indent=2)
print(json.dumps(report, indent=2))
a = report["auto_accepted"]
print(f"\nAuto-accept precision: {a['usable_pct']}% of {a['judged']} auto-accepted clips were usable.")
