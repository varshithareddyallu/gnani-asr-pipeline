"""Human audit: listen to a fixed random sample of clips and judge each transcript.

    python scripts/audit.py 40            # any language
    python scripts/audit.py 20 kn,hi      # only languages the auditor speaks

Half the sample comes from auto-accepted clips (to measure how often the pipeline
accepts a wrong transcript) and half from the review queue (to measure how often
it sends a correct one to humans unnecessarily). Verdicts are saved to
audit/audit.csv after every clip, so you can stop and continue later.

Verdicts:  c = correct   m = minor errors (1-2 small mistakes)   w = wrong   s = skip
"""
import csv
import json
import random
import subprocess
import sys
from pathlib import Path

OUT = Path("audit/audit.csv")
n = int(sys.argv[1]) if len(sys.argv) > 1 else 40

rows = [json.loads(line) for line in open("output/manifest.jsonl", encoding="utf-8")]
if len(sys.argv) > 2:
    langs = set(sys.argv[2].split(","))
    rows = [r for r in rows if r["language"] in langs]
rng = random.Random(7)                                   # fixed sample -> reproducible audit
pools = {s: [r for r in rows if r["status"] == s] for s in ("accepted", "needs_review")}
sample = []
for s, pool in pools.items():
    sample += rng.sample(pool, min(n // 2, len(pool)))
rng.shuffle(sample)                                       # don't reveal the status while judging

done = set()
if OUT.exists():
    with open(OUT, encoding="utf-8") as f:
        done = {r["segment_id"] for r in csv.DictReader(f)}
OUT.parent.mkdir(exist_ok=True)       # outside output/, so a fresh pipeline run never deletes it
new_file = not OUT.exists()
f = open(OUT, "a", newline="", encoding="utf-8")
w = csv.writer(f)
if new_file:
    w.writerow(["segment_id", "status", "language", "transcript_source", "agreement_cer", "confidence", "verdict", "note"])

todo = [r for r in sample if r["segment_id"] not in done]
print(f"{len(todo)} clips to judge ({len(done)} already done). Status is hidden until you answer.\n")
for i, r in enumerate(todo, 1):
    print(f"[{i}/{len(todo)}] {r['segment_id']}  {r['duration_s']}s  lang={r['language']}")
    print("  TRANSCRIPT:", r["transcript"])
    while True:
        subprocess.run(["afplay", r["audio_path"]])
        v = input("  verdict  c=correct  m=minor errors  w=wrong  s=skip  r=replay : ").strip().lower()
        if v in {"c", "m", "w", "s"}:
            break
    note = input("  note (optional, Enter to skip): ").strip() if v in {"m", "w"} else ""
    w.writerow([r["segment_id"], r["status"], r["language"], r["transcript_source"],
                r["agreement_cer"], r["confidence"], v, note])
    f.flush()
    print(f"  -> pipeline had said: {r['status']}\n")
f.close()
print("Saved to audit/audit.csv — now run: python scripts/audit_report.py")
