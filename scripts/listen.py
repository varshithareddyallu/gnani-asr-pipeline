"""Play random clips and print what the pipeline wrote for them (manual spot-check)."""
import json
import random
import subprocess
import sys

rows = [json.loads(line) for line in open("output/manifest.jsonl", encoding="utf-8")]
status = sys.argv[2] if len(sys.argv) > 2 else None          # e.g. accepted
if status:
    rows = [r for r in rows if r["status"] == status]
n = int(sys.argv[1]) if len(sys.argv) > 1 else 5
for r in random.sample(rows, min(n, len(rows))):
    print(f"\n{r['segment_id']}  {r['duration_s']}s  from {r['source_file']} "
          f"{r['start_s']}-{r['end_s']}s  lang={r['language']}  status={r['status']}")
    print("  TRANSCRIPT:", r["transcript"])
    subprocess.run(["afplay", r["audio_path"]])               # macOS audio player
    input("  press Enter for the next clip...")
