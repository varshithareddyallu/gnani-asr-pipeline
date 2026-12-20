"""Print format, duration, channels and sample rate of every audio file in data/raw."""
import json
import subprocess
from pathlib import Path

RAW = Path("data/raw")
EXTS = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".opus", ".aac", ".webm"}


def probe(path: Path) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json",
                          "-show_format", "-show_streams", str(path)], capture_output=True, text=True)
    info = json.loads(out.stdout or "{}")
    audio = next((s for s in info.get("streams", []) if s.get("codec_type") == "audio"), {})
    return {"file": str(path.relative_to(RAW)), "codec": audio.get("codec_name"),
            "sample_rate": int(audio.get("sample_rate", 0)), "channels": audio.get("channels"),
            "duration_s": round(float(info.get("format", {}).get("duration", 0)), 1),
            "size_mb": round(path.stat().st_size / 1e6, 2)}


rows = [probe(p) for p in sorted(p for p in RAW.rglob("*") if p.suffix.lower() in EXTS)]
for r in rows:
    print(f"{r['file']:<45} {r['codec']:<10} {r['sample_rate']:>6} Hz  ch={r['channels']}  "
          f"{r['duration_s']:>7} s  {r['size_mb']} MB")
print(f"\nFiles: {len(rows)}   Total: {sum(r['duration_s'] for r in rows) / 60:.1f} min")
print("Sample rates:", sorted({r["sample_rate"] for r in rows}))
print("Channels:", sorted({r["channels"] for r in rows}))
