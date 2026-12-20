"""Unlabelled conversational audio  ->  validated multilingual ASR dataset.

    python run_pipeline.py                      # everything
    python run_pipeline.py --limit-files 5      # quick test on the first 5 files
    python run_pipeline.py --from validate      # rerun only the later stages (earlier results are cached)
    python run_pipeline.py --prisma-limit 300   # cap Prisma API calls

Stages: standardize -> segment -> whisper -> prisma -> indic (MMS cross-check) -> validate (+ export)
"""
import argparse
import shutil
import time

from dotenv import load_dotenv

load_dotenv()   # reads HF_TOKEN and GNANI_API_KEY from .env

from pipeline import config as C                      # noqa: E402
from pipeline import export, indic_check, lid_whisper, prisma, segment, standardize, validate   # noqa: E402

STAGES = ["standardize", "segment", "whisper", "prisma", "indic", "validate"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", choices=STAGES, default="standardize")
    ap.add_argument("--limit-files", type=int, default=None, help="only the first N input files")
    ap.add_argument("--prisma-limit", type=int, default=None, help="max clips sent to Prisma")
    ap.add_argument("--skip-prisma", action="store_true")
    ap.add_argument("--skip-indic", action="store_true", help="no MMS cross-check (Whisper only)")
    args = ap.parse_args()

    run_from = STAGES.index(args.start)
    # a rerun from stage X clears what X and later stages produced, so nothing stale survives
    if run_from == 0:
        shutil.rmtree(C.OUT_DIR, ignore_errors=True)
    if run_from == 1:
        shutil.rmtree(C.SEG_DIR, ignore_errors=True)
    if run_from <= 2:
        (C.WORK_DIR / "whisper_cache.jsonl").unlink(missing_ok=True)
    if run_from <= 1:
        (C.WORK_DIR / "prisma_cache.jsonl").unlink(missing_ok=True)
        (C.WORK_DIR / "mms_cache.jsonl").unlink(missing_ok=True)
    t0 = time.time()
    if run_from <= 0:
        standardize.run(limit=args.limit_files)
    if run_from <= 1:
        segment.run()
    if run_from <= 2:
        lid_whisper.run()
    if run_from <= 3 and not args.skip_prisma:
        prisma.run(limit=args.prisma_limit)
    if run_from <= 4 and not args.skip_indic:
        indic_check.run()
    export.run(validate.run())
    print(f"\ndone in {(time.time() - t0) / 60:.1f} min -> output/")


if __name__ == "__main__":
    main()
