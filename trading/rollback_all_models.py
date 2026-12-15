"""
Universal Model Rollback Script (ANT_FOREX)
Restores original production model weights from the immutable pre-deployment backup.
Usage:
    python trading/rollback_all_models.py --all
    python trading/rollback_all_models.py --symbol GBPUSD
"""

import sys
import shutil
import hashlib
import json
import argparse
from pathlib import Path
from datetime import datetime, timezone

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKUP_DIR = PROJECT_ROOT / "models" / "archive" / "pre_streamlined_all_pairs_20260928"
MANIFEST_FILE = BACKUP_DIR / "backup_manifest.json"
MODEL_DIR = PROJECT_ROOT / "models"
LOG_FILE = PROJECT_ROOT / "logs" / "model_deployment_audit.log"
LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

def log_event(message: str):
    timestamp = datetime.now(timezone.utc).isoformat()
    entry = f"[{timestamp}] [ROLLBACK] {message}\n"
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(entry)
    print(f"  {message}")

def compute_sha256(filepath: Path) -> str:
    with open(filepath, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()

def execute_rollback(symbol: str = None, all_pairs: bool = False):
    print("=" * 85)
    print("RESTORE INITIALIZED: ROLLBACK MODELS TO ORIGINAL PRODUCTION BASELINE")
    print(f"Backup Source: {BACKUP_DIR}")
    print("=" * 85)

    if not MANIFEST_FILE.exists():
        print(f"ERROR: Backup manifest not found at {MANIFEST_FILE}")
        sys.exit(1)

    with open(MANIFEST_FILE, "r") as f:
        manifest = json.load(f)

    target_sym = symbol.upper() if symbol else None
    files_to_restore = []

    for fname, meta in manifest.get("files", {}).items():
        if all_pairs or (target_sym and meta.get("pair") == target_sym):
            files_to_restore.append((fname, meta))

    if not files_to_restore:
        print(f"No files matched criteria (symbol={symbol}, all={all_pairs})")
        return

    print(f"Targeting {len(files_to_restore)} model files for restoration...")
    restored_count = 0

    for fname, meta in files_to_restore:
        src = BACKUP_DIR / fname
        dst = MODEL_DIR / fname

        if not src.exists():
            print(f"ERROR: Missing backup file: {src}")
            sys.exit(1)

        src_hash = compute_sha256(src)
        if src_hash != meta["sha256"]:
            print(f"ERROR: Checksum mismatch on {src}! Expected {meta['sha256']}, got {src_hash}")
            sys.exit(1)

        shutil.copy2(src, dst)
        dst_hash = compute_sha256(dst)

        if dst_hash != meta["sha256"]:
            print(f"ERROR: Verification failed for restored {dst}!")
            sys.exit(1)

        log_event(f"Restored {fname} ({meta.get('pair')}) [SHA256: {dst_hash[:12]}...]")
        restored_count += 1

    log_event(f"SUCCESS: {restored_count} model files successfully restored to pre-deployment baseline.")
    print("=" * 85)
    print(f"Rollback complete ({restored_count} files restored).")
    print("=" * 85)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Universal Rollback Script")
    parser.add_argument("--symbol", type=str, help="Specific symbol to rollback (e.g. GBPUSD)")
    parser.add_argument("--all", action="store_true", help="Rollback all backed up models")
    args = parser.parse_args()

    if not args.symbol and not args.all:
        print("Please specify --symbol <PAIR> or --all")
        sys.exit(1)

    execute_rollback(symbol=args.symbol, all_pairs=args.all)
