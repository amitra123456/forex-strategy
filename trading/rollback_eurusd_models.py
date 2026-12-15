"""
Instant Model Rollback Script for EUR/USD (ANT_FOREX)
Restores original production model weights from the immutable pre-deployment backup.
Usage:
    python trading/rollback_eurusd_models.py
"""

import sys
import shutil
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKUP_DIR = PROJECT_ROOT / "models" / "archive" / "pre_streamlined_eurusd_20260928"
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

def execute_rollback():
    print("=" * 80)
    print("RESTORE INITIALIZED: ROLLBACK EUR/USD MODELS TO ORIGINAL PRODUCTION BASELINE")
    print(f"Backup Source: {BACKUP_DIR}")
    print("=" * 80)

    if not MANIFEST_FILE.exists():
        print(f"ERROR: Backup manifest not found at {MANIFEST_FILE}")
        sys.exit(1)

    with open(MANIFEST_FILE, "r") as f:
        manifest = json.load(f)

    files_restored = 0
    for fname, meta in manifest.get("files", {}).items():
        src = BACKUP_DIR / fname
        dst = MODEL_DIR / fname

        if not src.exists():
            print(f"ERROR: Missing backup file: {src}")
            sys.exit(1)

        src_hash = compute_sha256(src)
        if src_hash != meta["sha256"]:
            print(f"ERROR: Checksum mismatch on backup file {src}! Expected {meta['sha256']}, got {src_hash}")
            sys.exit(1)

        # Restore file
        shutil.copy2(src, dst)
        dst_hash = compute_sha256(dst)

        if dst_hash != meta["sha256"]:
            print(f"ERROR: Restore verification failed for {dst}!")
            sys.exit(1)

        log_event(f"Restored {fname} (SHA256: {dst_hash[:12]}..., Size: {meta['size_bytes']:,} bytes)")
        files_restored += 1

    log_event(f"SUCCESS: {files_restored} EUR/USD models successfully restored to pre-deployment baseline.")
    print("=" * 80)
    print("Model rollback complete. The execution loop will automatically pick up restored weights.")
    print("=" * 80)

if __name__ == "__main__":
    execute_rollback()
