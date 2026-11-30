import csv
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parent
SOURCE_FILES = ("config.py", "data.py", "model.py", "train.py", "utils.py", "runlog.py", "evaluate.py")
LEDGER_PATH = REPO / "ledger.jsonl"


def source_fingerprint():
    return {name: hashlib.sha256((REPO / name).read_bytes()).hexdigest()[:16]
            for name in SOURCE_FILES if (REPO / name).exists()}


def append_ledger(event, **fields):
    prev = ""
    if LEDGER_PATH.exists():
        lines = LEDGER_PATH.read_bytes().splitlines()
        if lines:
            prev = hashlib.sha256(lines[-1]).hexdigest()[:16]
    entry = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "event": event, "argv": sys.argv[1:],
             "source_sha256": source_fingerprint(), **fields, "prev": prev}
    with open(LEDGER_PATH, "a") as f:
        f.write(json.dumps(entry) + "\n")


class RunLogger:
    def __init__(self, out_dir, meta):
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        meta = {**meta, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "python": platform.python_version(),
                "torch": torch.__version__, "source_sha256": source_fingerprint()}
        (self.dir / "meta.json").write_text(json.dumps(meta, indent=2))
        self.csv_path = self.dir / "metrics.csv"

    def log(self, row):
        new_file = not self.csv_path.exists()
        with open(self.csv_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if new_file:
                writer.writeheader()
            writer.writerow(row)
