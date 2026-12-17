"""Recompute the within-pair median improvement from anonymous timings."""
from collections import defaultdict
from csv import DictReader
from math import isfinite
from pathlib import Path
from statistics import median


def summarize(path):
    seen = defaultdict(set)
    gains = []
    with Path(path).open(encoding="utf-8", newline="") as f:
        for row in DictReader(f):
            clip, run = row["clip"], int(row["round"])
            if not clip or run in seen[clip]:
                raise ValueError("Missing clip or duplicate pair")
            seen[clip].add(run)
            before, after = float(row["serial_s"]), float(row["pipeline_s"])
            if not all(isfinite(v) and v > 0 for v in (before, after)):
                raise ValueError("Processing times must be finite and positive")
            gains.append(1 - after / before)
    if len(seen) != 7 or any(runs != {1, 2} for runs in seen.values()):
        raise ValueError("Expected two paired runs per clip on seven clips")
    return len(gains), sum(g > 0 for g in gains), median(gains)


if __name__ == "__main__":
    total, faster, delta = summarize(Path(__file__).with_suffix(".csv"))
    print(f"{faster}/{total} faster, median time reduction: {delta:.2%}")
