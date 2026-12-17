"""Check the 18 published comparison rows against exported validation metrics."""
import csv
import json
from decimal import Decimal
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCENARIOS = ("2", "4", "6")
METRICS = tuple(f"{group}_{metric}" for group, metric in product(
    ("basic", "advanced"), ("accuracy", "precision", "recall")))


def check(directory=ROOT):
    data = json.loads((directory / "validation.json").read_text(encoding="utf8"),
                      parse_float=Decimal)
    expected = set(product(SCENARIOS, METRICS))
    if set(data) != set(SCENARIOS) or any(set(m) != set(METRICS) for m in data.values()):
        raise ValueError("Unexpected validation schema")
    with (directory / "table7.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = row["tabs"], row["metric"]
            if key not in expected:
                raise ValueError(f"Duplicate or unknown row: {key}")
            expected.remove(key)
            raw = data[key[0]][key[1]]
            if not 0 <= raw <= 1:
                raise ValueError(f"Metric outside [0, 1]: {key}")
            percent = raw.quantize(Decimal("0.001")) * 100
            diff = percent - Decimal(row["paper_percent"])
            if (percent, diff) != (Decimal(row["ours_percent"]), Decimal(row["difference_pp"])):
                raise ValueError(f"Rounding or difference mismatch: {key}")
    if expected:
        raise ValueError(f"Missing rows: {sorted(expected)}")
    return data


if __name__ == "__main__":
    data = check()
    print("18/18 rows verified (rounded values and percentage-point differences)")
    for k in SCENARIOS:
        print(k, "tabs", *(f"{data[k][g + '_accuracy']:.1%}" for g in ("basic", "advanced")))
