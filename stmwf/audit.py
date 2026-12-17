"""Validate an existing train/test row partition without reading sample contents."""
from numbers import Integral


def check_partition(train, test, size):
    if not isinstance(size, Integral) or isinstance(size, bool) or size < 2:
        raise ValueError("Invalid original row count")
    seen = set()
    counts = {}
    for label, indices in (("train", train), ("test", test)):
        rows = set()
        for idx in indices:
            if isinstance(idx, bool) or not isinstance(idx, Integral) or not 0 <= idx < size:
                raise ValueError(f"Invalid index in {label}")
            if idx in rows:
                raise ValueError(f"Duplicate index in {label}")
            if idx in seen:
                raise ValueError("Training and test rows overlap")
            rows.add(int(idx))
        if not rows:
            raise ValueError(f"Empty {label} set")
        counts[label] = len(rows)
        seen.update(rows)
    if len(seen) != size:
        raise ValueError("Rows missing from the partition")
    return counts


if __name__ == "__main__":
    print("Synthetic example:", check_partition([0, 2, 3, 4], [1], 5))
