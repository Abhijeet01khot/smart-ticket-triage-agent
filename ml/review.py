"""Create a local review sheet for the proposed scenario labels."""
import csv

from .data import read, scenarios
from .fetch import ROOT

HEADER = ["group_id", "split", "text", "category", "priority", "reviewed"]


def _write_rows(handle, existing):
    writer = csv.writer(handle)
    for row in scenarios():
        if (row.group, row.text) not in existing:
            writer.writerow([row.group, row.split, row.text, row.category, row.priority, "false"])


def export(path):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x", encoding="utf-8-sig", newline="") as handle:
        csv.writer(handle).writerow(HEADER)
        _write_rows(handle, set())


def append_missing(path):
    rows = list(read(path))
    if not rows or list(rows[0]) != HEADER:
        raise ValueError("Expected a review sheet created by ml.review.")
    existing = {(row["group_id"], row["text"]) for row in rows}
    if not path.read_bytes().endswith((b"\n", b"\r")):
        raise ValueError("The review sheet must end with a newline.")
    with path.open("a", encoding="utf-8", newline="") as handle:
        _write_rows(handle, existing)


if __name__ == "__main__":
    destination = ROOT / "data/reviews/scenarios.csv"
    if destination.exists():
        append_missing(destination)
        print(f"Preserved existing reviews and added any missing scenarios at {destination}")
    else:
        export(destination)
        print(f"Review sheet created at {destination}")
