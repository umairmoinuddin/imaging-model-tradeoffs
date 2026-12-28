"""Rescore stored ARM64 timings without running inference."""
import json
import math
from pathlib import Path

ROOT = Path(__file__).parent
BUDGET = 0.35


def p95(values):
    if not values or any(not math.isfinite(x) or x <= 0 for x in values):
        raise ValueError("Expected finite positive milliseconds")
    ordered = sorted(values)
    pos = (len(values) - 1) * 0.95
    a = int(pos)
    return ordered[a] + (ordered[math.ceil(pos)] - ordered[a]) * (pos - a)


def measure(values, size=100):
    if len(values) != 500 or size <= 0 or len(values) % size:
        raise ValueError("Expected 500 timings in complete windows")
    windows = [p95(values[i:i+size]) for i in range(0, len(values), size)]
    return dict(pooled_ms=round(p95(values), 6), pooled_pass=p95(values) <= BUDGET,
                windows_ms=[round(x, 6) for x in windows],
                violations=sum(x > BUDGET for x in windows), all_pass=max(windows) <= BUDGET)


def run():
    data = json.loads((ROOT / "cpu.json").read_text())
    result = {}
    for name, row in data["results"].items():
        values = row["samples_ms"]
        if not math.isclose(p95(values), row["p95_ms"]):
            raise ValueError("Recorded p95 mismatch")
        result[name] = {str(k): measure(values, k) for k in (50, 100, 250)}
    return dict(budget_ms=BUDGET, primary_window=100, models=result)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
