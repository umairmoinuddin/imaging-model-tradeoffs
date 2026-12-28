"""Offline quality checks on frozen observations. Never promote a model."""

from compare import ROOT
import json


def assess():
    report = json.loads((ROOT / "optimized.json").read_text())
    external = json.loads((ROOT / "external.json").read_text())
    checks = {}
    metrics = {}
    for ds, n in [("breastmnist", 133), ("pneumoniamnist", 621)]:
        data = report["results"][ds]
        ref = external[ds + "/cnn"]
        for name, b in [("baseline", 1), ("fused", 1), ("batch8", 8), ("int8_head", 8)]:
            item = data[name]
            t = item["batch_ms"]
            checks[ds + "_" + name] = (
                item["batch"] == b
                and item["images"] == n
                and 0 < t["50"] <= t["95"] <= t["99"]
                and item["images_per_second"] > 0
                and abs(item["auc"] - ref["source"]) <= 0.001
                and 0 <= item["max_probability_delta"] <= 0.01
            )
        metrics[ds + "_throughput_ratio"] = round(
            data["batch8"]["images_per_second"] / data["baseline"]["images_per_second"],
            3,
        )
        metrics[ds + "_batch_p95_ms"] = data["batch8"]["batch_ms"]["95"]
        metrics[ds + "_external_auc_drop"] = round(ref["source"] - ref["external"], 4)
    return dict(checks=checks, metrics=metrics)


if __name__ == "__main__":
    result = assess()
    print(json.dumps(result, indent=2))
    raise SystemExit(not all(result["checks"].values()))
