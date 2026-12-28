"""Rebuild the offline explorer and Snowflake query from aggregate research data."""

import base64
import csv
import math
import json
from pathlib import Path

ROOT = Path(__file__).parent


def dominates(a, b):
    x = (-a["auc"], a["p95"], a["cal_brier"], a["parameters"])
    y = (-b["auc"], b["p95"], b["cal_brier"], b["parameters"])
    return all(i <= j for i, j in zip(x, y)) and x != y


def evidence(key, timing, external):
    if key not in external:
        return "No external result"
    item = external[key]
    if timing["weights_sha256"] != item["weights_sha256"]:
        raise ValueError("Checkpoint mismatch")
    return (
        "External decline"
        if item["external"] < item["source"]
        else "Review external evidence"
    )


def rows():
    timing = json.loads((ROOT / "cpu.json").read_text())["results"]
    ext = json.loads((ROOT / "external.json").read_text())
    out = []
    with (ROOT / "performance.csv").open() as stream:
        for r in csv.DictReader(stream):
            key = r["dataset"] + "/" + r["architecture"]
            t = timing[key]
            out.append(
                dict(
                    dataset=r["dataset"],
                    model=r["architecture"],
                    p95=t["p95_ms"],
                    mean=math.fsum(t["samples_ms"]) / len(t["samples_ms"]),
                    parameters=t["parameters"],
                    evidence=evidence(key, t, ext),
                    **{
                        k: float(r[k])
                        for k in (
                            "auc",
                            "lo",
                            "hi",
                            "raw_brier",
                            "cal_brier",
                            "score_change",
                        )
                    },
                )
            )
    for row in out:
        row["frontier"] = not any(
            dominates(a, row) for a in out if a["dataset"] == row["dataset"]
        )
    return out


def render(data):
    samples = {
        name: base64.b64encode(
            (ROOT / "images" / f"{name}-test-0.png").read_bytes()
        ).decode("ascii")
        for name in ("breastmnist", "pneumoniamnist")
    }
    return (
        (ROOT / "template.html")
        .read_text()
        .replace("/*IMAGES*/", json.dumps(samples))
        .replace("/*DATA*/", json.dumps(data, allow_nan=False).replace("<", "\\u003c"))
    )


def sql(data):
    selects = []
    for r in data:
        selects.append(
            "SELECT "
            + ", ".join(
                "'" + str(v).replace("'", "''") + "'" if isinstance(v, str) else str(v)
                for v in r.values()
            )
        )
    return (
        "WITH metrics ("
        + ", ".join(data[0])
        + ") AS (\n  "
        + "\n  UNION ALL ".join(selects)
        + "\n)\nSELECT dataset, model, auc, p95, parameters, evidence, frontier,\n"
        "       CASE WHEN lo > 0 THEN 'ABOVE BASELINE' ELSE 'UNCERTAIN' END AS comparison\n"
        "FROM metrics ORDER BY dataset, auc DESC;\n"
    )


if __name__ == "__main__":
    data = rows()
    (ROOT / "explorer.html").write_text(render(data))
    (ROOT / "compare.sql").write_text(sql(data))
