"""Controlled CPU comparison. No test images or individual predictions are exported."""

import csv
import hashlib
import json
import platform
import random
import sys
import time
from pathlib import Path


def experiment(benchmark, run):
    sys.path.insert(0, str(benchmark.resolve()))
    import numpy as np
    import torch
    from sklearn.metrics import roc_auc_score
    from networks import network
    from train import load

    torch.set_num_threads(1)
    torch.backends.quantized.engine = "qnnpack"
    ref = json.loads(Path(__file__).with_name("external.json").read_text())
    result = {}
    with torch.inference_mode():
        for dataset in ("breastmnist", "pneumoniamnist"):
            folder = run / dataset
            path = folder / "cnn-42.pt"
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            evidence = ref[dataset + "/cnn"]
            if evidence["weights_sha256"] != digest:
                raise ValueError("Unexpected checkpoint")
            with (folder / "cnn-42.csv").open() as stream:
                ids = [int(row["test_index"]) for row in csv.DictReader(stream)]
            x, y = load(dataset)[2]
            x, y = x[ids], y[ids].numpy()
            net = network("cnn")
            net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            net.eval()
            fused = torch.ao.quantization.fuse_modules(
                net, [[f"features.{i}", f"features.{i + 1}"] for i in (0, 4, 8)]
            )
            quant = torch.ao.quantization.quantize_dynamic(
                fused, {torch.nn.Linear}, dtype=torch.qint8
            )
            if not isinstance(quant.head, torch.ao.nn.quantized.dynamic.Linear):
                raise RuntimeError("Expected quantized linear layer")
            models = {
                "baseline": (net, 1),
                "fused": (fused, 1),
                "batch8": (fused, 8),
                "int8_head": (quant, 8),
            }
            rng = random.Random(42)
            samples = {k: [] for k in models}
            order = list(models)
            for i in range(220):
                rng.shuffle(order)
                j = i * 8 % (len(x) - 7)
                for name in order:
                    model, b = models[name]
                    batch = x[j : j + b]
                    start = time.perf_counter_ns()
                    model(batch)
                    elapsed = (time.perf_counter_ns() - start) / 1e6
                    if i >= 20:
                        samples[name].append(elapsed)
            records = {}
            for name, (model, b) in models.items():
                p = torch.cat([model(chunk).sigmoid() for chunk in x.split(b)]).numpy()
                if name == "baseline":
                    base = p
                auc = float(roc_auc_score(y, p))
                if name == "baseline" and abs(auc - evidence["source"]) > 1e-5:
                    raise ValueError("Reference AUROC mismatch")
                records[name] = dict(
                    batch=b,
                    images=len(y),
                    auc=auc,
                    max_probability_delta=float(np.abs(p - base).max()),
                    images_per_second=round(1000 * b / np.mean(samples[name]), 2),
                    batch_ms={
                        str(k): round(float(np.percentile(samples[name], k)), 5)
                        for k in (50, 95, 99)
                    },
                )
            result[dataset] = records
    return dict(
        machine=platform.machine(),
        torch=str(torch.__version__),
        threads=1,
        warmups=20,
        repetitions=200,
        seed=42,
        results=result,
    )


if __name__ == "__main__":
    print(
        json.dumps(
            experiment(Path(sys.argv[1]), Path(sys.argv[2])), indent=2, allow_nan=False
        )
    )
