"""Optional CPU measurements against a trusted local benchmark checkout."""

import argparse
import sys
import hashlib
import random
import time
import json
from pathlib import Path
import platform


def main():
    p = argparse.ArgumentParser()
    p.add_argument("benchmark", type=Path)
    p.add_argument("run", type=Path)
    args = p.parse_args()
    sys.path.insert(0, str(args.benchmark.resolve()))
    import torch
    import numpy as np
    from networks import network
    from train import load

    torch.set_num_threads(1)
    results = {}
    with torch.inference_mode():
        for dataset in ("breastmnist", "pneumoniamnist"):
            x = load(dataset)[2][0]
            models, timings, hashes = {}, {}, {}
            for arch in ("cnn", "residual", "dense", "mbconv"):
                model = network(arch)
                w = args.run / dataset / (arch + "-42.pt")
                model.load_state_dict(
                    torch.load(w, map_location="cpu", weights_only=True)
                )
                models[arch] = model.eval()
                timings[arch] = []
                hashes[arch] = hashlib.sha256(w.read_bytes()).hexdigest()
            rng = random.Random(42)
            order = list(models)
            for i in range(550):
                j = i % len(x)
                batch = x[j : j + 1]
                rng.shuffle(order)
                for arch in order:
                    model = models[arch]
                    start = time.perf_counter_ns()
                    result = model(batch)
                    elapsed = (time.perf_counter_ns() - start) / 1e6
                    if not torch.isfinite(result).all():
                        raise ValueError("Nonfinite output")
                    if i >= 50:
                        timings[arch].append(round(elapsed, 6))
            for arch, model in models.items():
                samples = timings[arch]
                results[dataset + "/" + arch] = dict(
                    weights_sha256=hashes[arch],
                    parameters=sum(t.numel() for t in model.parameters()),
                    p50_ms=float(np.median(samples)),
                    p95_ms=float(np.quantile(samples, 0.95)),
                    samples_ms=samples,
                )
    print(
        json.dumps(
            dict(
                platform=platform.system(),
                machine=platform.machine(),
                torch=str(torch.__version__),
                seed=42,
                threads=1,
                batch=1,
                results=results,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
