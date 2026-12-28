# Choosing an imaging model under a latency budget

[![Three models fit a 0.35 ms budget. CNN 0.428 ms, Dense 0.343 ms, Residual 0.274 ms, MBConv 0.265 ms. The CNN has the highest mean AUROC but misses the cutoff. Research only.](story.png)](https://umairmoinuddin.github.io/imaging-model-tradeoffs/)

[Explore model latency and quality](https://umairmoinuddin.github.io/imaging-model-tradeoffs/) · [Project walkthroughs](https://github.com/umairmoinuddin/umairmoinuddin/blob/main/PROJECTS.md)

**Model evaluation · Inference benchmarking · Latency budgets**

Adjust the latency budget to compare measured CPU performance and model quality. The explorer uses recorded aggregate results for research only.

Which model would I investigate next if I had 0.35 ms for a CPU forward pass? On this machine the chest X-ray CNN had the highest mean AUROC, but its 95th-percentile runtime exceeded that budget. Three alternatives fit. None has enough evidence here for clinical use.

| Chest X-ray · PneumoniaMNIST | Breast ultrasound · BreastMNIST |
|:---:|:---:|
| <img src="images/pneumoniamnist-test-0.png" width="246" alt="Chest radiograph from PneumoniaMNIST"> | <img src="images/breastmnist-test-0.png" width="246" alt="Breast ultrasound from BreastMNIST"> |
| CNN AUROC · 0.960 internal → 0.571 external | CNN AUROC · 0.835 internal → 0.661 external |

Both images are test example 0 from the respective 64 × 64 [MedMNIST archives](https://zenodo.org/records/10519652), enlarged for display. The scores summarize whole cohorts for the seed-42 CNN. They are not predictions for these images. Research use only.

Images by [Yang et al.](https://doi.org/10.1038/s41597-022-01721-8) from [Kermany et al.](https://doi.org/10.1016/j.cell.2018.02.010) and [Al-Dhabyani et al.](https://doi.org/10.1016/j.dib.2019.104863) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [Archive metadata](https://github.com/MedMNIST/MedMNIST/blob/main/medmnist/info.py). Lossless PNG export without enhancement.

![Mean AUROC against p95 inference time for four chest X-ray classifiers](preview.png)

**[Download the offline explorer](https://github.com/umairmoinuddin/imaging-model-tradeoffs/raw/refs/heads/main/explorer.html)** and open it locally. Change the dataset, latency ceiling and hypothetical hourly CPU price. The chart and explorer use aggregate measurements. No uploads or external service calls.

## My engineering decisions

- **Design** — I designed a model comparison that weighs ranking quality against a 0.35 ms CPU inference budget.
- **Implementation** — I implemented the [timing experiment](measure.py) and checked latency across five consecutive windows of 100 measurements.
- **AI assistance** — I used AI to help develop the timing protocol and interactive comparison.
- **What failed** — Three chest models met the pooled p95 budget. [None met it in every window](RESEARCH.md).
- **Before production** — I’d repeat the benchmark on target hardware under concurrent load and include preprocessing and queue time. This remains a research comparison.

## Does a passing p95 hide a slow window?

Three chest models fit the 0.35 ms budget across 500 measurements each. **None fit in every consecutive window of 100.** I’d repeat the run on the target machine before selecting a model. This tests runtime variability only.

[![Three of four chest models passed pooled p95, zero passed all five windows.](finding.svg)](RESEARCH.md)

[Source code](evidence.py) · [Results](evidence.json) · [Regression tests](test_evidence.py) · [Reproduce the experiment](RESEARCH.md)

## What I measured

I reused the architecture definitions, trained weights, dataset loader and prior three-seed results from [my medical imaging benchmark](https://github.com/umairmoinuddin/medical-imaging-inference-benchmark/tree/00e43befa95fce4129e2d76a3f7664f652509157). For each task, I timed the four seed-42 checkpoints in randomized order on one CPU thread, with batch size one. I excluded 50 warmups per model and saved 500 observations per combination. Input images were preloaded. Latencies exclude loading, preprocessing, network traffic and queuing. They measure the local machine, not Snowflake serving performance.

| Chest X-ray model | Mean AUROC | p95 ms | Parameters | Calibrated Brier |
| --- | ---: | ---: | ---: | ---: |
| CNN | 0.965 | 0.428 | 41,013 | 0.106 |
| Residual | 0.961 | 0.274 | 32,037 | 0.127 |
| Dense | 0.962 | 0.343 | 25,957 | 0.114 |
| MBConv | 0.961 | 0.265 | 17,949 | 0.119 |

- **Quality and uncertainty.** The explorer uses paired bootstrap intervals for AUROC differences against logistic regression. The ultrasound Dense model led on mean AUROC, but its interval includes zero. These are image-level comparisons on a fixed split. Patient independence is unverified.
- **Calibration and customization.** Validation-fitted calibration reduced chest CNN Brier loss from 0.130 to 0.106 but increased Dense loss from 0.085 to 0.114. Lower is better. Re-evaluate calibration after changing the target population.
- **Cost and speed.** The explorer uses mean elapsed time for illustrative serial CPU cost. The p95 limit is a separate constraint. Neither predicts a cloud bill.
- **External evidence.** The seed-42 chest CNN scored 0.960 internally and 0.571 externally. The ultrasound CNN fell from 0.835 to 0.661. The external cohorts differ in population, evaluation unit or label definition. Do not extrapolate those results to other architectures.
- **Privacy and deployment.** This repository includes aggregate model results and CPU timings. It includes only two public MedMNIST example images. External scans, trained weights and patient identifiers are excluded. Before considering deployment, require independent target-site testing, patient-level separation, subgroup review and operational load testing.

## Reproduce

Python 3.10+ suffices to rebuild the explorer and [Snowflake-compatible worksheet](compare.sql). Run the single SELECT in a sandbox warehouse to inspect the eight aggregate results. Compute may incur charges.

    python compare.py
    python -m unittest -v

For new CPU timings, follow the linked benchmark's screened training instructions first. From this folder use the benchmark's Python environment and trusted local checkout.

    python measure.py ../medical-imaging-inference-benchmark ../medical-imaging-inference-benchmark/runs/screened > new-cpu.json

Keep new measurements separate until you verify dataset, weights and software versions and refresh the associated quality reports. Timing order uses a fixed seed. Runtime is machine-dependent.

[Performance and confidence intervals](performance.csv) · [Timing samples and checkpoint hashes](cpu.json) · [External comparisons](external.json) · [Data sources, methods and licenses](https://github.com/umairmoinuddin/medical-imaging-inference-benchmark/blob/main/DATA.md)

## Inspiration

Ben O’Mahony’s [Inside AI Models](https://www.oreilly.com/live-events/inside-ai-models-with-ben-omahony/0642572464646/0642572464639/) frames model choice around workload trade-offs. The timing protocol, four-objective Pareto comparison and sensitivity explorer are my independent, AI-assisted application of that idea. Research only. No clinical recommendation or course materials.

## When faster throughput means a longer wait

On the same seed-42 chest checkpoint, I randomized execution order and collected 200 timed batches per mode after 20 warmups on one ARM64 CPU thread. [The results](optimized.json) include p50, p95 and p99 batch times plus the largest absolute probability change on each screened split.

| Variant | Batch | Images/s | Batch p95 ms | Chest AUROC |
|---|---:|---:|---:|---:|
| Original | 1 | 2,577 | 0.466 | 0.96011 |
| Fused convolution and batch normalization | 1 | 2,810 | 0.439 | 0.96011 |
| Fused | 8 | 3,272 | 2.715 | 0.96011 |
| Fused with INT8 linear head | 8 | 3,206 | 2.912 | 0.96009 |

For a batch job I would test the fused batch of eight next. For individual interactive requests I would start with fused batch one. Quantizing the final linear layer alone slowed batch eight on this run. The convolution layers stayed in floating point. The earlier explorer uses a separate timing run.

Use `python evaluation.py` to check saved observations against illustrative engineering tolerances of 0.001 AUROC and 0.01 maximum probability change. External validation remains a separate concern. No optimized checkpoint has been clinically validated.

To reproduce in the original benchmark environment, run `python optimize.py ../medical-imaging-inference-benchmark ../medical-imaging-inference-benchmark/runs/screened_v3 > new-results.json`. Use the same trained checkpoints and screened test CSVs. Checkpoint hashes must match. The experimental path uses PyTorch 2.16.0, QNNPACK and the deprecated eager quantization API. This runtime warned that QNNPACK ignores reduce_range. Recheck numerics when changing backends.

[Compare the five project evaluations and remaining gaps](https://github.com/umairmoinuddin/applied-ai-evaluation-platform).
