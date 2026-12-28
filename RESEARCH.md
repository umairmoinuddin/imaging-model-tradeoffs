# Does a passing p95 hide a slow window?

Three chest models fit the 0.35 ms budget across 500 measurements each. **None fit in every consecutive window of 100.** I’d repeat the run on the target machine before selecting a model. This tests runtime variability only.

![Three of four chest models passed pooled p95, zero passed all five windows.](finding.svg)

**Reproducible experiment.** Use all 4,000 ordered [CPU timings](cpu.json) from [the original harness](measure.py). Compare the pooled p95 baseline with five disjoint 100-call windows for each model and dataset. Require p95 ≤ 0.35 ms in every window for the stricter screen. Both use linear interpolation before rounding. This is an exploratory comparison on a single ARM64 run, batch one, one thread, after 50 warmups.

**Measured failures.** In the first chest window the Dense, MBConv and Residual p95s reached 0.680, 0.634 and 0.704 ms. Each passed the next four windows. The chest CNN failed all five. On breast ultrasound, the same three non-CNN models passed every window. Using windows of 50, 100 and 250 calls changes the chest pass count to 0, 0 and 1 respectively. The result depends on the window definition. These windows share a host and cannot identify the cause.

**Architectural decision.** Keep the pooled comparison in the explorer and audit consecutive bursts separately. A stricter screen can reject a useful model. Latency alone does not establish external accuracy or suitability for clinical use.

**Next experiment.** Repeat on separate process starts with randomized dataset order and host load recorded. Require the nominated model to meet the same window budget across three fresh runs before further performance evaluation.

## Reproduce locally

From the repository root with Python 3.12, run the following offline checks. The new study uses only the standard library.

```sh
python3 -B evidence.py
python3 -B -m unittest -v test_evidence
python3 -B figure.py > reproduced.svg
cmp reproduced.svg finding.svg
```

[Source code](evidence.py) · [Saved results](evidence.json) · [Chart generator](figure.py) · [Tests](test_evidence.py)

**Deployment evidence.** Local rescoring of recorded measurements without new inference. The regression suite uses deterministic graders to compare regenerated outputs with the recorded results and chart. A failed comparison requires investigation before replacing either artifact. This AI-assisted follow-up tests the published example. It involves no live patient system, model judge or clinical deployment.
