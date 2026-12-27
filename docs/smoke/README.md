# Historical real-model smoke run (not current verification)

These files come from one run of [`scripts/smoke_run.sh`](../../scripts/smoke_run.sh) with
the stock Ultralytics YOLO11n weights. They are committed so the numbers quoted in the
main README can be traced to an actual run.

| File | What it is |
| --- | --- |
| `run_summary.json` | The `run_summary.json` the CLI wrote (absolute paths replaced) |
| `log_head.jsonl` | First three and last two structured log lines from the same run |

## Reproduction status

The historical invocation used bundled samples whose per-image source attribution and
licenses remain unresolved. Do not rerun the legacy script on them, reuse them or
redistribute them until the rights are verified. The upgrade did not rerun this
historical dataset. Use only appropriately licensed civilian supply-only still images
for a new smoke run; see the main README.

## Environment of the recorded run (2026-12-21)

- CPU only: shared cloud VM, 4 vCPU Intel Xeon @ 2.30 GHz, no GPU
- Python 3.13.18, torch 2.16.0, ultralytics 8.4.251, Pillow 13.0.0
- Weights `yolo11n.pt` from the Ultralytics `v8.3.0` GitHub release,
  SHA-256 `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`
  (weights are never committed; `*.pt` is git-ignored)

## Result

98 of 98 images decoded, 84 with at least one detection, 181 detections in total at
confidence >= 0.25 (58 of them `person`). The detection counts were identical across
three runs. Wall time was 7.1 s in the recorded run; two other runs on the same shared
machine took 6.4 s and 15.7 s, so treat timing as indicative only.

What this does **not** show: accuracy. The sample images have no ground-truth labels in
this repository, so no precision/recall/mAP is claimed. The images are everyday scenes
(their file names follow COCO image ids with a Roboflow export suffix), not disaster
imagery, and the stock model only knows the 80 COCO classes.
