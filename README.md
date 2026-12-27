# DRISHTI

**YOLO auto-labelling and review helper for disaster-response imagery.**

[![CI](https://github.com/KanavjeetS/DRISHTI---Disaster-Responsive-Intelligent-Simulator-Tracking-Interface/actions/workflows/ci.yml/badge.svg)](https://github.com/KanavjeetS/DRISHTI---Disaster-Responsive-Intelligent-Simulator-Tracking-Interface/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)
![License](https://img.shields.io/badge/license-MIT-green)

## The problem

Humanitarian logistics teams preparing civilian supply-photo datasets spend time
annotating ordinary objects, such as bottles, bags and other supplies. A pretrained
detector can propose first-pass labels when its output is easy to filter, check and
export for human review. Use only imagery with verified rights and a legitimate
civilian purpose.

DRISHTI does that first pass and the bookkeeping around it:

1. **Batch inference** over a folder tree with an Ultralytics YOLO model (CPU or GPU).
2. **Filtering** by global and per-class confidence thresholds, a class allow-list and a
   minimum box area, configured in TOML or on the command line.
3. **Export** to YOLO `.txt` labels and a COCO `instances` JSON, plus preview images and a
   run summary that lists every image that could not be read.
4. **Review** in a small local web page: boxes drawn over the original image, accept or
   reject each image, then export only the accepted labels.

It is an assistant for human labellers, not an autonomous disaster detector. See
[Limits](#limits) and [Roadmap](#roadmap).

## Historical smoke result (not an accuracy benchmark)

A previous repository run reported stock `yolo11n.pt` (COCO-80 classes) on the 98 bundled sample images, CPU only:

| Images read | With detections | Detections (conf >= 0.25) | Top class | Wall time |
| --- | --- | --- | --- | --- |
| 98 / 98 | 84 | 181 | `person` (58) | 7.1 s on a shared 4-vCPU VM |

The historical summary and log lines are in [`docs/smoke/`](docs/smoke/README.md);
these numbers have not been independently reproduced in this upgrade. The bundled
images are everyday COCO-style scenes without ground truth in this repo, not disaster
imagery. Their individual source attribution and license are unresolved; do not reuse
or redistribute them, and do not run the legacy bundled-image smoke script until
the rights are verified. No detection-accuracy or disaster-performance figure is claimed.

## How it works

```mermaid
flowchart LR
    subgraph CLI["drishti annotate"]
        D[discovery<br/>sorted, recursive,<br/>skips hidden + output dir] --> L[imaging.load_image<br/>RGB + EXIF orientation]
        L -->|unreadable| F[(failure recorded,<br/>batch continues)]
        L --> M[Detector<br/>UltralyticsDetector or test fake]
        M --> FL[filtering<br/>global / per-class threshold,<br/>class allow-list, min area]
        FL --> R[imaging.draw_detections<br/>preview images]
    end
    FL --> Y[labels/*.txt + classes.txt]
    FL --> C[annotations.coco.json]
    F --> S[run_summary.json]
    C --> RV["drishti review<br/>(FastAPI, localhost + token)"]
    RV --> RJ[review.json]
    RJ --> X["drishti export-reviewed<br/>accepted subset as YOLO + COCO"]
```

| Module | Responsibility |
| --- | --- |
| `records.py` | `BBox`, `Detection`, `ImageResult`; YOLO and COCO box conversions in one place |
| `detector.py` | `Detector` protocol; `UltralyticsDetector` (imports PyTorch lazily) |
| `filtering.py` | Threshold and class rules; asks the model for the lowest threshold, then applies exact rules |
| `discovery.py`, `imaging.py` | Deterministic file walking; safe decoding; RGB box rendering |
| `pipeline.py` | The batch loop, per-image error isolation, structured log events |
| `export.py` | YOLO and COCO writers and validating readers (round-trip tested) |
| `review.py`, `review_store.py`, `web/` | Review page, review decisions, reviewed-subset export |
| `cli.py`, `config.py`, `logging_setup.py` | argparse CLI, TOML settings, text/JSON logs |

## Quickstart

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/). Use a private folder
of verified licensed, civilian supply-only still images. Do not use the bundled images.

```bash
git clone https://github.com/KanavjeetS/DRISHTI---Disaster-Responsive-Intelligent-Simulator-Tracking-Interface drishti
cd drishti
uv sync --locked --extra yolo --extra review     # yolo pulls in PyTorch (several GB)
curl -L -o yolo11n.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt

uv run drishti classes --weights yolo11n.pt      # what the model can detect
uv run drishti annotate /path/to/licensed-supply-photos -o runs/supply-demo --weights yolo11n.pt --device cpu --classes bottle,backpack,umbrella,suitcase
uv run drishti review runs/supply-demo                 # prints http://127.0.0.1:8765/#t=<token>
uv run drishti export-reviewed runs/supply-demo -d runs/accepted
```

`pip install -e '.[yolo,review]'` works too if you do not use uv.

### Useful flags

```bash
drishti annotate SRC -o OUT \
  --conf 0.3 \                         # global minimum confidence
  --class-threshold bottle=0.2 \       # per-class override (repeatable)
  --classes bottle,backpack,suitcase \ # civilian supply classes only
  --format coco \                      # yolo and/or coco (default both)
  --yolo-conf-column \                 # add the score as a 6th YOLO column
  --no-annotated --no-recursive \
  --config examples/drishti.toml       # TOML settings; flags override it
drishti --log-format json annotate ...  # one JSON object per log line on stderr
```

Use a fresh output directory for every run and review export; existing output is never overwritten. Keep outputs outside input trees when starting another run. A complete run summary contains the per-source SHA-256 bytes and annotation SHA-256; incomplete runs lack the final summary. Input files over 64 MiB or decoded images over 40 megapixels are refused. Symlinked input and output components, path traversal, malformed dimensions/boxes and duplicate file names are rejected. POSIX image reads use no-follow descriptor traversal; Windows input/output roots must be trusted, non-mutating directories.

Exit codes: `0` success, `1` finished but some images could not be processed (listed in
`run_summary.json`), `2` bad arguments, config or model.

### Output layout

```
OUT/
  classes.txt               YOLO class list (line N = class id N)
  labels/<sub>/<stem>.txt   one per readable image; empty file = model found nothing
  annotations.coco.json     COCO instances; category_id = class_id + 1; has a "score" field
  annotated/<sub>/<file>    preview images with boxes
  run_summary.json          counts, thresholds, model, every failed image and its error
  review.json               decisions bound to exact COCO and source-byte hashes
```

### Review page security

The page binds to `127.0.0.1` by default. A random token is generated per session and
printed once in the URL fragment; every data endpoint requires it, and the only
state-changing endpoint requires it in an `X-Drishti-Token` header (not the query
string), which a cross-site form cannot send. Images are served only by index into the
run's own image list and must resolve inside the recorded source folder. The source image must still match the exact bytes originally decoded. Legacy runs without integrity manifests require a fresh run; legacy decisions without hashes require a new review. Concurrent review writers use an exclusive directory lock; a crash-left lock fails closed and must be inspected before removal. Exports require a new destination and leave an incomplete marker if export fails. Responses carry
a strict Content-Security-Policy; the page uses no inline script and inserts no HTML
from data.

## Offline civilian-supply benchmark

```bash
drishti evaluate --truth truth.coco.json --predictions runs/supply-demo/annotations.coco.json \
  --manifest benchmark-manifest.json --iou 0.5 --confidence 0.25
```

The manifest contains dataset/source/license/split, evaluation_kind (synthetic-developer or independent-annotated), explicit supported civilian supply labels and SHA-256 of the truth file. Prediction scores are required, image ID matching is by canonical relative image name and equivalent dimensions, duplicate boxes count as false positives, and the report distinguishes missing image coverage. Threshold precision/recall and descriptive uninterpolated rank AP are not COCO mAP. Missing images count as missed positives and return partial status; no complete metric is claimed. Caller manifest fields do not independently authenticate licenses or ground-truth provenance. Supply-only YOLO runs select only the requested civilian supply class IDs in the backend and discard any other returned boxes. No person localization benchmark, tracking or operational targeting is added.

## Development

```bash
make install   # uv sync: core + review + dev tools, no PyTorch
make check     # ruff format --check, ruff check, mypy --strict, pytest with coverage >= 90%
make audit     # pip-audit over every locked package, including the yolo extra
```

Tests use a scripted `FakeDetector` (`tests/conftest.py`), so they need neither model
weights nor PyTorch. They cover box conversions, threshold edge cases, folder walking,
unreadable and truncated images, YOLO/COCO round-trips and malformed-file validation, the
CLI and its exit codes, JSON logging, the Ultralytics adapter (against a stand-in module),
and the review API including token checks and path-escape attempts. An optional historical model test uses bundled samples; leave it skipped until
those images’ attribution and rights are verified. For authorized supply-image smoke,
use the supply-only CLI example above; empty detections are not confirmed negatives.

CI (GitHub Actions, actions pinned by commit SHA) runs lint, types and tests on Python
3.11 to 3.13 and a dependency audit on every push and pull request. Dependencies are
locked in `uv.lock`.

## Limits

- **The stock model knows the 80 COCO classes only.** It has no validated flood-water,
  rubble or structural-damage capability. This upgrade is limited to civilian supply
  annotation and offline measurement, not operational decisions or surveillance.
- **No disaster accuracy is established.** The evaluator measures explicitly selected civilian supply labels against independently supplied annotation files; synthetic unit tests measure metric logic, not model generalization. An ordinary COCO proxy cannot establish flood or damage detection.
- Model output is a starting point for a human, not ground truth; COCO files say so in
  their `info` block.
- Processing is sequential, one image at a time; GPU throughput has not been measured,
  and very large archives will be slow on CPU.
- Review decisions are per image (accept or reject the whole set of boxes); boxes cannot
  be edited in the page. Use a full annotation tool (CVAT, Label Studio) for corrections,
  importing the COCO file.
- Images with the same name stem in the same folder (`a.jpg`, `a.png`) would map to the
  same YOLO label file; the exporter refuses instead of overwriting.
- The review page's API was exercised against a live server and in tests, but there is no
  automated browser test of the page itself, and no screenshots were produced.

## Roadmap

Not implemented (earlier versions of this README described some of these as features):

- [ ] Flood-extent segmentation
- [ ] Rubble / structural-damage detection
- [ ] Supply-review workflow improvements (simulation and tracking are not implemented and outside this civilian still-image scope)
- [ ] Parallel or batched inference
- [ ] Box editing in the review page; active-learning loop back into fine-tuning
- [ ] Disaster-specific scene or damage evaluation against an appropriately licensed annotated dataset such as FloodNet (stock COCO model has no corresponding labels).
- [x] Offline supply-label precision/recall and descriptive rank AP evaluator (not COCO mAP).

## License

MIT for this code (see [LICENSE](LICENSE)). The optional `yolo` extra installs
[Ultralytics](https://github.com/ultralytics/ultralytics), which is AGPL-3.0; distributing
software that includes it brings AGPL obligations, and the YOLO weights carry Ultralytics'
licence terms. The bundled sample images are third-party; see
[data/samples/README.md](data/samples/README.md).

## Citation

See [CITATION.cff](CITATION.cff).
