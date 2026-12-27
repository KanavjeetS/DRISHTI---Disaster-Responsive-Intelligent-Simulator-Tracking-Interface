#!/usr/bin/env bash
# Real-model smoke run over the bundled sample images (CPU).
#
# Needs the `yolo` extra (pulls in PyTorch) and the stock YOLO11n weights:
#   uv sync --extra yolo
#   curl -L -o yolo11n.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt
#   PYTHON=.venv/bin/python scripts/smoke_run.sh yolo11n.pt
#
# Writes outputs to $OUT (default runs/smoke) and copies the run summary and the first
# and last log lines, with this machine's absolute paths removed, to docs/smoke/ so the
# numbers quoted in the README are traceable to a real run.
set -euo pipefail
WEIGHTS="${1:?usage: scripts/smoke_run.sh path/to/yolo11n.pt}"
OUT="${OUT:-runs/smoke-$(date -u +%Y%m%dT%H%M%S)}"
PY="${PYTHON:-python}"
export YOLO_OFFLINE=1  # no update checks or telemetry from ultralytics

if [ -e "$OUT" ] || [ -L "$OUT" ]; then
  echo "Use a fresh OUT directory; existing output is not removed." >&2
  exit 2
fi
mkdir -p "$(dirname "$OUT")" docs/smoke
LOG="$OUT.log.jsonl"
# A log is created outside the exclusive annotation output folder.
if [ -e "$LOG" ] || [ -L "$LOG" ]; then
  echo "Log path exists; choose a fresh OUT." >&2
  exit 2
fi
status=0
"$PY" -m drishti --log-format json annotate data/samples -o "$OUT" \
  --weights "$WEIGHTS" --device cpu --conf 0.25 --format yolo --format coco \
  2> "$LOG" || status=$?
echo "drishti exit code: $status"
[ -f "$OUT/run_summary.json" ] || { cat "$LOG" >&2; exit "${status:-1}"; }

"$PY" - "$OUT" <<'PY'
import json, pathlib, sys
summary = json.loads((pathlib.Path(sys.argv[1]) / "run_summary.json").read_text())
summary["source_root"] = "data/samples"
summary["model"]["weights"] = pathlib.Path(summary["model"]["weights"]).name
pathlib.Path("docs/smoke/run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
PY
{ head -n 3 "$LOG"; tail -n 2 "$LOG"; } \
  | sed -e "s|$(pwd)/||g" -e "s|/[^\"]*/$OUT|$OUT|g" > docs/smoke/log_head.jsonl
exit "$status"
