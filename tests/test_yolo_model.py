"""Optional integration test against real ultralytics weights.

Skipped by default (CI never downloads torch or weights). To run locally::

    pip install -e '.[yolo]'
    DRISHTI_WEIGHTS=/path/to/yolo11n.pt pytest -m model
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from drishti.filtering import FilterConfig
from drishti.pipeline import run_batch

WEIGHTS = os.environ.get("DRISHTI_WEIGHTS")
SAMPLES = Path(__file__).resolve().parent.parent / "data" / "samples"

pytestmark = [
    pytest.mark.model,
    pytest.mark.skipif(not WEIGHTS, reason="set DRISHTI_WEIGHTS to a YOLO .pt file"),
]


def test_real_detector_on_bundled_samples(tmp_path: Path) -> None:
    pytest.importorskip("ultralytics")
    from drishti.detector import UltralyticsDetector

    detector = UltralyticsDetector(str(WEIGHTS), device="cpu")
    assert detector.class_names[0] == "person"
    src = tmp_path / "src"
    src.mkdir()
    for p in sorted(SAMPLES.glob("*.jpg"))[:3]:
        (src / p.name).write_bytes(p.read_bytes())
    report = run_batch(src, detector, FilterConfig(min_confidence=0.25))
    assert len(report.succeeded) == 3
    for r in report.succeeded:
        for d in r.detections:
            assert 0 <= d.box.x1 <= d.box.x2 <= r.width
            assert 0 <= d.box.y1 <= d.box.y2 <= r.height
            assert d.confidence >= 0.25
