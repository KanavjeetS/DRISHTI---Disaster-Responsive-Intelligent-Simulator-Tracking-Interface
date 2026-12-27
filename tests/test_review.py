from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from conftest import FakeDetector, MakeImage
from drishti.cli import main
from drishti.errors import DrishtiError
from drishti.export import COCO_FILE
from drishti.review import create_app
from drishti.review_store import REVIEW_FILE, export_reviewed, load_reviews, record_review

TOKEN = "test-token-123"  # noqa: S105 - fixed token for tests only


@pytest.fixture
def out_dir(make_image: MakeImage, image_root: Path, tmp_path: Path) -> Path:
    make_image("a.png", size=(40, 30))
    make_image("sub/b.png", size=(20, 20))
    out = tmp_path / "out"
    fake = FakeDetector(default=[(0, 0.8, (1, 1, 10, 10))])
    assert main(["annotate", str(image_root), "-o", str(out)], detector_factory=lambda _: fake) == 0
    return out


@pytest.fixture
def client(out_dir: Path) -> TestClient:
    return TestClient(create_app(out_dir, TOKEN))


def test_page_and_assets_have_security_headers(client: TestClient) -> None:
    page = client.get("/")
    assert page.status_code == 200
    assert "DRISHTI review" in page.text
    assert "script-src 'self'" in page.headers["content-security-policy"]
    assert client.get("/static/app.js").headers["content-type"].startswith("text/javascript")
    assert client.get("/static/../review.py").status_code == 404
    assert client.get("/static/secrets.txt").status_code == 404


@pytest.mark.parametrize("path", ["/api/items", "/api/image/0"])
def test_data_endpoints_require_token(client: TestClient, path: str) -> None:
    assert client.get(path).status_code == 401
    assert client.get(path, params={"t": "wrong"}).status_code == 401
    assert client.get(path, params={"t": TOKEN}).status_code == 200
    assert client.get(path, headers={"X-Drishti-Token": TOKEN}).status_code == 200


def test_items_listing(client: TestClient) -> None:
    data = client.get("/api/items", params={"t": TOKEN}).json()
    assert data["classes"] == {"0": "person", "1": "car", "2": "boat"}
    assert [i["file"] for i in data["items"]] == ["a.png", "sub/b.png"]
    assert data["items"][0]["detections"][0]["box"] == [1, 1, 10, 10]
    assert data["counts"] == {"accepted": 0, "pending": 2, "rejected": 0}


def test_image_served_by_index_only(client: TestClient) -> None:
    res = client.get("/api/image/1", params={"t": TOKEN})
    assert res.status_code == 200
    assert res.headers["content-type"] == "image/png"
    assert client.get("/api/image/2", params={"t": TOKEN}).status_code == 404
    assert client.get("/api/image/-1", params={"t": TOKEN}).status_code == 404


def test_tampered_coco_cannot_escape_source_root(out_dir: Path, tmp_path: Path) -> None:
    secret = tmp_path / "secret.png"
    secret.write_bytes(b"\x89PNG")
    coco = json.loads((out_dir / COCO_FILE).read_text())
    coco["images"][0]["file_name"] = "../secret.png"
    (out_dir / COCO_FILE).write_text(json.dumps(coco))
    try:
        app = create_app(out_dir, TOKEN)
    except DrishtiError:
        return
    client = TestClient(app)
    assert client.get("/api/image/0", params={"t": TOKEN}).status_code == 404


def test_review_post_requires_header_token(client: TestClient, out_dir: Path) -> None:
    body = {"status": "accepted"}
    assert client.post("/api/review/0", json=body).status_code == 401
    # Query-string token is not enough for a state change.
    assert client.post("/api/review/0", params={"t": TOKEN}, json=body).status_code == 401
    assert not (out_dir / REVIEW_FILE).exists()


def test_review_post_persists(client: TestClient, out_dir: Path) -> None:
    h = {"X-Drishti-Token": TOKEN}
    res = client.post("/api/review/1", headers=h, json={"status": "rejected", "note": "blurry"})
    assert res.status_code == 200
    assert res.json()["file"] == "sub/b.png"
    assert load_reviews(out_dir)["sub/b.png"]["status"] == "rejected"
    items = client.get("/api/items", headers=h).json()
    assert items["items"][1]["note"] == "blurry"
    assert items["counts"]["rejected"] == 1


@pytest.mark.parametrize(
    "body", [{"status": "maybe"}, {"status": "accepted", "note": "x" * 501}, {}]
)
def test_review_post_validation(client: TestClient, body: dict[str, object]) -> None:
    res = client.post("/api/review/0", headers={"X-Drishti-Token": TOKEN}, json=body)
    assert res.status_code == 422


def test_review_unknown_index(client: TestClient) -> None:
    res = client.post(
        "/api/review/9", headers={"X-Drishti-Token": TOKEN}, json={"status": "accepted"}
    )
    assert res.status_code == 404


def test_create_app_rejects_non_output_folder(tmp_path: Path) -> None:
    with pytest.raises(DrishtiError, match="output folder"):
        create_app(tmp_path, TOKEN)


def test_store_validation_and_export(out_dir: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="status"):
        record_review(out_dir, "a.png", "maybe")
    with pytest.raises(ValueError, match="note"):
        record_review(out_dir, "a.png", "accepted", "x" * 501)
    record_review(out_dir, "a.png", "accepted")
    record_review(out_dir, "sub/b.png", "rejected")
    counts = export_reviewed(out_dir, tmp_path / "acc")
    assert counts == {"images": 1, "detections": 1}
    assert (tmp_path / "acc" / "labels" / "a.txt").is_file()
    both = export_reviewed(out_dir, tmp_path / "both", statuses=["accepted", "rejected"])
    assert both["images"] == 2
    with pytest.raises(DrishtiError, match="unknown status"):
        export_reviewed(out_dir, tmp_path / "x", statuses=["great"])


def test_corrupt_review_file(out_dir: Path) -> None:
    (out_dir / REVIEW_FILE).write_text("{oops")
    with pytest.raises(DrishtiError, match="not valid JSON"):
        load_reviews(out_dir)
    (out_dir / REVIEW_FILE).write_text("[]")
    with pytest.raises(DrishtiError, match="JSON object"):
        load_reviews(out_dir)


def test_stale_review_and_unknown_image_fail_closed(out_dir: Path) -> None:
    with pytest.raises(DrishtiError, match="not part"):
        record_review(out_dir, "../secret.png", "accepted")
    record_review(out_dir, "a.png", "accepted")
    coco = out_dir / COCO_FILE
    coco.write_text(coco.read_text() + "\n")
    with pytest.raises(DrishtiError, match="stale"):
        load_reviews(out_dir)


def test_review_lock_and_existing_export_fail_closed(out_dir: Path, tmp_path: Path) -> None:
    lock = out_dir / ".review.lock"
    lock.mkdir()
    with pytest.raises(DrishtiError, match="locked"):
        record_review(out_dir, "a.png", "accepted")
    lock.rmdir()
    record_review(out_dir, "a.png", "accepted")
    dest = tmp_path / "new"
    export_reviewed(out_dir, dest)
    with pytest.raises(DrishtiError, match="already exists"):
        export_reviewed(out_dir, dest)


def test_legacy_and_duplicate_review_entries_rejected(out_dir: Path) -> None:
    path = out_dir / REVIEW_FILE
    path.write_text('{"a.png":{"status":"accepted"}}')
    with pytest.raises(DrishtiError, match="unbound"):
        load_reviews(out_dir)
    path.write_text('{"a.png":{},"a.png":{}}')
    with pytest.raises(DrishtiError, match="duplicate"):
        load_reviews(out_dir)


def test_changed_source_bytes_reject_review_and_export(
    client: TestClient, out_dir: Path, image_root: Path, tmp_path: Path
) -> None:
    record_review(out_dir, "a.png", "accepted")
    path = image_root / "a.png"
    path.write_bytes(path.read_bytes() + b"changed")
    headers = {"X-Drishti-Token": TOKEN}
    assert client.get("/api/image/0", headers=headers).status_code == 409
    assert (
        client.post("/api/review/0", headers=headers, json={"status": "accepted"}).status_code
        == 409
    )
    with pytest.raises(DrishtiError, match="source image bytes changed"):
        export_reviewed(out_dir, tmp_path / "stale")
