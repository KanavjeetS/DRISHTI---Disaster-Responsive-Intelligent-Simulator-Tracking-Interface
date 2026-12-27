"""Local review page: browse auto-labels over the original images, accept or reject them.

Security model: the server binds to 127.0.0.1 by default and every data endpoint
requires a random per-session token (printed once in the start-up URL). State-changing
requests must carry it in the ``X-Drishti-Token`` header, which a cross-site form cannot
set. Images are served only by index into the run's own image list and are additionally
checked to resolve inside the recorded source folder.
"""

from __future__ import annotations

import mimetypes
import secrets
from importlib import resources
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field

from drishti.errors import DrishtiError
from drishti.export import COCO_FILE, SUMMARY_FILE, read_coco
from drishti.review_store import (
    MAX_NOTE_LEN,
    Status,
    annotation_snapshot,
    load_reviews,
    record_review,
    review_counts,
    run_sources,
    verified_source_bytes,
)

_CSP = (
    "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; "
    "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)
_STATIC_TYPES = {"app.js": "text/javascript", "app.css": "text/css"}


class ReviewIn(BaseModel):
    status: Status
    note: str = Field(default="", max_length=MAX_NOTE_LEN)


def _asset(name: str) -> str:
    return resources.files("drishti.web").joinpath(name).read_text(encoding="utf-8")


def create_app(out_dir: Path, token: str) -> FastAPI:
    out_dir = out_dir.resolve()
    summary_path = out_dir / SUMMARY_FILE
    if not summary_path.is_file() or not (out_dir / COCO_FILE).is_file():
        raise DrishtiError(
            f"{out_dir} does not look like a drishti output folder "
            f"(need {SUMMARY_FILE} and {COCO_FILE})"
        )
    snapshot = annotation_snapshot(out_dir)
    _, _, summary_snapshot = run_sources(out_dir, snapshot)
    names, results = read_coco(out_dir / COCO_FILE)
    if annotation_snapshot(out_dir) != snapshot:
        raise DrishtiError("annotations changed; reopen review")

    app = FastAPI(title="DRISHTI review", docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def security_headers(request: Any, call_next: Any) -> Response:
        response: Response = await call_next(request)
        response.headers["Content-Security-Policy"] = _CSP
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cache-Control"] = "no-store"
        return response

    def require_token(
        t: Annotated[str | None, Query()] = None,
        x_drishti_token: Annotated[str | None, Header()] = None,
    ) -> None:
        supplied = x_drishti_token or t or ""
        if not secrets.compare_digest(supplied.encode(), token.encode()):
            raise HTTPException(status_code=401, detail="missing or wrong token")

    def require_header_token(
        x_drishti_token: Annotated[str | None, Header()] = None,
    ) -> None:
        if not secrets.compare_digest((x_drishti_token or "").encode(), token.encode()):
            raise HTTPException(status_code=401, detail="missing or wrong token header")

    def item(index: int) -> Any:
        if not 0 <= index < len(results):
            raise HTTPException(status_code=404, detail="no such image")
        return results[index]

    @app.get("/", response_class=HTMLResponse)
    def page() -> str:
        return _asset("index.html")

    @app.get("/static/{name}")
    def static(name: str) -> Response:
        if name not in _STATIC_TYPES:
            raise HTTPException(status_code=404)
        return Response(_asset(name), media_type=_STATIC_TYPES[name])

    @app.get("/api/items", dependencies=[Depends(require_token)])
    def items() -> dict[str, Any]:
        try:
            if annotation_snapshot(out_dir) != snapshot:
                raise DrishtiError("annotations changed; reopen review")
            if run_sources(out_dir, snapshot)[2] != summary_snapshot:
                raise DrishtiError("run summary changed; reopen review")
            reviews = load_reviews(out_dir)
        except DrishtiError as exc:
            raise HTTPException(status_code=409, detail="review state invalid or stale") from exc
        return {
            "classes": names,
            "counts": review_counts([r.relpath for r in results], reviews),
            "items": [
                {
                    "index": i,
                    "file": r.relpath,
                    "width": r.width,
                    "height": r.height,
                    "status": reviews.get(r.relpath, {}).get("status", "pending"),
                    "note": reviews.get(r.relpath, {}).get("note", ""),
                    "detections": [
                        {
                            "class_id": d.class_id,
                            "label": d.label,
                            "confidence": d.confidence,
                            "box": [d.box.x1, d.box.y1, d.box.x2, d.box.y2],
                        }
                        for d in r.detections
                    ],
                }
                for i, r in enumerate(results)
            ],
        }

    @app.get("/api/image/{index}", dependencies=[Depends(require_token)])
    def image(index: int) -> Response:
        rel = item(index).relpath
        try:
            content, _ = verified_source_bytes(out_dir, rel, snapshot, summary_snapshot)
        except DrishtiError as exc:
            raise HTTPException(
                status_code=409, detail="source image unavailable or changed"
            ) from exc
        media = mimetypes.guess_type(rel)[0]
        if not media or not media.startswith("image/"):
            raise HTTPException(status_code=404, detail="image type unavailable")
        return Response(content, media_type=media)

    @app.post("/api/review/{index}", dependencies=[Depends(require_header_token)])
    def review(index: int, body: ReviewIn) -> dict[str, Any]:
        rel = item(index).relpath
        try:
            return {
                "file": rel,
                **record_review(
                    out_dir,
                    rel,
                    body.status,
                    body.note,
                    expected_snapshot=snapshot,
                    expected_summary=summary_snapshot,
                ),
            }
        except DrishtiError as exc:
            raise HTTPException(
                status_code=409, detail="review state invalid, locked or stale"
            ) from exc

    return app


def serve(out_dir: Path, *, host: str = "127.0.0.1", port: int = 8765) -> None:  # pragma: no cover
    import uvicorn

    token = secrets.token_urlsafe(24)
    app = create_app(out_dir, token)
    shown_host = "127.0.0.1" if host in {"0.0.0.0", "::"} else host  # noqa: S104
    print(f"DRISHTI review: http://{shown_host}:{port}/#t={token}", flush=True)
    if host not in {"127.0.0.1", "localhost", "::1"}:
        print("warning: listening beyond localhost; anyone with the URL can edit reviews")
    uvicorn.run(app, host=host, port=port, access_log=False, log_level="warning")
