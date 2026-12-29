"""The web app: a small JSON API and the built page.

    GET  /api/setup      models, their measured scores, and the sample photos
    POST /api/caption    caption one photo with one model
    POST /api/photo      a JPEG copy of a photo that the browser cannot show, such as HEIC from an iPhone
    GET  /api/health
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.formparsers import MultiPartParser

from .inference import BadPhoto, device_name, to_jpeg
from .models import ModelStore, UnknownModel
from .pipeline import Pipeline, Recent

APP = Path(__file__).resolve().parent.parent
MODELS = Path(os.environ.get("MODELS_DIR", APP / "models"))
SAMPLES = Path(os.environ.get("SAMPLES_DIR", APP.parent / "samples"))
PAGE = Path(os.environ.get("PAGE_DIR", APP / "web" / "dist"))
MAX_UPLOAD = 30 * 1024 * 1024
MAX_WAITING = 8
TOO_LARGE = f"This file is larger than {MAX_UPLOAD // 2**20} MB. Please choose a smaller photo."

MultiPartParser.spool_max_size = MAX_UPLOAD + 2**20  # uploads stay in memory instead of a temporary file

log = logging.getLogger("captions")


class Captioner:
    """Captions one photo at a time, because they would share the same processor cores."""

    def __init__(self, store: ModelStore):
        self.store, self._caption = store, Pipeline(store)
        self._turn, self._count = threading.Lock(), threading.Lock()
        self.waiting = 0
        self._results = Recent(512)

    def __call__(self, photo_bytes: bytes, model_id: str, mode: str) -> dict:
        key = (hashlib.sha256(photo_bytes).hexdigest(), model_id, mode)
        if key in self._results:
            return self._results[key]
        with self._count:
            if self.waiting >= MAX_WAITING:
                raise HTTPException(503, "Many photos are being captioned right now. Please try again in a few seconds.")
            self.waiting += 1
        try:
            with self._turn:
                if key not in self._results:
                    self._results.remember(key, self._caption(photo_bytes, model_id, mode))
                return self._results[key]
        finally:
            with self._count:
                self.waiting -= 1


def load_samples() -> list[dict]:
    path = SAMPLES / "samples.json"
    return json.loads(path.read_text()) if path.exists() else []


@asynccontextmanager
async def lifespan(app: FastAPI):
    store = ModelStore(MODELS, int(os.environ.get("MODEL_MEMORY_MB", 1500)), device=os.environ.get("DEVICE", "auto"))
    app.state.captioner, app.state.samples = Captioner(store), load_samples()

    def warm_up() -> None:
        """Caption the first sample with the best model, so the first visitor sees a result at once."""
        try:
            if app.state.samples:
                app.state.captioner((SAMPLES / app.state.samples[0]["file"]).read_bytes(), store.best(), "beam")
                log.warning("The models run on the %s.", device_name(store.encoder(store.model(store.best())["encoder"])))
        except Exception:
            log.exception("The warm-up failed. The first request will load the model instead.")

    threading.Thread(target=warm_up, daemon=True).start()
    yield


app = FastAPI(title="Image captioning", lifespan=lifespan, docs_url="/api/docs", openapi_url="/api/openapi.json", redoc_url=None)
app.add_middleware(GZipMiddleware, minimum_size=2000)


@app.middleware("http")
async def refuse_large_uploads(request: Request, call_next):
    """Refuse by the announced size, before the upload is read."""
    size = request.headers.get("content-length", "0")
    if size.isdigit() and int(size) > MAX_UPLOAD + 2**20:
        return JSONResponse({"detail": TOO_LARGE}, status_code=413)
    return await call_next(request)


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/api/setup")
def setup(request: Request) -> dict:
    state = request.app.state
    return {**state.captioner.store.catalogue(), "samples": state.samples, "max_upload_mb": MAX_UPLOAD // 2**20}


async def uploaded(photo: UploadFile) -> bytes:
    data = await photo.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, TOO_LARGE)
    return data


@app.post("/api/photo")
async def photo_for_the_page(photo: UploadFile = File()) -> Response:
    try:
        return Response(await run_in_threadpool(to_jpeg, await uploaded(photo)), media_type="image/jpeg")
    except BadPhoto as error:
        raise HTTPException(415, str(error)) from error


@app.post("/api/caption")
async def caption(request: Request, model: str = Form(), mode: Literal["greedy", "beam"] = Form("beam"),
                  sample: str | None = Form(None), photo: UploadFile | None = File(None)) -> dict:
    """Caption an uploaded photo or one of the samples. Uploads stay in memory and are never written to disk by this app."""
    state = request.app.state
    if photo is not None:
        data = await uploaded(photo)
    else:
        chosen = next((s for s in state.samples if s["id"] == sample), None)
        if chosen is None:
            raise HTTPException(422, "Send a photo, or the id of a sample.")
        data = (SAMPLES / chosen["file"]).read_bytes()
    try:
        return await run_in_threadpool(state.captioner, data, model, mode)
    except BadPhoto as error:
        raise HTTPException(415, str(error)) from error
    except UnknownModel as error:
        raise HTTPException(404, f"There is no trained model called {error}.") from error


if SAMPLES.exists():
    app.mount("/samples", StaticFiles(directory=SAMPLES), name="samples")


@app.get("/{path:path}", include_in_schema=False)
def page(path: str) -> FileResponse:
    """The built page. Hashed files may be cached for a year, the page itself never."""
    if path.startswith("api/"):
        raise HTTPException(404, "Unknown address.")
    file = (PAGE / path).resolve()
    if path and file.is_file() and file.is_relative_to(PAGE.resolve()):
        return FileResponse(file, headers={"Cache-Control": "public, max-age=31536000, immutable"} if path.startswith("assets/") else None)
    if not (PAGE / "index.html").exists():
        raise HTTPException(404, "The page has not been built. Run `npm run build` in app/web.")
    return FileResponse(PAGE / "index.html", headers={"Cache-Control": "no-cache"})
