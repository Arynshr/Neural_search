"""Loopback-only application entry point, independent of the developer API."""
import secrets
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from neural_search.collections.app_index import get_active_index, search_snapshot
from neural_search.collections.app_library import AppLibrary, MAX_FILE

ROOT = Path(__file__).resolve().parents[3]
app = FastAPI(title="Local document search", docs_url=None, redoc_url=None, openapi_url=None)
app.state.library = AppLibrary(ROOT / "data" / "app_library")
app.state.sessions = set()


@app.middleware("http")
async def browser_boundary(request: Request, call_next):
    host = request.headers.get("host", "").split(":")[0].lower()
    if host not in {"localhost", "127.0.0.1", "[::1]", "testserver"}:
        return JSONResponse({"detail": "Invalid host"}, status_code=400)
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Content-Security-Policy"] = "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
    return response


def session(request: Request):
    token = request.cookies.get("local_session")
    if not token or token not in request.app.state.sessions:
        raise HTTPException(403, "Start a local session first")
    return token


def mutation_session(request: Request, token=Depends(session), x_csrf_token: str | None = Header(None)):
    if not x_csrf_token or not secrets.compare_digest(token, x_csrf_token):
        raise HTTPException(403, "Invalid CSRF token")
    return token


@app.get("/app/session")
def create_session(request: Request):
    token = secrets.token_urlsafe(32)
    request.app.state.sessions.add(token)
    response = JSONResponse({"csrf_token": token})
    response.set_cookie("local_session", token, httponly=True, samesite="strict", path="/")
    return response


@app.get("/app/state", dependencies=[Depends(session)])
def state(request: Request):
    return request.app.state.library.state()


@app.post("/app/search", dependencies=[Depends(mutation_session)])
def search(payload: dict, snapshot=Depends(get_active_index)):
    query = payload.get("query")
    if not isinstance(query, str) or not query.strip():
        raise HTTPException(422, "Enter a search phrase")
    try:
        return search_snapshot(snapshot, query)
    except Exception:
        raise HTTPException(503, "Search is temporarily unavailable")


async def stage_upload(request: Request, file: UploadFile):
    import uuid
    path = request.app.state.library.root / f"stage_{uuid.uuid4().hex}"
    count = 0
    try:
        with path.open("wb") as dest:
            while block := await file.read(1024 * 1024):
                count += len(block)
                if count > MAX_FILE:
                    raise HTTPException(413, "File exceeds 25 MiB")
                dest.write(block)
        if count == 0:
            raise HTTPException(422, "File is empty")
        return path
    except Exception:
        path.unlink(missing_ok=True)
        raise


def submit_job(request, operation, path=None, name=None, doc_id=None):
    try:
        job_id = request.app.state.library.submit(operation, path, name, doc_id)
    except RuntimeError:
        if path:
            path.unlink(missing_ok=True)
        raise HTTPException(409, "job_in_progress")
    except FileExistsError:
        if path:
            path.unlink(missing_ok=True)
        raise HTTPException(409, "duplicate_name")
    except KeyError:
        if path:
            path.unlink(missing_ok=True)
        raise HTTPException(404, "Document not found")
    except ValueError as exc:
        if path:
            path.unlink(missing_ok=True)
        raise HTTPException(422, str(exc))
    return JSONResponse({"job_id": job_id}, status_code=202)


@app.post("/app/documents", dependencies=[Depends(mutation_session)])
async def upload(request: Request, file: UploadFile):
    path = await stage_upload(request, file)
    return submit_job(request, "add", path, file.filename or "")


@app.put("/app/documents/{doc_id}", dependencies=[Depends(mutation_session)])
async def replace(request: Request, doc_id: str, file: UploadFile):
    path = await stage_upload(request, file)
    return submit_job(request, "replace", path, file.filename or "", doc_id)


@app.delete("/app/documents/{doc_id}", dependencies=[Depends(mutation_session)])
def remove(request: Request, doc_id: str):
    return submit_job(request, "remove", doc_id=doc_id)


@app.get("/app/jobs/{job_id}", dependencies=[Depends(session)])
def job(request: Request, job_id: str):
    result = request.app.state.library.jobs.get(job_id)
    if result is None:
        raise HTTPException(404, "Job not found; retry the upload")
    return result


@app.get("/app/documents/{doc_id}/source", dependencies=[Depends(session)])
def source(request: Request, doc_id: str):
    snapshot = request.app.state.library.active()
    document = snapshot.documents.get(doc_id) if snapshot else None
    if document is None:
        raise HTTPException(404, "Document not found")
    path = request.app.state.library.root / "sources" / document["source"]
    if not path.is_file():
        raise HTTPException(404, "Source is unavailable")
    return FileResponse(path, filename=document["name"], content_disposition_type="inline" if document["type"] == "pdf" else "attachment", media_type="application/pdf" if document["type"] == "pdf" else "application/vnd.openxmlformats-officedocument.wordprocessingml.document")


DIST = ROOT / "frontend" / "dist"
if DIST.is_dir():
    app.mount("/", StaticFiles(directory=DIST, html=True), name="site")
