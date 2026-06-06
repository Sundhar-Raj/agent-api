"""
api.py  —  FastAPI backend for the extraction agent.

Endpoints:
  POST   /extract          Run agent on text, save to MongoDB
  GET    /records          List all stored records
  GET    /records/{id}     Get one record by _id
  DELETE /records/{id}     Delete one record
  GET    /eval             Run evaluation suite, return metrics

Run:  uvicorn api:app --reload
Docs: http://localhost:8000/docs
"""
import io
import logging
import os
import time
from bson import ObjectId
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pypdf import PdfReader
from pydantic import BaseModel
from pymongo import MongoClient
from dotenv import load_dotenv

from graph import build_graph
from state import AgentState
from evaluate import run_evaluation

load_dotenv()
logging.basicConfig(level=logging.INFO)

app = FastAPI(title="Data Extraction Agent", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])

# ── DB + agent (created once at startup) ─────────────────────────────────────
_mongo      = MongoClient(os.getenv("MONGO_URL"))
collection  = _mongo["Mydatabase"]["mails"]
agent       = build_graph(collection)

class ExtractRequest(BaseModel):
    text: str

def _serialize(doc: dict) -> dict:
    doc["_id"] = str(doc["_id"])
    return doc

FRONTEND_DIST_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "data-extraction-ui", "dist")
)
FRONTEND_INDEX_FILE = os.path.join(FRONTEND_DIST_DIR, "index.html")


def _run_extraction(text_input: str) -> dict:
    if not text_input.strip():
        raise HTTPException(400, "text cannot be empty")

    start = time.time()
    final: AgentState = agent.invoke({
        "raw_input": text_input,
        "plan": None, "extracted_data": None,
        "validated_result": None, "errors": [],
        "retry_count": 0, "status": "planning",
    })
    latency = round(time.time() - start, 3)

    if final["status"] == "done":
        return {
            "status":    "done",
            "latency_s": latency,
            "retries":   final["retry_count"],
            "result":    final["validated_result"].model_dump(),
        }
    raise HTTPException(422, {"status": "failed", "errors": final["errors"],
                               "retries": final["retry_count"]})


def _extract_text_from_pdf(upload: UploadFile) -> str:
    if upload.content_type not in {"application/pdf", "application/x-pdf"}:
        raise HTTPException(400, "Only PDF files are supported")

    file_bytes = upload.file.read()
    if not file_bytes:
        raise HTTPException(400, "Uploaded PDF file is empty")

    try:
        reader = PdfReader(io.BytesIO(file_bytes))
    except Exception as exc:
        raise HTTPException(400, f"Failed to read PDF: {exc}") from exc

    extracted_pages = []
    for page in reader.pages:
        extracted_pages.append(page.extract_text() or "")

    extracted_text = "\n".join(extracted_pages).strip()
    if not extracted_text:
        raise HTTPException(400, "No extractable text found in PDF")
    return extracted_text


# ── POST /extract ─────────────────────────────────────────────────────────────
@app.post("/extract")
async def extract(
    request: Request,
    text: str | None = Form(default=None),
    file: UploadFile | None = File(default=None),
):
    content_type = request.headers.get("content-type", "").lower()

    if file is not None:
        extracted_text = _extract_text_from_pdf(file)
        return _run_extraction(extracted_text)

    if "application/json" in content_type:
        payload = await request.json()
        req = ExtractRequest(**payload)
        return _run_extraction(req.text)

    if text is not None:
        return _run_extraction(text)

    raise HTTPException(400, "Send either JSON {\"text\": \"...\"} or multipart file upload")

# ── GET /records ──────────────────────────────────────────────────────────────
@app.get("/records")
def get_records(limit: int = 20, skip: int = 0):
    docs = list(
        collection.find({}, {"_id": 1, "basic_info": 1, "classification": 1, "confidence_score": 1})
                  .skip(skip).limit(limit)
    )
    return {
        "total":   collection.count_documents({}),
        "records": [_serialize(d) for d in docs],
    }

# ── GET /records/{id} ─────────────────────────────────────────────────────────
@app.get("/records/{record_id}")
def get_record(record_id: str):
    try:
        oid = ObjectId(record_id)
    except Exception:
        raise HTTPException(400, "Invalid id")
    doc = collection.find_one({"_id": oid})
    if not doc:
        raise HTTPException(404, "Not found")
    return _serialize(doc)

# ── DELETE /records/{id} ──────────────────────────────────────────────────────
@app.delete("/records/{record_id}")
def delete_record(record_id: str):
    try:
        oid = ObjectId(record_id)
    except Exception:
        raise HTTPException(400, "Invalid id")
    result = collection.delete_one({"_id": oid})
    if result.deleted_count == 0:
        raise HTTPException(404, "Not found")
    return {"deleted": record_id}

# ── GET /eval ─────────────────────────────────────────────────────────────────
@app.get("/eval")
def evaluate():
    """Run the evaluation suite and return the full metrics report."""
    return run_evaluation()


# ── Frontend static hosting (single full-stack app) ──────────────────────────
if os.path.isdir(FRONTEND_DIST_DIR):
    assets_dir = os.path.join(FRONTEND_DIST_DIR, "assets")
    if os.path.isdir(assets_dir):
        app.mount("/assets", StaticFiles(directory=assets_dir), name="frontend-assets")


@app.get("/{full_path:path}")
def serve_frontend(full_path: str):
    # Keep API/docs endpoints handled by FastAPI's own route table.
    if full_path.startswith(("extract", "records", "eval", "docs", "openapi.json", "redoc")):
        raise HTTPException(404, "Not found")

    if not os.path.isfile(FRONTEND_INDEX_FILE):
        return {
            "message": "Frontend build not found",
            "how_to_build": "Run `npm run build` inside data-extraction-ui to enable single-app hosting.",
        }

    requested_path = os.path.join(FRONTEND_DIST_DIR, full_path)
    if full_path and os.path.isfile(requested_path):
        return FileResponse(requested_path)
    return FileResponse(FRONTEND_INDEX_FILE)