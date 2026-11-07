from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.runtime import answer_with_sources

app = FastAPI(
    title="Mars Mission Research Assistant",
    description="Ask questions grounded in NASA Mars mission reports.",
    version="1.0.0",
)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=4, ge=1, le=10)


class Citation(BaseModel):
    number: int
    doc_id: str
    title: str
    year: str
    page_start: int
    page_end: int
    url: str


class SourcePassage(Citation):
    text: str
    cited: bool


class AnswerResponse(BaseModel):
    question: str
    answer: str
    citations: list[Citation]
    source_passages: list[SourcePassage]
    declined_by_gate: bool
    gate_similarity: float
    latency_seconds: dict[str, float]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ask", response_model=AnswerResponse)
def ask(request: AskRequest) -> dict[str, Any]:
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question must not be blank.")
    result = answer_with_sources(question, k=request.k)
    cited_numbers = set(result["cited"])
    passages = []
    for number, chunk in enumerate(result["chunks"], 1):
        passage = {
            "number": number,
            "doc_id": chunk["doc_id"],
            "title": chunk["title"],
            "year": str(chunk["year"]),
            "page_start": chunk["page_start"],
            "page_end": chunk["page_end"],
            "url": chunk["ntrs_url"],
            "text": chunk["text"],
            "cited": number in cited_numbers,
        }
        passages.append(passage)

    return {
        "question": result["question"],
        "answer": result["answer"],
        "citations": [
            {key: value for key, value in passage.items() if key not in {"text", "cited"}}
            for passage in passages
            if passage["cited"]
        ],
        "source_passages": passages,
        "declined_by_gate": result["declined_by_gate"],
        "gate_similarity": result["gate_sim"],
        "latency_seconds": result["latency"],
    }


# Serve the frontend after defining API routes so /ask and /health stay available.
from pathlib import Path
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

FRONTEND_DIR = Path(__file__).resolve().parent / "frontend"
app.mount("/assets", StaticFiles(directory=FRONTEND_DIR), name="frontend-assets")

@app.get("/", include_in_schema=False)
def frontend():
    return FileResponse(FRONTEND_DIR / "index.html")
