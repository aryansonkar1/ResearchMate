# Backend hot-reload triggered
import os
import shutil
from typing import List, Optional, Dict, Any

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from config import settings
from src.pipeline import ResearchMateRAG

app = FastAPI(
    title="ResearchMate API",
    description="FastAPI backend for ResearchMate RAG pipeline",
    version="1.0.0"
)

# Optional: Add CORS if you're building a separate frontend (e.g. React/Vue)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global RAG Instance
rag = ResearchMateRAG(session_id="api_default")


class AskRequest(BaseModel):
    query: str
    paper_filter: Optional[List[str]] = None


# Mount the frontend static files
app.mount("/static", StaticFiles(directory="frontend"), name="static")

@app.get("/")
def serve_frontend():
    """Serves the main frontend UI."""
    return FileResponse("frontend/index.html")


@app.get("/api/papers")
def get_papers() -> Dict[str, Any]:
    """Returns a list of all indexed papers."""
    return {"papers": rag.papers}


@app.post("/api/upload")
async def upload_papers(files: List[UploadFile] = File(...)) -> Dict[str, Any]:
    """Uploads one or multiple PDFs and ingests them into the RAG pipeline."""
    results = []
    
    for file in files:
        if not file.filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail=f"File {file.filename} is not a PDF")

        save_path = os.path.join(settings.uploads_dir, file.filename)
        
        # Save uploaded file safely
        with open(save_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        try:
            info = rag.ingest_pdf(save_path)
            results.append({
                "filename": file.filename,
                "status": "success",
                "info": info
            })
        except Exception as e:
            results.append({
                "filename": file.filename,
                "status": "error",
                "error": str(e)
            })

    return {"uploaded": results}


@app.post("/api/ask")
def ask_question(request: AskRequest) -> Dict[str, Any]:
    """Retrieves evidence and generates an answer for the provided query."""
    if rag.index.is_empty:
        raise HTTPException(
            status_code=400, 
            detail="No papers have been indexed yet. Upload and process at least one PDF first."
        )

    # Calling the ask logic from our pipeline
    result = rag.ask(request.query, paper_filter=request.paper_filter)

    # Returning the QueryResult data in a JSON serializable format
    return {
        "query": result.query,
        "answer": result.answer,
        "citations": result.citations,
        # Format the evidence properly for JSON
        "evidence": [
            {
                "citation_label": sc.chunk.citation_label(),
                "text": sc.chunk.text,
                "score": sc.score,
                "dense_rank": sc.dense_rank,
                "sparse_rank": sc.sparse_rank
            } for sc in result.evidence
        ],
        "contradictions": [
            {
                "paper_a": c.paper_a,
                "claim_a": c.claim_a,
                "paper_b": c.paper_b,
                "claim_b": c.claim_b,
                "explanation": c.explanation
            } for c in result.contradictions
        ],
        "sufficiency_reasoning": result.sufficiency_reasoning,
        "used_query_expansion": result.used_query_expansion,
        "expanded_queries": result.expanded_queries,
        "steps_log": result.steps_log,
    }
