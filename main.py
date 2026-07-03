from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from agent import agent_executor
from rag_pipeline import RAGCore

app = FastAPI(title="AI Research Agent Backend")

rag = RAGCore()
BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

class QueryRequest(BaseModel):
    user_input: str


@app.get("/")
async def index():
    """Serve a minimal frontend for upload, ingestion, and research."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
async def healthcheck():
    return {"status": "ok"}


@app.post("/ingest")
async def trigger_ingestion():
    """Endpoint to parse any new PDFs thrown into the data directory."""
    try:
        retriever = rag.ingest_documents()
        if retriever is None:
            return {
                "status": "error",
                "message": f"No PDF documents found in '{rag.data_dir.name}/'."
            }
        return {"status": "success", "message": "Local vector knowledge base updated successfully."}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/upload")
async def upload_pdf(
    request: Request,
    file: Optional[UploadFile] = File(default=None),
    filename: Optional[str] = None,
):
    """Endpoint to upload a PDF into the data directory."""
    try:
        uploaded_name = file.filename if file is not None else filename
        safe_name = Path(uploaded_name or "").name
        if not safe_name:
            raise HTTPException(status_code=400, detail="Provide a PDF file to upload.")

        if not safe_name.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail="Only PDF files are supported.")

        file_bytes = await file.read() if file is not None else await request.body()
        if not file_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        data_dir = rag.data_dir
        data_dir.mkdir(parents=True, exist_ok=True)
        file_path = data_dir / safe_name
        file_path.write_bytes(file_bytes)

        return {
            "status": "success",
            "filename": safe_name,
            "message": "PDF uploaded. Run /ingest to update the knowledge base."
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/research")
async def ask_agent(payload: QueryRequest):
    """Endpoint to prompt the reasoning agent."""
    question = payload.user_input.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        response = agent_executor.invoke({
            "input": question,
            "chat_history": []
        })
        return {"status": "success", "output": response["output"]}
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)
