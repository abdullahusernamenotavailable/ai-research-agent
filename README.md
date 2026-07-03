# AI Research Agent

This project is a FastAPI backend for an AI research assistant. It ingests PDF files from a local `data/` folder, stores embeddings in ChromaDB, and answers research questions using a retrieval-augmented generation flow with Gemini.

## Setup

1. Create and activate a Python virtual environment.
2. Install dependencies with `pip install -r requirements.txt`.
3. Set the Google API key in your environment so Gemini chat and embedding calls can run.
4. Start the API with `python main.py`.
5. Upload PDFs through the API or place them inside the `data/` folder.
6. Run ingestion before asking questions.

## Endpoints

1. `POST /ingest` reads PDFs from `data/` and updates the local Chroma database.
2. `POST /upload?filename=paper.pdf` uploads a PDF into `data/`.
3. `POST /research` accepts a `user_input` string and returns the agent response with source citations when local context is used.

## Examples

1. Upload a PDF.

```bash
curl -X POST "http://127.0.0.1:8000/upload?filename=paper.pdf" \
  -H "Content-Type: application/pdf" \
  --data-binary "@paper.pdf"
```

2. Ingest uploaded PDFs.

```bash
curl -X POST "http://127.0.0.1:8000/ingest"
```

3. Ask a research question.

```bash
curl -X POST "http://127.0.0.1:8000/research" \
  -H "Content-Type: application/json" \
  -d "{\"user_input\":\"Summarize the key findings and cite sources.\"}"
```

4. Example response shape.

```json
{
  "status": "success",
  "output": "The document says ... [paper.pdf, page 2]"
}
```

## Files

1. `main.py` defines the FastAPI app and API routes.
2. `agent.py` defines the tool-calling research agent.
3. `rag_pipeline.py` loads PDFs, chunks text, builds embeddings, and loads the retriever.
4. `requirements.txt` lists the Python packages needed to run the API.
