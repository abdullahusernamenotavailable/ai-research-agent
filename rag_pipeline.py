import os
import shutil
from pathlib import Path

from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

class RAGCore:
    def __init__(self, data_dir="data", db_dir="chroma_db"):
        base_dir = Path(__file__).resolve().parent
        self.data_dir = base_dir / data_dir
        self.db_dir = base_dir / db_dir

        self.embeddings = None
        self.vector_store = None

    def _get_embeddings(self):
        if self.embeddings is None:
            api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise RuntimeError(
                    "Missing Google API key. Set GOOGLE_API_KEY or GEMINI_API_KEY before running ingestion."
                )
            self.embeddings = GoogleGenerativeAIEmbeddings(
                model="models/embedding-001",
                google_api_key=api_key,
            )
        return self.embeddings

    def ingest_documents(self):
        if not self.data_dir.exists():
            self.data_dir.mkdir(parents=True, exist_ok=True)
            print(f"Created '{self.data_dir}' folder. Drop your PDFs in and run again.")
            return None

        pdf_files = list(self.data_dir.glob("*.pdf"))
        if not pdf_files:
            print("No PDF files found to ingest.")
            return None

        loader = PyPDFDirectoryLoader(self.data_dir)
        try:
            documents = loader.load()
        except Exception as exc:
            raise ValueError(
                "One or more PDFs in the data folder could not be read. "
                "Remove any invalid or corrupted PDF files and try again."
            ) from exc

        if not documents:
            print("No documents found to ingest.")
            return None

        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = text_splitter.split_documents(documents)

        if self.db_dir.exists():
            shutil.rmtree(self.db_dir)

        self.vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=self._get_embeddings(),
            persist_directory=str(self.db_dir),
        )

        print(f"Successfully ingested {len(chunks)} text chunks into {self.db_dir}")
        return self.vector_store.as_retriever(search_kwargs={"k": 3})

    def get_retriever(self):
        if self.vector_store is not None:
            return self.vector_store.as_retriever(search_kwargs={"k": 3})

        if self.db_dir.exists() and any(self.db_dir.iterdir()):
            self.vector_store = Chroma(
                persist_directory=str(self.db_dir),
                embedding_function=self._get_embeddings()
            )
            return self.vector_store.as_retriever(search_kwargs={"k": 3})
        return None
