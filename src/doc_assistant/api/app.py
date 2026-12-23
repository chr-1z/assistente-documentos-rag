"""Camada HTTP: valida a entrada, chama o serviço e formata a saída."""
import json
import re
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from ..ingestion.extractors import ExtractionError
from ..service import DocumentAssistant, build_assistant

WEB_DIR = Path(__file__).parent.parent / "web"


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)


def create_app(assistant: DocumentAssistant | None = None) -> FastAPI:
    assistant = assistant or build_assistant()
    app = FastAPI(title="Assistente de Documentos")

    @app.get("/", include_in_schema=False)
    def home():
        # no-cache: o navegador sempre confere se a tela mudou.
        return FileResponse(WEB_DIR / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/api/documents")
    def list_documents():
        return assistant.store.list_documents()

    @app.post("/api/documents", status_code=201)
    def upload_document(file: UploadFile):
        # Lê no máximo 1 byte além do limite, para não carregar arquivos enormes.
        content = file.file.read(assistant.settings.max_file_mb * 1024 * 1024 + 1)
        name = Path((file.filename or "documento.pdf").replace("\\", "/")).name
        try:
            return assistant.ingest(content, name)
        except ExtractionError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/api/documents/{document_id}/file")
    def open_document(document_id: str):
        path = assistant.file_path(_valid_id(document_id))
        if not path.exists():
            raise HTTPException(404, "Documento não encontrado.")
        return FileResponse(path, media_type="application/pdf", content_disposition_type="inline")

    @app.delete("/api/documents/{document_id}", status_code=204)
    def delete_document(document_id: str):
        if not assistant.delete(_valid_id(document_id)):
            raise HTTPException(404, "Documento não encontrado.")

    @app.post("/api/ask")
    def ask(body: Question):
        return assistant.ask(body.question.strip())

    @app.post("/api/ask/stream")
    def ask_stream(body: Question):
        """Uma linha de JSON por atualização; a última traz a resposta definitiva."""
        answers = assistant.ask_stream(body.question.strip())
        lines = (json.dumps(asdict(a), ensure_ascii=False) + "\n" for a in answers)
        return StreamingResponse(lines, media_type="application/x-ndjson")

    return app


def _valid_id(document_id: str) -> str:
    """O id vira nome de arquivo, então só aceitamos o formato que nós geramos."""
    if not re.fullmatch(r"[0-9a-f]{16}", document_id):
        raise HTTPException(404, "Documento não encontrado.")
    return document_id
