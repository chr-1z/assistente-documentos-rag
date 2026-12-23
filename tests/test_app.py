"""PDFs, OCR, SQLite e API são reais. Só o modelo de embeddings e o LLM são simulados."""
import re
import unicodedata
import zlib
from pathlib import Path
from types import SimpleNamespace

import httpx2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from google.genai import errors

from doc_assistant.api.app import create_app
from doc_assistant.config import Settings
from doc_assistant.ingestion.chunking import split_text
from doc_assistant.ingestion.extractors import extract_pages
from doc_assistant.knowledge.store import KnowledgeStore
from doc_assistant.llm.base import LLMError, LLMResponse
from doc_assistant.llm.gemini import RETRY_WAITS, GeminiClient
from doc_assistant.service import DocumentAssistant

SAMPLES = Path(__file__).parent.parent / "sample_docs"
SCANNED = SAMPLES / "contrato-escaneado.pdf"
DIGITAL = SAMPLES / "guia-do-colaborador.pdf"


class WordEmbedder:
    """Vetor por contagem de palavras: previsível e sem baixar modelo."""

    name = "teste"
    calls = 0

    def encode(self, texts):
        self.calls += 1
        out = np.zeros((len(texts), 2048), dtype=np.float32)
        for row, text in zip(out, texts):
            plain = unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode()
            for word in re.findall(r"\w{4,}", plain):
                row[zlib.crc32(word.encode()) % 2048] += 1
            row /= np.linalg.norm(row) or 1
        return out


class FakeLLM:
    def __init__(self):
        self.prompts = []
        self.response = LLMResponse(True, "ok", [1], 100, 10)

    def answer(self, system, prompt):
        self.prompts.append(prompt)
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


@pytest.fixture
def assistant(tmp_path):
    return DocumentAssistant(
        Settings(data_dir=tmp_path, min_score=0.1), KnowledgeStore(tmp_path / "k.db"), WordEmbedder(), FakeLLM()
    )


def test_scanned_pdf_goes_through_ocr():
    [page] = extract_pages(SCANNED)
    assert page.source == "ocr" and page.ocr_confidence > 80
    assert "2.350,00" in page.text and "60 dias" in page.text


def test_digital_pdf_skips_ocr():
    pages = extract_pages(DIGITAL)
    assert [(p.page, p.source) for p in pages] == [(1, "nativo"), (2, "nativo")]


def test_chunks_overlap_and_keep_every_word():
    words = [f"palavra{i}" for i in range(200)]
    chunks = split_text(" ".join(words), target_chars=300)
    assert len(chunks) > 1
    assert chunks[1].split()[0] in chunks[0].split()
    assert set(" ".join(chunks).split()) == set(words)


def test_question_about_scan_cites_scan_and_page(assistant):
    assistant.ingest(DIGITAL.read_bytes(), DIGITAL.name)
    assistant.ingest(SCANNED.read_bytes(), SCANNED.name)
    answer = assistant.ask("Em quanto tempo atendem chamados de emergência?")
    assert answer.status == "respondida"
    assert (answer.hits[0].chunk.document_name, answer.hits[0].chunk.page) == (SCANNED.name, 1)
    assert "6 horas" in assistant.llm.prompts[0]


def test_same_file_is_not_processed_twice(assistant):
    assert not assistant.ingest(SCANNED.read_bytes(), "a.pdf").from_cache
    calls = assistant.embedder.calls
    assert assistant.ingest(SCANNED.read_bytes(), "b.pdf").from_cache
    assert assistant.embedder.calls == calls


def test_irrelevant_question_does_not_spend_tokens(assistant):
    assistant.ingest(DIGITAL.read_bytes(), DIGITAL.name)
    assert assistant.ask("xilofone zebra").status == "nao_encontrada"
    assert assistant.llm.prompts == []


def test_invented_source_is_rejected(assistant):
    assistant.ingest(DIGITAL.read_bytes(), DIGITAL.name)
    assistant.llm.response = LLMResponse(True, "inventado", [99])
    assert assistant.ask("Como pedir férias pelo portal?").status == "nao_encontrada"


def test_llm_down_still_returns_excerpts(assistant):
    assistant.ingest(DIGITAL.read_bytes(), DIGITAL.name)
    assistant.llm.response = LLMError("fora do ar")
    answer = assistant.ask("Como pedir férias pelo portal?")
    assert answer.status == "sem_llm" and answer.hits


def gemini_with(*results):
    results, waits = list(results), []

    def generate_content(**_):
        result = results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    return GeminiClient("chave", "modelo", client=client, sleep=waits.append), waits


def api_error(code):
    return errors.APIError(code, {"error": {"message": "x", "status": "x"}})


def test_gemini_retries_on_rate_limit():
    good = SimpleNamespace(text='{"found": true, "answer": "ok", "sources": [1]}', usage_metadata=None)
    client, waits = gemini_with(api_error(429), good)
    assert client.answer("s", "p").answer == "ok"
    assert waits == [RETRY_WAITS[0]]


def test_gemini_does_not_retry_bad_key():
    client, waits = gemini_with(api_error(400))
    with pytest.raises(LLMError):
        client.answer("s", "p")
    assert waits == []


def test_gemini_retries_once_when_call_hangs():
    good = SimpleNamespace(text='{"found": true, "answer": "ok", "sources": [1]}', usage_metadata=None)
    client, _ = gemini_with(httpx2.ReadTimeout("x"), good)
    assert client.answer("s", "p").answer == "ok"
    client, _ = gemini_with(httpx2.ReadTimeout("x"), httpx2.ReadTimeout("x"))
    with pytest.raises(LLMError):
        client.answer("s", "p")


def test_api_full_flow(assistant):
    client = TestClient(create_app(assistant))
    assert "Assistente de Documentos" in client.get("/").text
    uploaded = client.post("/api/documents", files={"file": ("contrato.pdf", SCANNED.read_bytes())})
    assert uploaded.status_code == 201 and uploaded.json()["ocr_pages"] == 1
    doc = uploaded.json()["document_id"]
    assert client.get(f"/api/documents/{doc}/file").content.startswith(b"%PDF-")
    assert client.post("/api/ask", json={"question": "Qual o valor mensal?"}).json()["hits"][0]["chunk"]["page"] == 1
    assert client.delete(f"/api/documents/{doc}").status_code == 204
    assert client.get("/api/documents").json() == []


def test_api_rejects_fake_and_broken_pdf(assistant):
    client = TestClient(create_app(assistant))
    for content in (b"nao sou pdf", b"%PDF-1.7 quebrado"):
        assert client.post("/api/documents", files={"file": ("x.pdf", content)}).status_code == 422
    assert list(assistant.files_dir.iterdir()) == []
