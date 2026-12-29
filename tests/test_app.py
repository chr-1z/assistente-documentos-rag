"""PDFs, OCR, SQLite e API são reais. Só o modelo de embeddings e o LLM são simulados."""
import io
import json
import re
import unicodedata
import zlib
from pathlib import Path
from types import SimpleNamespace

import httpx2
import numpy as np
import pypdfium2 as pdfium
import pytest
from fastapi.testclient import TestClient
from google.genai import errors
from PIL import Image, ImageFilter
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

from doc_assistant.api.app import create_app
from doc_assistant.config import Settings
from doc_assistant.ingestion.chunking import split_text
from doc_assistant.ingestion.extractors import ExtractionError, extract_pages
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

    def stream(self, system, prompt):
        self.prompts.append(prompt)
        if isinstance(self.response, Exception):
            raise self.response
        full = self.response
        yield LLMResponse(full.found, full.answer[:1], full.sources)
        yield full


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


def scan_page(damage=lambda image: image, stamp=""):
    """O contrato de exemplo, com um defeito, em um PDF que é só imagem (e talvez um carimbo digital)."""
    image = damage(pdfium.PdfDocument(SCANNED)[0].render(scale=200 / 72, grayscale=True).to_pil())
    out = io.BytesIO()
    size = [pixels * 72 / 200 for pixels in image.size]
    c = canvas.Canvas(out, pagesize=size)
    c.drawImage(ImageReader(image), 0, 0, *size)
    c.setFont("Helvetica", 7)
    c.drawString(20, 10, stamp)
    c.save()
    return out.getvalue()


def shadow(image):
    a = np.asarray(image, np.float32)
    return Image.fromarray((130 + a / 255 * 60 - np.linspace(0, 40, a.shape[0])[:, None]).astype(np.uint8))


def ruined(image):
    return image.resize((image.width // 5, image.height // 5)).resize(image.size).filter(ImageFilter.GaussianBlur(3))


@pytest.mark.parametrize("damage", [
    lambda i: i.rotate(90, expand=True),
    lambda i: i.rotate(180),
    lambda i: i.rotate(3.7, expand=True, fillcolor=255),
    lambda i: i.rotate(-6, expand=True, fillcolor=255),
    shadow,
], ids=["girada 90", "girada 180", "inclinada 3,7", "inclinada -6", "sombra"])
def test_damaged_scan_is_fixed_before_ocr(tmp_path, damage):
    path = tmp_path / "scan.pdf"
    path.write_bytes(scan_page(damage))
    [page] = extract_pages(path)
    assert "2.350,00" in page.text and "60 dias" in page.text


def test_digital_stamp_does_not_hide_the_scan(tmp_path):
    path = tmp_path / "scan.pdf"
    path.write_bytes(scan_page(stamp="Protocolo 123 - Recebido em 12/09/2026"))
    [page] = extract_pages(path)
    assert page.source == "ocr" and "2.350,00" in page.text


def test_unreadable_page_asks_for_review(assistant):
    result = assistant.ingest(scan_page(ruined), "ruim.pdf")
    assert result.review_pages == 1
    assert assistant.store.list_documents()[0]["review_pages"] == 1
    assert assistant.ingest(SCANNED.read_bytes(), "bom.pdf").review_pages == 0


def test_same_name_replaces_old_version(assistant):
    old = assistant.ingest(DIGITAL.read_bytes(), "guia.pdf")
    new = assistant.ingest(SCANNED.read_bytes(), "guia.pdf")
    assert new.replaced and not old.replaced
    assert [d["id"] for d in assistant.store.list_documents()] == [new.document_id]
    assert not assistant.file_path(old.document_id).exists()


def test_broken_new_version_keeps_the_old_one(assistant):
    old = assistant.ingest(DIGITAL.read_bytes(), "guia.pdf")
    with pytest.raises(ExtractionError):
        assistant.ingest(b"%PDF-1.4 quebrado", "guia.pdf")
    assert [d["id"] for d in assistant.store.list_documents()] == [old.document_id]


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
    """Cada resultado é uma chamada: uma exceção, ou os pedaços de texto da resposta."""
    results, waits = list(results), []

    def generate_content_stream(**_):
        for part in results.pop(0):
            if isinstance(part, Exception):
                raise part
            yield SimpleNamespace(text=part, usage_metadata=None)

    client = SimpleNamespace(models=SimpleNamespace(generate_content_stream=generate_content_stream))
    return GeminiClient("chave", "modelo", client=client, sleep=waits.append), waits


def api_error(code):
    return errors.APIError(code, {"error": {"message": "x", "status": "x"}})


GOOD = ['{"found": true, "sour', 'ces": [1], "answer": "até ', 'três dias"}']


def test_gemini_streams_text_only_after_sources():
    client, _ = gemini_with(GOOD)
    responses = list(client.stream("s", "p"))
    assert [r.answer for r in responses] == ["até ", "até três dias", "até três dias"]
    assert all(r.sources == [1] for r in responses)


def test_gemini_retries_on_rate_limit():
    client, waits = gemini_with([api_error(429)], GOOD)
    assert list(client.stream("s", "p"))[-1].answer == "até três dias"
    assert waits == [RETRY_WAITS[0]]


def test_gemini_does_not_retry_bad_key():
    client, waits = gemini_with([api_error(400)])
    with pytest.raises(LLMError):
        list(client.stream("s", "p"))
    assert waits == []


def test_gemini_retries_once_when_call_hangs():
    client, _ = gemini_with([httpx2.ReadTimeout("x")], GOOD)
    assert list(client.stream("s", "p"))[-1].answer == "até três dias"
    client, _ = gemini_with([httpx2.ReadTimeout("x")], [httpx2.ReadTimeout("x")])
    with pytest.raises(LLMError):
        list(client.stream("s", "p"))


def test_gemini_interrupted_midway_is_reported():
    client, _ = gemini_with([*GOOD[:2], httpx2.ReadTimeout("x")])
    with pytest.raises(LLMError):
        list(client.stream("s", "p"))


def test_stream_never_shows_text_without_valid_source(assistant):
    assistant.ingest(DIGITAL.read_bytes(), DIGITAL.name)
    assistant.llm.response = LLMResponse(True, "inventado", [99])
    assert [a.status for a in assistant.ask_stream("Como pedir férias pelo portal?")] == ["nao_encontrada"]


def test_api_streams_partial_then_final(assistant):
    assistant.ingest(DIGITAL.read_bytes(), DIGITAL.name)
    response = TestClient(create_app(assistant)).post("/api/ask/stream", json={"question": "Como pedir férias?"})
    lines = [json.loads(line) for line in response.text.splitlines()]
    assert [(a["status"], a["text"]) for a in lines] == [
        ("respondendo", "o"), ("respondendo", "ok"), ("respondida", "ok"),
    ]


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
