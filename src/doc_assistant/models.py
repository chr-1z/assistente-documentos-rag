"""Objetos que circulam entre as camadas."""
from dataclasses import dataclass, field


@dataclass
class PageText:
    page: int  # começa em 1, igual ao leitor de PDF
    text: str
    source: str  # "nativo" ou "ocr"
    ocr_confidence: float | None = None  # 0 a 100, só quando veio de OCR


@dataclass
class Chunk:
    document_id: str
    document_name: str
    page: int
    text: str
    source: str
    ocr_confidence: float | None = None

    def text_for_embedding(self) -> str:
        """Enriquecimento: o vetor também carrega o nome do documento.

        Um trecho como "o prazo é de 30 dias" não diz de que assunto trata;
        com o nome do documento junto, a busca tem esse contexto.
        """
        return f"Documento: {self.document_name}\n{self.text}"


@dataclass
class SearchHit:
    chunk: Chunk
    score: float


@dataclass
class IngestResult:
    document_id: str
    name: str
    pages: int
    ocr_pages: int
    chunks: int
    from_cache: bool


@dataclass
class Answer:
    status: str  # "respondendo" (parcial), "respondida", "nao_encontrada" ou "sem_llm"
    text: str
    hits: list[SearchHit] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
