"""Divide o texto em trechos com sobreposição, sem misturar páginas."""
from ..models import Chunk, PageText


def split_text(text: str, target_chars: int = 500, overlap_ratio: float = 0.15) -> list[str]:
    """Junta palavras até o tamanho alvo e repete o final no trecho seguinte.

    A sobreposição evita perder uma informação que caia bem na divisa.
    """
    words = text.split()
    chunks: list[str] = []
    current: list[str] = []
    size = 0
    new_words = 0  # palavras ainda não gravadas em nenhum trecho

    for word in words:
        current.append(word)
        size += len(word) + 1
        new_words += 1
        if size >= target_chars:
            chunks.append(" ".join(current))
            current = current[-max(1, round(len(current) * overlap_ratio)):]
            size = sum(len(w) + 1 for w in current)
            new_words = 0

    if new_words:
        chunks.append(" ".join(current))
    return chunks


def chunk_pages(document_id: str, document_name: str, pages: list[PageText]) -> list[Chunk]:
    """Cada trecho pertence a uma única página: é isso que permite citar a fonte."""
    return [
        Chunk(document_id, document_name, page.page, piece, page.source, page.ocr_confidence)
        for page in pages
        for piece in split_text(page.text)
    ]
