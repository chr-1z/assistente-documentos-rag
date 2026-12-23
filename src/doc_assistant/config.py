"""Configuração central. Tudo pode ser trocado por variável de ambiente (.env)."""
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _env(name: str, default: str):
    return field(default_factory=lambda: os.getenv(name) or default)


@dataclass(frozen=True)
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("DATA_DIR") or "data"))
    gemini_api_key: str = _env("GEMINI_API_KEY", "")
    gemini_model: str = _env("GEMINI_MODEL", "gemini-3.1-flash-lite")
    embedding_model: str = _env(
        "EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    tesseract_cmd: str = _env("TESSERACT_CMD", "")
    ocr_lang: str = _env("OCR_LANG", "por")
    top_k: int = field(default_factory=lambda: int(os.getenv("TOP_K") or 4))
    # Trechos abaixo desta similaridade são descartados antes de chamar o LLM.
    min_score: float = field(default_factory=lambda: float(os.getenv("MIN_SCORE") or 0.25))
    max_file_mb: int = 15
    max_pages: int = 100
