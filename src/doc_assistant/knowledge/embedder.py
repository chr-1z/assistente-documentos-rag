"""Texto -> vetor. Roda na própria máquina, sem custo por chamada."""
import threading
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    name: str

    def encode(self, texts: list[str]) -> np.ndarray: ...


class LocalEmbedder:
    def __init__(self, model_name: str):
        self.name = model_name
        self._model = None
        self._lock = threading.Lock()

    def encode(self, texts: list[str]) -> np.ndarray:
        with self._lock:
            if self._model is None:  # carrega só no primeiro uso
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(self.name)
            # Vetores normalizados: similaridade de cosseno vira produto escalar.
            vectors = self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vectors, dtype=np.float32)
