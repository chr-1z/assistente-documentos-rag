"""Contrato que qualquer LLM precisa cumprir. O resto do código só conhece isto."""
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Protocol


@dataclass
class LLMResponse:
    found: bool
    answer: str
    sources: list[int]  # números dos trechos usados, começando em 1
    input_tokens: int = 0
    output_tokens: int = 0


class LLMError(Exception):
    """LLM indisponível ou resposta inválida. A mensagem pode ir para a tela."""


class LLMClient(Protocol):
    def stream(self, system: str, prompt: str) -> Iterator[LLMResponse]:
        """Entrega a resposta conforme ela é gerada.

        Cada item traz todo o texto até ali; o último é a resposta completa.
        """
        ...
