"""Contrato que qualquer LLM precisa cumprir. O resto do código só conhece isto."""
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
    def answer(self, system: str, prompt: str) -> LLMResponse: ...
