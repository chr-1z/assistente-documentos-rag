"""PONTO DE CONTATO COM O LLM: a única parte do projeto que chama o Gemini."""
import logging
import time
from collections.abc import Iterator

import httpx2
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, ValidationError
from pydantic_core import from_json

from .base import LLMError, LLMResponse

log = logging.getLogger(__name__)

RETRY_WAITS = (2, 5, 10)  # segundos
TIMEOUT_MS = 8_000  # o normal é 1 a 3 s; acima disso, vale tentar de novo
SERVER_TIMEOUT_S = "10"
RETRYABLE = {429, 500, 503}  # limite de uso ou instabilidade: vale tentar de novo


class GeminiOutput(BaseModel):
    """Formato exigido do modelo, para não depender de interpretar texto livre.

    A ordem importa: found e sources vêm antes de answer. Assim conferimos as
    fontes antes de mostrar a primeira palavra da resposta.
    """

    found: bool
    sources: list[int]
    answer: str


class GeminiClient:
    def __init__(self, api_key: str, model: str, client=None, sleep=time.sleep):
        self._api_key = api_key
        self._model = model
        self._client = client
        self._sleep = sleep

    def stream(self, system: str, prompt: str) -> Iterator[LLMResponse]:
        text, usage = "", None
        for part in self._parts(system, prompt):
            text += part.text or ""
            usage = part.usage_metadata or usage
            partial = _read_partial(text)
            if partial:
                yield partial

        try:
            output = GeminiOutput.model_validate_json(text)
        except ValidationError as exc:
            raise LLMError("O Gemini devolveu uma resposta fora do formato esperado.") from exc
        yield LLMResponse(
            output.found, output.answer, output.sources,
            input_tokens=(usage.prompt_token_count or 0) if usage else 0,
            output_tokens=(usage.candidates_token_count or 0) if usage else 0,
        )

    def _parts(self, system: str, prompt: str):
        first, rest = self._open_with_retry(system, prompt)
        yield first
        try:
            yield from rest
        except (errors.APIError, httpx2.HTTPError) as exc:  # caiu no meio da resposta
            log.error("Resposta do Gemini interrompida: %s", exc)
            raise LLMError("A resposta do Gemini foi interrompida.") from exc

    def _open_with_retry(self, system: str, prompt: str):
        """Abre a chamada e espera o primeiro pedaço. Até aqui é seguro repetir."""
        client = self._get_client()
        connection_failed = False
        for wait in (*RETRY_WAITS, None):
            try:
                parts = iter(client.models.generate_content_stream(
                    model=self._model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system,
                        temperature=0,  # extração de fatos: queremos a resposta mais estável
                        response_mime_type="application/json",
                        response_schema=GeminiOutput,
                    ),
                ))
                return next(parts), parts
            except StopIteration as exc:
                raise LLMError("O Gemini devolveu uma resposta vazia.") from exc
            except errors.APIError as exc:
                if exc.code not in RETRYABLE or wait is None:
                    log.error("Gemini falhou: %s", exc)
                    raise LLMError(f"O Gemini recusou a chamada (código {exc.code}).") from exc
                log.warning("Gemini respondeu %s; nova tentativa em %ss", exc.code, wait)
                self._sleep(wait)
            except httpx2.HTTPError as exc:
                # Uma chamada travada costuma passar na segunda tentativa. Só uma,
                # para quem está na tela não esperar demais.
                if connection_failed:
                    raise LLMError("O Gemini não respondeu.") from exc
                connection_failed = True
                log.warning("Gemini não respondeu (%s); tentando de novo", type(exc).__name__)

    def _get_client(self):
        if self._client is None:
            if not self._api_key:
                raise LLMError("GEMINI_API_KEY não configurada no arquivo .env.")
            # Sem reaproveitar conexões: uma que ficou ociosa pode cair sem aviso, e a
            # pergunta seguinte fica esperando uma resposta que não vem.
            limits = httpx2.Limits(max_keepalive_connections=0)
            options = types.HttpOptions(
                timeout=TIMEOUT_MS,
                # O SDK repassa o nosso limite ao servidor, que recusa prazos abaixo de 10 s.
                headers={"X-Server-Timeout": SERVER_TIMEOUT_S},
                client_args={"limits": limits},
            )
            self._client = genai.Client(api_key=self._api_key, http_options=options)
        return self._client


def _read_partial(text: str) -> LLMResponse | None:
    """Lê o JSON ainda incompleto. Só vale quando answer já começou, depois de sources."""
    try:
        data = from_json(text, allow_partial="trailing-strings")
    except ValueError:
        return None
    if not isinstance(data, dict) or list(data)[:3] != ["found", "sources", "answer"]:
        return None
    return LLMResponse(data["found"], data["answer"], data["sources"])
