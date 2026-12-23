"""PONTO DE CONTATO COM O LLM: a única parte do projeto que chama o Gemini."""
import logging
import time

import httpx2
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, ValidationError

from .base import LLMError, LLMResponse

log = logging.getLogger(__name__)

RETRY_WAITS = (2, 5, 10)  # segundos
TIMEOUT_MS = 8_000  # o normal é 1 a 3 s; acima disso, vale tentar de novo
RETRYABLE = {429, 500, 503}  # limite de uso ou instabilidade: vale tentar de novo


class GeminiOutput(BaseModel):
    """Formato exigido do modelo, para não depender de interpretar texto livre."""

    found: bool
    answer: str
    sources: list[int]


class GeminiClient:
    def __init__(self, api_key: str, model: str, client=None, sleep=time.sleep):
        self._api_key = api_key
        self._model = model
        self._client = client
        self._sleep = sleep

    def answer(self, system: str, prompt: str) -> LLMResponse:
        if self._client is None:
            if not self._api_key:
                raise LLMError("GEMINI_API_KEY não configurada no arquivo .env.")
            # Sem reaproveitar conexões: uma que ficou ociosa pode cair sem aviso, e a
            # pergunta seguinte fica esperando uma resposta que não vem.
            limits = httpx2.Limits(max_keepalive_connections=0)
            options = types.HttpOptions(timeout=TIMEOUT_MS, client_args={"limits": limits})
            self._client = genai.Client(api_key=self._api_key, http_options=options)

        response = self._call_with_retry(system, prompt)
        try:
            output = GeminiOutput.model_validate_json(response.text or "")
        except ValidationError as exc:
            raise LLMError("O Gemini devolveu uma resposta fora do formato esperado.") from exc

        usage = response.usage_metadata
        return LLMResponse(
            output.found, output.answer, output.sources,
            input_tokens=(usage.prompt_token_count or 0) if usage else 0,
            output_tokens=(usage.candidates_token_count or 0) if usage else 0,
        )

    def _call_with_retry(self, system: str, prompt: str):
        connection_failed = False
        for wait in (*RETRY_WAITS, None):
            try:
                return self._client.models.generate_content(
                    model=self._model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system,
                        temperature=0,  # extração de fatos: queremos a resposta mais estável
                        response_mime_type="application/json",
                        response_schema=GeminiOutput,
                    ),
                )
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
