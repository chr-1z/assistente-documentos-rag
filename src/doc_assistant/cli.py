"""PONTO DE ENTRADA: python -m doc_assistant <comando>"""
import argparse
import logging
import sys
from pathlib import Path

from .config import Settings
from .ingestion.extractors import ExtractionError, configure_tesseract


def main() -> int:
    parser = argparse.ArgumentParser(prog="doc_assistant")
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="abre a aplicação web")
    serve.add_argument("--port", type=int, default=8000)
    commands.add_parser("check", help="confere se o ambiente está pronto")
    ingest = commands.add_parser("ingest", help="adiciona PDFs à base")
    ingest.add_argument("files", nargs="+", type=Path)
    ask = commands.add_parser("ask", help="faz uma pergunta")
    ask.add_argument("question")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("google_genai").setLevel(logging.WARNING)

    if args.command == "serve":
        import uvicorn

        from .api.app import create_app
        from .service import build_assistant

        assistant = build_assistant()
        # Carrega o modelo de embeddings já na abertura, e não na primeira pergunta.
        print("Carregando o modelo de busca...")
        assistant.embedder.encode(["aquecimento"])

        # 127.0.0.1: só esta máquina acessa. Não há login neste protótipo.
        uvicorn.run(create_app(assistant), host="127.0.0.1", port=args.port)
        return 0
    if args.command == "check":
        return check(Settings())

    from .service import build_assistant

    assistant = build_assistant()
    if args.command == "ingest":
        failed = False
        for file in args.files:
            try:
                r = assistant.ingest(file.read_bytes(), file.name)
                note = " (já estava na base)" if r.from_cache else ""
                print(f"{r.name}: {r.pages} páginas, {r.ocr_pages} com OCR, {r.chunks} trechos{note}")
            except (ExtractionError, OSError) as exc:
                failed = True
                print(f"{file}: {exc}", file=sys.stderr)
        return int(failed)

    answer = assistant.ask(args.question)
    print(answer.text)
    for hit in answer.hits:
        print(f"  - {hit.chunk.document_name}, página {hit.chunk.page} (similaridade {hit.score})")
    return 0


def check(settings: Settings) -> int:
    """Testa cada dependência de verdade, inclusive uma chamada curta ao Gemini."""
    import pytesseract

    from .knowledge.embedder import LocalEmbedder
    from .llm.gemini import GeminiClient

    def ocr():
        configure_tesseract(settings.tesseract_cmd)
        if settings.ocr_lang not in pytesseract.get_languages():
            raise RuntimeError(f"idioma '{settings.ocr_lang}' não instalado no Tesseract")

    def llm():
        client = GeminiClient(settings.gemini_api_key, settings.gemini_model)
        list(client.stream("Responda found=true, sources=[1] e answer='ok'.", "teste"))

    ok = True
    for label, test in (
        ("OCR (Tesseract)", ocr),
        ("Embeddings (baixa o modelo na 1ª vez)", lambda: LocalEmbedder(settings.embedding_model).encode(["teste"])),
        (f"LLM ({settings.gemini_model})", llm),
    ):
        try:
            test()
            print(f"[ok]    {label}")
        except Exception as exc:  # diagnóstico: qualquer falha interessa
            ok = False
            print(f"[falha] {label}: {exc}")
    return 0 if ok else 1
