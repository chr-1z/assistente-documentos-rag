"""PDF -> texto por página, com OCR apenas nas páginas que precisam.

Um mesmo PDF pode misturar páginas digitais e escaneadas, então a decisão é
tomada página a página, e não pelo arquivo inteiro.
"""
import threading
from pathlib import Path

import pypdfium2 as pdfium
import pytesseract

from ..models import PageText

MIN_NATIVE_CHARS = 20  # menos que isso: tratamos a página como imagem
OCR_DPI = 300

# O PDFium não é seguro para uso simultâneo, e a API atende em várias threads.
_pdfium_lock = threading.Lock()


class ExtractionError(Exception):
    """Erro com mensagem que pode ser mostrada ao usuário."""


def configure_tesseract(cmd: str) -> None:
    if cmd:
        pytesseract.pytesseract.tesseract_cmd = cmd


def extract_pages(pdf_path: Path, ocr_lang: str = "por", max_pages: int = 100) -> list[PageText]:
    with _pdfium_lock:
        try:
            pdf = pdfium.PdfDocument(pdf_path)
        except pdfium.PdfiumError as exc:
            raise ExtractionError("Não foi possível abrir o PDF (corrompido ou com senha).") from exc
        try:
            if len(pdf) > max_pages:
                raise ExtractionError(f"O PDF tem {len(pdf)} páginas; o limite é {max_pages}.")
            pages = [_extract_page(pdf[i], i + 1, ocr_lang) for i in range(len(pdf))]
        finally:
            pdf.close()

    pages = [p for p in pages if p.text]
    if not pages:
        raise ExtractionError("Nenhum texto encontrado no PDF, nem com OCR.")
    return pages


def _extract_page(page, number: int, ocr_lang: str) -> PageText:
    native = page.get_textpage().get_text_bounded().strip()
    if len(native) >= MIN_NATIVE_CHARS:
        return PageText(number, native, "nativo")

    image = page.render(scale=OCR_DPI / 72, grayscale=True).to_pil()
    text, confidence = _run_ocr(image, ocr_lang)
    if not text:  # página só com um título curto, por exemplo
        return PageText(number, native, "nativo")
    return PageText(number, text, "ocr", confidence)


def _run_ocr(image, lang: str) -> tuple[str, float | None]:
    """Devolve o texto e a confiança média que o Tesseract atribuiu às palavras."""
    try:
        data = pytesseract.image_to_data(image, lang=lang, output_type=pytesseract.Output.DICT)
    except pytesseract.TesseractNotFoundError as exc:
        raise ExtractionError(
            "Tesseract não encontrado. Instale-o ou ajuste TESSERACT_CMD no .env."
        ) from exc
    except pytesseract.TesseractError as exc:
        raise ExtractionError(f"Falha no OCR (o idioma '{lang}' está instalado?).") from exc

    lines: dict[tuple, list[str]] = {}
    confidences = []
    for i, word in enumerate(data["text"]):
        if not word.strip():
            continue
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        lines.setdefault(key, []).append(word)
        confidences.append(float(data["conf"][i]))

    text = "\n".join(" ".join(words) for words in lines.values())
    return text, round(sum(confidences) / len(confidences), 1) if confidences else None
