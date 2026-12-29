"""PDF -> texto por página, com OCR apenas nas páginas que precisam.

Um mesmo PDF pode misturar páginas digitais e escaneadas, então a decisão é
tomada página a página, e não pelo arquivo inteiro.
"""
import threading
from pathlib import Path

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
import pytesseract

from ..models import REVIEW_BELOW, PageText
from .imaging import clean_page

MIN_NATIVE_CHARS = 20  # menos que isso: tratamos a página como imagem
STAMP_CHARS = 500  # página que é uma foto, com até isso de texto digital: pode ser só um carimbo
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
    maybe_stamp = len(native) < STAMP_CHARS and _is_photo(page)
    if len(native) >= MIN_NATIVE_CHARS and not maybe_stamp:
        return PageText(number, native, "nativo")

    image = page.render(scale=OCR_DPI / 72, grayscale=True).to_pil()
    text, confidence = _read_image(image, ocr_lang)
    if len(text) <= len(native) * 1.2:  # o OCR não achou nada além do texto digital
        return PageText(number, native, "nativo")
    return PageText(number, text, "ocr", confidence)


def _is_photo(page) -> bool:
    """Uma imagem cobre quase toda a página?"""
    area = page.get_width() * page.get_height()
    for image in page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_IMAGE], max_depth=3):
        left, bottom, right, top = image.get_bounds()
        if (right - left) * (top - bottom) >= 0.8 * area:
            return True
    return False


def _read_image(image, lang: str) -> tuple[str, float | None]:
    """Lê a página. Se a confiança for baixa, ela pode estar girada: tenta as outras posições."""
    best = _run_ocr(clean_page(image), lang)
    for angle in (90, 180, 270):
        if best[1] is not None and best[1] >= REVIEW_BELOW:
            break
        turned = _run_ocr(clean_page(image.rotate(angle, expand=True)), lang)
        best = max(best, turned, key=lambda result: result[1] or 0)
    return best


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
