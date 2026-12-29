"""Conserta a imagem da página antes do OCR: fundo escuro e página inclinada.

Só mexe quando há defeito. Página boa passa direto, sem risco de piorar.
"""
import numpy as np
from PIL import Image, ImageFilter, ImageOps

CLEAN_BACKGROUND = 235  # 255 é branco; papel mais escuro que isso é clareado
MIN_SKEW, MAX_SKEW = 1.0, 7.0  # graus


def clean_page(image: Image.Image) -> Image.Image:
    if np.median(np.asarray(image)) < CLEAN_BACKGROUND:
        image = _flatten_background(image)
    angle = _skew_angle(image)
    if abs(angle) < MIN_SKEW:
        return image
    return image.rotate(angle, expand=True, fillcolor=255, resample=Image.Resampling.BICUBIC)


def _flatten_background(image: Image.Image) -> Image.Image:
    """Divide a página pelo próprio fundo: some a sombra e o texto claro escurece."""
    small = image.resize((max(1, image.width // 4), max(1, image.height // 4)))
    background = small.filter(ImageFilter.MaxFilter(9)).filter(ImageFilter.GaussianBlur(25)).resize(image.size)
    ratio = np.asarray(image, np.float32) / np.maximum(np.asarray(background, np.float32), 1)
    return ImageOps.autocontrast(Image.fromarray((ratio * 255).clip(0, 255).astype(np.uint8)), cutoff=(1, 0))


def _skew_angle(image: Image.Image) -> float:
    """Testa ângulos e fica com o que separa melhor as linhas de texto dos espaços."""
    small = image.copy()
    small.thumbnail((900, 900))
    around = np.asarray(small.filter(ImageFilter.GaussianBlur(12)), np.float32)
    ink = Image.fromarray(((np.asarray(small, np.float32) - around < -12) * 255).astype(np.uint8))

    def sharpness(angle: float) -> float:
        rows = np.asarray(ink.rotate(angle), np.float32).sum(axis=1)
        return float((np.diff(rows) ** 2).sum())

    rough = max(np.arange(-MAX_SKEW, MAX_SKEW + 0.1, 0.5), key=sharpness)
    return float(max(np.arange(rough - 0.4, rough + 0.41, 0.1), key=sharpness))
