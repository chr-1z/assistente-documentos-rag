"""Gera os PDFs fictícios de sample_docs: um digital e um simulando escaneamento."""
import io
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
from PIL import Image
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

OUT = Path(__file__).parent.parent / "sample_docs"

GUIA = [
    ("Guia do Colaborador - Empresa Exemplo (fictícia)", [
        "Férias: o pedido deve ser feito com pelo menos 45 dias de antecedência, pelo portal interno. A liderança tem 5 dias úteis para aprovar ou sugerir outra data.",
        "As férias podem ser divididas em até três períodos, desde que um deles tenha no mínimo 14 dias corridos.",
    ]),
    ("Trabalho remoto e equipamentos", [
        "O trabalho remoto é permitido até três dias por semana. As terças-feiras são presenciais para todas as equipes.",
        "A empresa oferece um auxílio de R$ 120,00 por mês para internet e energia, pago junto com o salário.",
        "Em caso de perda ou roubo do notebook, avise o suporte em até 24 horas pelo ramal 4410.",
    ]),
]
CONTRATO = [
    ("Contrato de Manutenção de Ar-Condicionado (fictício)", [
        "Contratante: Empresa Exemplo Ltda. Contratada: Clima Bom Serviços Ltda.",
        "Cláusula 1. A contratada fará a limpeza e a revisão de 18 aparelhos de ar-condicionado a cada três meses.",
        "Cláusula 2. O valor mensal é de R$ 2.350,00, com vencimento todo dia 10. O atraso gera multa de 2%.",
        "Cláusula 3. Chamados de emergência devem ser atendidos em até 6 horas.",
        "Cláusula 4. O contrato vale até 30 de setembro de 2027 e pode ser cancelado com aviso prévio de 60 dias.",
    ]),
]


def render(sections) -> bytes:
    styles, story, buffer = getSampleStyleSheet(), [], io.BytesIO()
    styles["BodyText"].fontSize, styles["BodyText"].leading = 12, 18
    for i, (title, paragraphs) in enumerate(sections):
        if i:
            story.append(PageBreak())
        story += [Paragraph(title, styles["Heading1"]), Spacer(1, 12)]
        for text in paragraphs:
            story += [Paragraph(text, styles["BodyText"]), Spacer(1, 10)]
    SimpleDocTemplate(buffer, pagesize=A4).build(story)
    return buffer.getvalue()


def scan(pdf_bytes: bytes, path: Path) -> None:
    """Transforma cada página em imagem levemente torta e com ruído, sem texto."""
    rng, images = np.random.default_rng(7), []
    for page in pdfium.PdfDocument(pdf_bytes):
        image = page.render(scale=200 / 72, grayscale=True).to_pil()
        image = image.rotate(0.6, fillcolor=255, resample=Image.Resampling.BICUBIC)
        pixels = np.asarray(image, dtype=np.float32) * 0.93 + rng.normal(0, 9, (image.height, image.width))
        images.append(Image.fromarray(pixels.clip(0, 255).astype(np.uint8)))
    images[0].save(path, save_all=True, append_images=images[1:], resolution=200)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    (OUT / "guia-do-colaborador.pdf").write_bytes(render(GUIA))
    scan(render(CONTRATO), OUT / "contrato-escaneado.pdf")
