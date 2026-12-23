"""Mede o OCR em páginas fictícias com defeitos conhecidos.

Uso: python scripts/medir_ocr.py   (precisa do extra dev: pip install -e ".[dev]")

Erro = letras erradas, a mais ou a menos, em relação ao texto certo (CER).
Fatos = quantos dados importantes (valores, prazos, endereços) saíram intactos.
As páginas são geradas aqui: os números comparam versões do código, não preveem
o acerto em documentos reais.
"""

import io
import re
import tempfile
import time
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
from PIL import Image, ImageFilter
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader, simpleSplit
from reportlab.pdfgen import canvas

from doc_assistant.ingestion.extractors import ExtractionError, extract_pages

W, H = A4
STAMP = "Protocolo 88213 - Recebido em 12/09/2026"


def carta(c):
    lines = []

    def put(txt, font="Helvetica", size=11, gap=8):
        nonlocal y
        for l in simpleSplit(txt, font, size, W - 130):
            c.setFont(font, size)
            c.drawString(65, y, l)
            lines.append(l)
            y -= size * 1.5
        y -= gap

    y = H - 80
    put("Contrato de Locação de Equipamentos (fictício)", "Helvetica-Bold", 16, 14)
    for p in [
        "Locadora: Aurora Máquinas Ltda. Locatária: Padaria Três Irmãos Ltda.",
        "Cláusula 1. A locadora entrega dois fornos industriais e uma câmara fria, instalados e testados, no endereço da locatária em até 12 dias úteis após a assinatura.",
        "Cláusula 2. O aluguel mensal é de R$ 3.480,00, com vencimento todo dia 15. O atraso gera multa de 2% e juros de 1% ao mês.",
        "Cláusula 3. A manutenção preventiva será feita a cada 90 dias, sem custo adicional. Peças danificadas por mau uso serão cobradas à parte.",
        "Cláusula 4. A devolução antecipada exige aviso por escrito com 45 dias de antecedência e pagamento de um aluguel adicional.",
        "Cláusula 5. O contrato vigora até 31 de março de 2028 e será renovado automaticamente se nenhuma das partes se manifestar.",
        "As partes elegem o foro da comarca de São Carlos para resolver qualquer questão relacionada a este contrato.",
    ]:
        put(p)
    return lines, ["R$ 3.480,00", "12 dias úteis", "31 de março de 2028", "45 dias", "São Carlos"]


def colunas(c):
    lines = ["Boletim Interno da Cooperativa (fictício)"]
    c.setFont("Times-Bold", 18)
    c.drawString(60, H - 80, lines[0])
    cols = [
        [
            "Reunião geral",
            "A próxima assembleia acontece no dia 18 de maio, às 19 horas, no salão da sede. A presença de todos os cooperados é importante, pois será votado o orçamento do segundo semestre.",
            "Coleta seletiva",
            "O caminhão passa às quartas-feiras pela manhã. Vidros quebrados devem ser embalados em caixa de papelão e identificados.",
        ],
        [
            "Horário da biblioteca",
            "A biblioteca funciona de segunda a sexta, das 8h30 às 17h. O empréstimo é de até quatro livros por pessoa, com prazo de 21 dias.",
            "Fundo de reserva",
            "O saldo atual do fundo é de R$ 27.915,40. A contribuição mensal permanece em R$ 85,00 por família até dezembro.",
        ],
    ]
    for x, col in zip((60, 315), cols):
        y = H - 125
        for i, t in enumerate(col):
            f, s = ("Times-Roman", 11.5) if i % 2 else ("Times-Bold", 13)
            for l in simpleSplit(t, f, s, 222):
                c.setFont(f, s)
                c.drawString(x, y, l)
                lines.append(l)
                y -= 17
            y -= 8
    return lines, ["18 de maio", "R$ 27.915,40", "prazo de 21 dias", "quatro livros", "às quartas-feiras"]


def tabela(c):
    lines = []

    def put(y, t, f="Helvetica", s=11, x=55):
        c.setFont(f, s)
        c.drawString(x, y, t)
        lines.append(t)

    put(H - 75, "Pedido de Compra 2045 (fictício)", "Helvetica-Bold", 16)
    put(H - 102, "Fornecedor: Papelaria Horizonte Ltda. Emissão: 07/08/2026")
    rows = [
        ["Item", "Quantidade", "Preço unitário", "Total"],
        ["Papel sulfite A4", "40", "R$ 28,90", "R$ 1.156,00"],
        ["Toner preto", "6", "R$ 312,50", "R$ 1.875,00"],
        ["Caneta azul", "150", "R$ 1,20", "R$ 180,00"],
        ["Grampeador", "8", "R$ 46,75", "R$ 374,00"],
        ["Pasta suspensa", "75", "R$ 3,40", "R$ 255,00"],
    ]
    xs, top, rh = [55, 215, 315, 430, 540], H - 130, 24
    for i, r in enumerate(rows):
        c.setFont("Helvetica-Bold" if not i else "Helvetica", 11)
        for x, t in zip(xs, r):
            c.drawString(x + 6, top - rh * i - 16, t)
        lines.append(" ".join(r))
    for i in range(len(rows) + 1):
        c.line(xs[0], top - rh * i, xs[-1], top - rh * i)
    for x in xs:
        c.line(x, top, x, top - rh * len(rows))
    y = top - rh * len(rows) - 30
    put(y, "Valor total do pedido: R$ 3.840,00", "Helvetica-Bold")
    put(y - 24, "Condição de pagamento: 30 dias após a entrega.")
    put(y - 48, "Entrega na Rua das Acácias, 742, das 9h às 16h.")
    return lines, [
        "Toner preto 6 R$ 312,50 R$ 1.875,00",
        "Pasta suspensa 75 R$ 3,40 R$ 255,00",
        "R$ 3.840,00",
        "Rua das Acácias, 742",
        "30 dias após",
    ]


def render(pdf, dpi):
    return pdfium.PdfDocument(pdf)[0].render(scale=dpi / 72, grayscale=True).to_pil()


def pixels(image, change):
    return Image.fromarray(change(np.asarray(image, np.float32)).clip(0, 255).astype(np.uint8))


def defects(pdf):
    rng = np.random.default_rng(3)

    def tilt(angle):
        return render(pdf, 300).rotate(angle, expand=True, fillcolor=255, resample=Image.Resampling.BICUBIC)

    return {
        "limpa": render(pdf, 300),
        "150 dpi": render(pdf, 150),
        "ruído e desfoque": pixels(
            render(pdf, 200).filter(ImageFilter.GaussianBlur(1.3)), lambda a: a + rng.normal(0, 22, a.shape)
        ),
        "apagada, com sombra": pixels(
            render(pdf, 200),
            lambda a: (
                150 + a / 255 * 55 - np.linspace(0, 45, a.shape[1])[None, :] + rng.normal(0, 3, a.shape)
            ),
        ),
        "inclinada 2 graus": tilt(2),
        "inclinada 5 graus": tilt(-5),
        "girada 90": render(pdf, 300).rotate(90, expand=True),
        "girada 180": render(pdf, 300).rotate(180),
        "girada 270": render(pdf, 300).rotate(270, expand=True),
        "com carimbo digital": render(pdf, 300),
    }


def scan_pdf(image, stamp=""):
    page = A4 if image.height >= image.width else A4[::-1]
    out, jpeg = io.BytesIO(), io.BytesIO()
    image.save(jpeg, "JPEG", quality=85)
    c = canvas.Canvas(out, pagesize=page)
    c.drawImage(ImageReader(jpeg), 0, 0, *page)
    c.setFont("Helvetica", 7)
    c.drawString(40, 30, stamp)
    c.save()
    return out.getvalue()


def plain(text):
    return re.sub(r"\s+", " ", text.replace("|", " ")).strip()


def edit_distance(a, b):
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[-1] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def main():
    print(f"{'página':<10}{'defeito':<22}{'erro':>7}{'fatos':>7}{'confiança':>11}{'segundos':>10}")
    found = total = 0
    for make in (carta, colunas, tabela):
        buffer = io.BytesIO()
        c = canvas.Canvas(buffer, pagesize=A4)
        lines, facts = make(c)
        c.save()
        for defect, image in defects(buffer.getvalue()).items():
            stamp = STAMP if "carimbo" in defect else ""
            expected = plain(" ".join(lines) + " " + stamp)
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "pagina.pdf"
                path.write_bytes(scan_pdf(image, stamp))
                start = time.perf_counter()
                try:
                    [page] = extract_pages(path)
                    text, confidence = plain(page.text), page.ocr_confidence
                except ExtractionError:
                    text, confidence = "", None
                seconds = time.perf_counter() - start
            error = 100 * edit_distance(text, expected) / len(expected)
            hits = sum(plain(fact) in text for fact in facts)
            found, total = found + hits, total + len(facts)
            shown = "-" if confidence is None else f"{confidence:.0f}%"
            print(
                f"{make.__name__:<10}{defect:<22}{error:>6.1f}%{hits:>5}/{len(facts)}{shown:>11}{seconds:>10.1f}"
            )
    print(f"\nFatos lidos corretamente: {found} de {total}")


if __name__ == "__main__":
    main()
