# Assistente de Documentos

Faça perguntas em português sobre um conjunto de PDFs, digitais ou escaneados. A resposta vem com o documento e a página de onde saiu.

**Problema:** encontrar uma informação em muitos PDFs é lento, e a busca comum não funciona em documento escaneado, porque a página é só uma imagem.

**Solução:** OCR para ler as páginas escaneadas e RAG para responder apenas com base no que está nos documentos.

![Tela do aplicativo: documentos à esquerda e conversa com as fontes de cada resposta](docs/tela.jpg)

## Como funciona

```mermaid
flowchart LR
  subgraph Alimentar a base
    A[PDF] --> B{Página tem texto?}
    B -- sim --> D[Trechos]
    B -- não --> G[Conserta a imagem] --> C[OCR Tesseract] --> D
    D --> E[Embeddings locais] --> F[(SQLite)]
  end
  subgraph Responder
    P[Pergunta] --> Q[Embedding] --> R[Busca por similaridade]
    F --> R --> S[Gemini] --> T[Resposta com fontes]
  end
```

| Camada | Arquivo | Papel |
|---|---|---|
| Entrada | `cli.py`, `api/app.py`, `web/index.html` | Comandos, rotas HTTP e tela |
| Serviço | `service.py` | Coordena as etapas; não conhece HTTP |
| Ingestão | `ingestion/extractors.py`, `ingestion/imaging.py`, `ingestion/chunking.py` | Texto, conserto da imagem, OCR e divisão em trechos |
| Conhecimento | `knowledge/embedder.py`, `knowledge/store.py` | Vetores, metadados e busca |
| LLM | `llm/gemini.py` | Único ponto que chama o Gemini |

A base é enriquecida com documento, página, origem (nativo ou OCR) e confiança do OCR. O nome do documento também entra no texto usado para gerar o vetor.

## Instalação

**Windows:** execute `instalar.bat` e depois `iniciar.bat`. O instalador usa o `winget` para o que faltar.

**Manual:** requer Python 3.11 ou mais novo e o [Tesseract](https://tesseract-ocr.github.io/tessdoc/Installation.html) com o idioma **português**. No instalador do Windows, marque Portuguese em *Additional language data*.

```powershell
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
copy .env.example .env          # Linux/macOS: cp .env.example .env
```

Preencha `GEMINI_API_KEY` no `.env` com uma chave do [Google AI Studio](https://aistudio.google.com). Depois:

```powershell
python -m doc_assistant check   # confere OCR, embeddings e Gemini
python -m doc_assistant serve   # abre em http://127.0.0.1:8000
```

Na primeira execução o modelo de embeddings é baixado; depois ele roda localmente.

Pelo terminal:

```powershell
python -m doc_assistant ingest sample_docs/guia-do-colaborador.pdf sample_docs/contrato-escaneado.pdf
python -m doc_assistant ask "Qual é o valor mensal do contrato?"
```

Testes: `python -m pytest`

## Qualidade do OCR

`python scripts/medir_ocr.py` gera 3 páginas fictícias (carta, duas colunas e tabela), aplica 10 defeitos e compara a leitura com o texto certo.

| Dados lidos corretamente | Antes | Depois |
|---|---|---|
| Todas as páginas | 80 de 150 | 131 de 150 |
| Carta e duas colunas | 54 de 100 | 99 de 100 |
| Tabela | 26 de 50 | 32 de 50 |

- **A confiança não basta.** Antes do conserto, a carta apagada saiu com 81% de erro e 93% de confiança: o Tesseract acertou o que leu e pulou o resto. Por isso a imagem é consertada antes, em vez de só confiar no alerta.
- **Tabelas continuam fracas.** Em algumas, endireitar a página até aumentou o erro.
- As páginas são artificiais e serviram para o ajuste. Os números comparam versões do código, não preveem o acerto em documentos reais.

## Decisões

- **OCR por página:** só roda onde não há texto, porque é a etapa mais lenta.
- **Imagem consertada antes do OCR:** clareia fundo escuro, endireita página inclinada e testa outras posições quando a confiança é baixa. Página boa não é alterada.
- **Carimbo digital não engana:** se a página é uma foto com pouco texto digital por cima, ela passa pelo OCR mesmo assim.
- **Leitura ruim vira alerta:** página com confiança abaixo de 70% aparece como "para conferir" no envio, na lista e na fonte da resposta.
- **Mesmo nome é nova versão:** o arquivo novo substitui o antigo, mas só depois de processado com sucesso. Dois documentos diferentes com o mesmo nome também se substituem.
- **Cache por conteúdo:** o SHA-256 do arquivo evita repetir OCR e embeddings.
- **Economia de tokens:** só os trechos mais próximos vão ao LLM. Sem trecho relevante, ele nem é chamado.
- **Resposta verificável:** o LLM devolve JSON com os trechos usados. Fonte inexistente é rejeitada.
- **Texto de PDF é dado, não instrução:** o prompt separa os dois. Isso reduz o risco de *prompt injection*, mas não o elimina.
- **Resposta literal:** o prompt proíbe contas e deduções. Nos testes, o modelo mais leve chegou a deduzir um limite que o documento não dizia.
- **Resposta em tempo real:** o texto aparece enquanto o Gemini escreve, mas só depois que a fonte foi conferida.
- **Falha do LLM:** há nova tentativa em limite de uso, instabilidade ou chamada sem resposta (8 s). Se persistir, a tela mostra os trechos encontrados.

## Limitações e próximos passos

- `MIN_SCORE` (0,25) é um valor inicial. Falta calibrá-lo com um conjunto de perguntas e respostas esperadas.
- A busca é só semântica. Somar busca por palavra-chave ajudaria com códigos e números.
- A busca percorre todos os trechos; volume grande pede um índice vetorial.
- O alerta de leitura ruim usa a média da página: uma palavra errada, ou uma linha que o OCR pulou, pode passar despercebida. O limite de 70% precisa ser recalibrado com documentos reais.
- Tabelas pedem uma ferramenta com análise de layout, como o Docling.
- Cada pergunta é respondida sozinha, sem considerar as anteriores.
- O processamento ocorre durante o upload. Em produção, iria para uma fila.
- Não há login: o servidor atende só a própria máquina.
- Os trechos selecionados são enviados ao Google. No plano gratuito, eles podem ser usados para melhorar os produtos da empresa, então não use documentos confidenciais.

O modelo de português em `tessdata` vem do projeto [tessdata_fast](https://github.com/tesseract-ocr/tessdata_fast) (licença Apache 2.0).

Os PDFs de `sample_docs` são fictícios e gerados por `scripts/make_samples.py`.
