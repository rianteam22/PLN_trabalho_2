# Atividade 02 — Preparação de Dados · BDTD / Economia

Pipeline de dados sobre a **Biblioteca Digital Brasileira de Teses e Dissertações**
([BDTD](https://bdtd.ibict.br/vufind/)), tema **Economia** — 153.478 registros
coletados, base completa auditada com zero ids faltando.

Do crawler até quatro datasets prontos para uso: pré-treino continuado,
fine-tuning, RAG e benchmarks de avaliação.

---

## O problema que define o projeto

A API da BDTD anuncia 153.237 resultados, mas **entrega no máximo 1.000 por
consulta**: `limit` trava em 100 e a paginação para na página 10 — da 11 em
diante o servidor repete a décima indefinidamente, sem erro nenhum.

Um crawler ingênuo pagina até o fim e acha que terminou. Termina com 0,7% da base.

E há uma segunda armadilha, pior porque mente sobre si mesma: **a API recusa a
partir do terceiro `filter[]` e responde `HTTP 429`**. O código de status diz
"excesso de requisições", então o instinto é desacelerar — o que não resolve
nada, porque o problema é a consulta. Custou descartar quatro hipóteses
(taxa, User-Agent, sessão, formato da consulta) até isolar a real — as sondas
que testaram cada hipótese estão em `tools/probe_*.py`.

A solução é **particionamento recursivo** ([`src/crawler/partitioner.py`](src/crawler/partitioner.py)):
quebrar a busca em consultas menores cuja união seja a base inteira, cada uma
cabendo no teto. Todas as condições viajam numa **única expressão AND**, para
respeitar o limite de dois filtros:

```
(format:"masterThesis" AND publishDate:[2020 TO 2020] AND institution:[* TO M})
```

Três eixos, todos verificados contra a API antes de virarem código:

| Eixo | Por que a cobertura é garantida |
|---|---|
| `format` | Exaustivo e exato: 112.337 + 40.900 = 153.237 |
| `publishDate` em intervalos | `publishDate:[* TO *]` devolve o total — todo registro tem ano |
| `institution` em intervalos alfabéticos | Contíguos por construção, granularidade ilimitada |

O ponto que sustenta tudo é que **nenhum eixo depende de enumerar valores**. A
faceta de `institution` só mostra 30 valores e ignora `facetLimit`; essas 30
somam 114.663 dos 153.237 registros, então qualquer varredura por faceta
perderia um quarto da base sem emitir um erro sequer.

A fronteira superior dos intervalos é **exclusiva** (`[a TO b}`) de propósito:
com dois intervalos fechados, `[* TO M]` + `[N TO *]` deixa de fora as
instituições entre `M` e `N` — medido, 1.894 registros sumindo.

## Painel ao vivo

```sh
python -m src.monitor.server        # http://127.0.0.1:8000
```

Servidor da biblioteca padrão, sem framework nem CDN: uma ferramenta de
observação que exige instalar dependências é uma ferramenta que não está lá
quando você precisa. O painel empurra o estado por SSE a cada 2 s e reconecta
sozinho quando o pipeline reinicia.

A arquitetura importa mais que a tela: **cada camada publica o próprio
`_meta/stats.json`** com entrada, saída e o motivo de cada descarte
([`src/lineage.py`](src/lineage.py)). As camadas não sabem que existe um painel;
o painel só lê. Isso atende o requisito de linhagem e dá observabilidade de
graça.

## O que o pipeline produz

| Camada | Saída | Observação |
|---|---|---|
| **Raw** | 153.478 registros | Cobertura auditada, zero faltando; 150.372 com resumo (98,0%) |
| **Staging** | 153.478 linhas tipadas | 45+ chaves do Dublin Core viram 23 colunas de negócio |
| **Processed** | 118.288 documentos | 77,1% retidos; PII residual: **zero** em 400 amostrados |
| **Curated** | 740.886 itens | Pré-treino, SFT, RAG e benchmarks |

As quatro etapas da camada Processed, com o que cada uma encontrou de fato:

```
Padronização   153.478 -> 153.478   45.313 com idioma declarado errado, 22 anos fora da faixa
Normalização   153.478 -> 121.310   -32.168: 15.753 curtos, 12.694 boilerplate, 3.673 sem resumo
Deduplicação   121.310 -> 118.288   -3.022 em 2.977 clusters (exato, chave de negócio, MinHash)
Anonimização   118.288 -> 118.288   252.260 entidades distintas pseudonimizadas por HMAC
```

Produtos da Curated:

* **Pré-treino continuado** — 73.583 documentos em português, ~37,0M tokens,
  split temporal treino/validação/teste
* **Fine-tuning** — 386.832 pares em 5 tarefas, todos derivados de campos que a
  BDTD já relaciona (nada inventado)
* **RAG** — 253.034 trechos de ~167 palavras, índice BM25 com 292.648 termos
* **Benchmarks** — 27.437 casos com split **temporal** (teste ≥ 2024), e linha
  de base medida: BM25 recall@1 = 55,4%, recall@10 = 63,2%, MRR@10 = 0,583;
  classe majoritária = 69,6%

### O que "tema Economia" significa aqui

A coleta usou `type=AllFields` — é a única busca que reproduz o número do
enunciado (147.325 à época; `Subject` dá 32 mil, `Title` 14 mil). Isso implica
que o corpus é "menciona economia em algum campo", não "tem economia como
tema". Medido por nível ([`tools/conta_tematica.py`](tools/conta_tematica.py)):
**33.938 com economia no assunto** (22,1%), 6.256 só no título, 83.295 só no
resumo, 30 mil por campos periféricos ou stemming. O navegador filtra por
esses níveis.

## Instalação

```sh
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
```

## Uso

```sh
# 1. Planejar as partições (grava raw/_manifest/plan_economia.json)
python -m src.crawler.harvest --lookfor economia --etapa plano

# 2. Coletar metadados: busca + Dublin Core + reconciliação
python -m src.crawler.harvest --lookfor economia

# retomável a qualquer momento — o checkpoint em SQLite pula o que já foi feito
```

A coleta acontece em etapas, e dá para rodar uma por vez com `--etapa`:

| Etapa | O que faz | Custo |
|---|---|---|
| `plano` | quebra a busca em partições que cabem no teto de paginação | ~1.200 req |
| `busca` | percorre as páginas e grava ids e metadados curtos | 1.762 req |
| `rawdata` | traz o Dublin Core completo pela busca, 100 por requisição | 1.762 req |
| `faltantes` | fecha os ids que a deriva de paginação deixou para trás | ~120 req |

O Dublin Core vem **pela busca**, e não pelo `/record`, porque a BDTD passou a
recusar URLs longas: 12 ids por chamada passam, 13 não. Pelo `/record` o mesmo
resultado custaria ~8.000 requisições — medido por bisseção contra a API.

Rodar em sessões curtas é o padrão, não exceção:

```sh
python -m src.crawler.harvest --lookfor economia --rps 0.25 --orcamento 400
```

O orçamento faz o crawler parar sozinho e sair com `0`; bloqueio de verdade sai
com `2`. São coisas diferentes, e o código de saída distingue.

### Texto integral

A BDTD guarda o ponteiro, não o arquivo: o PDF mora no repositório de cada
universidade. Esta camada segue o link, extrai o texto e **descarta o PDF** —
153 mil teses dariam ~470 GB, e o texto comprimido cabe em ~1/40 disso. Ficam o
`sha256`, o tamanho e a URL, então qualquer arquivo pode ser conferido depois.

```sh
python -m src.crawler.fetch_fulltext --quantidade 50
python -m src.crawler.fetch_fulltext              # pergunta quantos
```

São 155 hosts, então a cortesia é **por host**, não global: intervalo próprio
para cada repositório, `robots.txt` consultado e respeitado, teto de documentos
por host na execução e fila intercalada, que alterna entre repositórios em vez
de esgotar um antes de tocar no próximo.

| Estado | Significa | Volta para a fila? |
|---|---|---|
| `ok` | texto extraído | — |
| `pagina_falhou` | repositório fora do ar, 5xx, DNS | **sim** |
| `download_falhou` | PDF não baixou ou passou do teto | **sim** |
| `sem_link` | a página abriu e não oferece PDF | não |
| `spa_sem_html` | página montada por JavaScript | não |
| `sem_camada_de_texto` | digitalização sem OCR | não |
| `robots` | o host proíbe | não |
| `sem_url` | o registro não tem link | não |

A distinção entre as duas primeiras e o resto é o que impede perder cobertura em
silêncio: marcar indisponibilidade como definitiva condenaria o documento por
causa de dez minutos de instabilidade.


## Navegar pelos registros

`navegador.html` é um visualizador sem servidor: abra com clique duplo e arraste
a pasta `data/` (ou `data/raw`) para a página. O JavaScript lê os `.json.gz`
direto do disco — descompressão nativa do navegador, nenhuma dependência,
nenhum upload.

A página não abre a pasta sozinha, e isso é do navegador, não do projeto: um
HTML aberto do disco não tem autoridade sobre arquivo nenhum — se tivesse,
qualquer página baixada leria seu disco. Entregar a pasta é o consentimento.
No Chrome e Edge, o botão **"Escolher e lembrar"** guarda a permissão: das
próximas vezes, "Reabrir" é um clique.

Busca por título/autor/id, facetas de ano, instituição e nível, navegação por
teclado (`↑↓` andam, `/` busca, `1–4` trocam de camada, `←→` paginam) e, nos
registros que já têm texto integral extraído, o texto completo com link para o
PDF de origem.

Cada documento abre em **quatro abas — Raw, Staging, Processed e Curated** —
mostrando o que aquela camada específica guarda dele: os 45+ campos crus, as
23 colunas tipadas com nomes reais, o registro pseudonimizado (ou o motivo do
descarte: quarentena com a causa, deduplicação com link para o representante)
e a presença nos 4 produtos finais.

O navegador não lê Parquet+zstd, então as camadas tratadas são materializadas
como shards `.json.gz` por um passo de export — rode depois de reprocessar:

```sh
python tools/exporta_navegador.py    # data/_navegador/, ~285 MB em 300 shards
```

Sem o export, a aba Raw (base completa, 153 mil registros) e o texto integral
funcionam do mesmo jeito; as outras abas explicam como gerá-las.

## Arquitetura em camadas

```
data/
├── raw/         imutavel: exatamente o que a API devolveu
├── staging/     tabular e tipado, uma linha por documento
├── processed/   padronizacao -> normalizacao -> deduplicacao -> anonimizacao
└── curated/     pretrain/ · sft/ · rag/ · benchmarks/
```

A camada Raw nunca é editada. Quando o tratamento muda, reprocessa-se a partir
dela em vez de recoletar — o que importa quando a coleta leva dias.

## Testes

```sh
python tests/run.py        # 17 testes, sem rede
```

Os testes do particionador provam que a união das partições cobre a base
inteira, usando um cliente falso que reproduz as limitações medidas no servidor
real (faceta com teto de 30 valores, recusa acima de 2 `filter[]`, 1.000
registros por consulta) — foi um deles que pegou o furo da cauda longa antes de
a coleta rodar. Os do texto integral cobrem a escolha do link (a ficha
catalográfica não pode vencer a tese), a fila intercalada entre hosts e a
distinção entre falha transitória e definitiva.

## Estrutura

```
src/
├── paths.py                  árvore das camadas
├── lineage.py                stats.json por camada: entrada, saída, descartes
├── crawler/
│   ├── bdtd_client.py        HTTP: retry, rate limit adaptativo, orçamento
│   ├── partitioner.py        particionamento recursivo em 3 eixos
│   ├── checkpoint.py         estado retomável em SQLite
│   ├── harvest.py            busca + rawData + reconciliação -> Raw
│   ├── resolvers.py          da página do repositório ao link do PDF
│   └── fetch_fulltext.py     PDF -> texto -> raw/fulltext (PDF descartado)
├── staging/build.py          rawData -> Parquet tipado
├── processed/                padronização, normalização, dedup, anonimização
├── curated/                  pretrain, SFT, RAG (BM25), benchmarks
└── monitor/                  painel ao vivo (stdlib, SSE)
navegador.html                visualizador sem servidor das 4 camadas
tools/                        sondas da API + export do navegador + temática
tests/run.py                  17 testes, sem rede
```
