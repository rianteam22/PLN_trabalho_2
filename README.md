# Atividade 02: Preparação de dados (BDTD, tema Economia)

Autor: Rian Gálatas Macêdo Brandão

Pipeline de preparação de dados sobre a [Biblioteca Digital Brasileira de Teses
e Dissertações](https://bdtd.ibict.br/vufind/), tema Economia. Um crawler
coleta os registros, as camadas Raw, Staging, Processed e Curated organizam e
tratam o material, e a saída são quatro datasets: pré-treino continuado,
fine-tuning, RAG e benchmarks de avaliação.

## Resultados

| Camada | Saída | Observação |
|---|---|---|
| Raw | 153.478 registros | cobertura auditada, zero ids faltando, 98,0% com resumo |
| Staging | 153.478 linhas | 45+ chaves de Dublin Core viram 23 colunas tipadas |
| Processed | 118.288 documentos | 77,1% retidos, PII residual zero em 400 amostrados |
| Texto integral | 5.531 teses completas | 1,57 bilhão de caracteres, nomes residuais em 1,1% das teses |
| Curated | 1,3 milhão de itens | derivada exclusivamente do texto integral |

Pipeline da camada Processed:

```
Padronização   153.478 → 153.478   45.313 idiomas reclassificados pelo texto
Normalização   153.478 → 121.310   −32.168: curtos, boilerplate, sem resumo
Deduplicação   121.310 → 118.288   −3.022 em 2.977 clusters (3 níveis)
Anonimização   118.288 → 118.288   252.251 entidades → pseudônimos HMAC
```

Produtos da Curated, todos derivados do corpo das teses (o resumo aparece só
como alvo supervisionado da tarefa de resumir):

* Pré-treino: 5.523 teses linearizadas, ~332M tokens, divisão aleatória
  70/20/10 com semente fixa
* Fine-tuning: 16.567 pares em 3 tarefas a partir do texto (resumo,
  palavras-chave, título)
* RAG: 1.273.535 trechos do corpo inteiro, índice BM25 sobre os 5 primeiros
  trechos de cada tese
* Benchmarks: 1.104 casos no split de teste. Baselines medidas: recuperação
  título→documento recall@1 86,4%, recall@10 94,2%, classe majoritária 75,2%.
  O índice remove o título do próprio documento do texto indexado, para a
  consulta não ser respondida pela capa

## Como rodar

```sh
pip install -r requirements.txt

python -m src.crawler.harvest --lookfor economia   # coleta (retomável)
python -m src.staging.build                        # Raw → Staging
python -m src.processed.pipeline                   # Staging → Processed
python -m src.curated.build                        # produtos de resumo (opcional)

# texto integral: coleta e as quatro camadas
python -m src.crawler.fetch_fulltext --tema-estrito --paralelo 24
python -m src.staging.texto_integral               # raw/fulltext → Staging
python -m src.processed.texto_integral             # limpeza + pseudonimização
python -m src.curated.texto_integral               # os 4 produtos da Curated

python tests/run.py                                # 29 testes, sem rede
```

A coleta usa checkpoint em SQLite e pode ser interrompida e retomada. O padrão
é 0,5 requisição por segundo, com orçamento de requisições por execução e
parada limpa. Qualquer camada pode ser reprocessada a partir da Raw sem
recoletar.

## Limites da API

A API entrega no máximo 1.000 registros por consulta (limit 100, paginação
trava na página 10), aceita 2 `filter[]` (o terceiro devolve um `429`
enganoso) e trava a faceta em 30 valores. Cada limite foi medido pelas sondas
em `tools/probe_*.py`.

O crawler contorna isso com particionamento recursivo em 3 eixos (`format`,
`publishDate` e `institution` em intervalos alfabéticos), com todas as
condições numa única expressão AND. Os testes provam a cobertura contra um
cliente falso que reproduz essas restrições.

O Dublin Core completo vem pela busca (`field[]=rawData`, 100 registros por
requisição). O `/record` deixou de ser usado porque a BDTD passou a recusar
URLs longas. A base inteira custou 4.766 requisições.

## Escopo temático

A busca usou `type=AllFields`, a única que reproduz o número do enunciado, e
esse tipo casa o termo em qualquer campo do registro. No corpus, 33.938
documentos têm economia no assunto, 6.256 só no título e 83.295 só no resumo
(contagem em `tools/conta_tematica.py`). O navegador filtra por esses níveis.

## Ferramentas de inspeção

O painel (`python -m src.monitor.server`) mostra as quatro camadas ao vivo.
Cada camada publica um `_meta/stats.json` com entrada, saída e motivo de cada
descarte. O painel apenas lê esses arquivos. Servidor da biblioteca padrão,
com SSE.

O `navegador.html` abre com clique duplo, sem servidor: arraste a pasta
`data/` para a página. Cada documento aparece em quatro abas, uma por camada,
com o motivo do descarte quando houve e a presença nos produtos finais. Para
as abas Staging e Processed, rode antes `python tools/exporta_navegador.py`.

O texto integral (`python -m src.crawler.fetch_fulltext --quantidade 50`)
segue o link do catálogo até o repositório da universidade, extrai o texto e
descarta o PDF. A cortesia é por host: `robots.txt` respeitado, intervalo
próprio por repositório e fila intercalada entre os 155 hosts.

## Estrutura

```
src/
├── paths.py                  árvore das camadas
├── lineage.py                stats.json por camada
├── crawler/                  cliente, particionador, checkpoint, coleta, texto integral
├── staging/build.py          rawData → Parquet tipado
├── processed/                padronização, normalização, dedup, anonimização
├── curated/                  pretrain, SFT, RAG (BM25), benchmarks
└── monitor/                  painel ao vivo
navegador.html                visualizador das 4 camadas
tools/                        sondas da API, export do navegador, temática
tests/run.py                  testes
```

`data/` não é versionado. A camada Raw sozinha passa de 250 MB e é
reconstruível a partir do código. O mapa de pseudônimos e a chave HMAC ficam
em `data/processed/_pii/`, fora do versionamento e fora da Curated.
