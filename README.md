# Atividade 02 — Preparação de Dados · BDTD / Economia

**Autor:** Rian Gálatas Macêdo Brandão

Pipeline de dados sobre a [Biblioteca Digital Brasileira de Teses e Dissertações](https://bdtd.ibict.br/vufind/),
tema **Economia**: crawler → arquitetura em camadas (Raw, Staging, Processed,
Curated) → quatro datasets prontos para uso.

## Resultados

| Camada | Saída | Observação |
|---|---|---|
| **Raw** | 153.478 registros | cobertura auditada, zero ids faltando; 98,0% com resumo |
| **Staging** | 153.478 linhas | 45+ chaves de Dublin Core → 23 colunas tipadas |
| **Processed** | 118.288 documentos | 77,1% retidos; PII residual zero em 400 amostrados |
| **Curated** | 740.886 itens | pré-treino, SFT, RAG e benchmarks |

Pipeline da camada Processed:

```
Padronização   153.478 → 153.478   45.313 idiomas reclassificados pelo texto
Normalização   153.478 → 121.310   −32.168: curtos, boilerplate, sem resumo
Deduplicação   121.310 → 118.288   −3.022 em 2.977 clusters (3 níveis)
Anonimização   118.288 → 118.288   252.260 entidades → pseudônimos HMAC
```

Produtos da Curated:

* **Pré-treino** — 73.583 docs em português, ~37M tokens, splits temporais
* **Fine-tuning** — 386.832 pares em 5 tarefas
* **RAG** — 253.034 trechos + índice BM25 (292.648 termos)
* **Benchmarks** — 27.437 casos, split temporal (teste ≥ 2024); baselines
  medidas: BM25 recall@10 63,2%, classe majoritária 69,6%

## Como rodar

```sh
pip install -r requirements.txt

python -m src.crawler.harvest --lookfor economia   # coleta (retomável)
python -m src.staging.build                        # Raw → Staging
python -m src.processed.pipeline                   # Staging → Processed
python -m src.curated.build                        # Processed → Curated

python tests/run.py                                # 17 testes, sem rede
```

A coleta é retomável (checkpoint SQLite) e educada por padrão: 0,5 req/s,
orçamento de requisições por execução, parada limpa. Tudo é reprocessável a
partir da Raw sem recoletar.

## Por que o crawler não é trivial

A API entrega **no máximo 1.000 registros por consulta** (limit 100 × página
10), aceita só 2 `filter[]` (o terceiro devolve um `429` enganoso) e trava a
faceta em 30 valores. A solução é particionamento recursivo em 3 eixos
(`format`, `publishDate`, `institution` em intervalos alfabéticos), com todas
as condições numa única expressão AND — cobertura provada pelos testes contra
um cliente falso que reproduz essas restrições. Cada limite foi medido pelas
sondas em `tools/probe_*.py`.

O Dublin Core completo vem pela busca (`field[]=rawData`, 100 por requisição),
não pelo `/record` — a BDTD recusa URLs longas. Custo total da base: 4.766
requisições.

## Escopo temático

O número do enunciado só é reproduzível com `type=AllFields`, então o corpus é
"menciona economia", não "tema economia": 33.938 têm economia no **assunto**,
6.256 só no título, 83.295 só no resumo (`tools/conta_tematica.py`). O
navegador filtra por esses níveis.

## Ferramentas de inspeção

**Painel ao vivo** — `python -m src.monitor.server` (stdlib pura, SSE). Cada
camada publica `_meta/stats.json` com entrada, saída e motivo de cada descarte;
o painel só lê.

**Navegador de registros** — `navegador.html`, sem servidor: abra com clique
duplo e arraste a pasta `data/`. Cada documento em 4 abas, uma por camada,
incluindo motivo de descarte e presença nos produtos. Staging/Processed são
materializadas com `python tools/exporta_navegador.py`.

**Texto integral** — `python -m src.crawler.fetch_fulltext --quantidade 50`
segue o link do catálogo até o repositório da universidade, extrai o texto e
descarta o PDF. Cortesia por host: `robots.txt`, intervalo próprio, fila
intercalada entre 155 repositórios.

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

`data/` não é versionado: a camada Raw sozinha passa de 250 MB e é
reconstruível a partir do código. O mapa de pseudônimos e a chave HMAC ficam em
`data/processed/_pii/`, fora do versionamento e fora da Curated.
