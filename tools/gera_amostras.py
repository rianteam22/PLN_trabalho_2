"""Gera amostras versionaveis de cada camada em docs/amostras/.

data/ e gitignorado (2+ GB, reconstruivel), mas quem avalia o trabalho precisa
ver dados sem rodar a coleta. Este script tira fatias pequenas e deterministicas
de cada camada e produto — os mesmos primeiros N itens em qualquer maquina.

    python tools/gera_amostras.py
"""
from __future__ import annotations

import glob
import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from src import paths

DESTINO = Path(__file__).resolve().parents[1] / "docs" / "amostras"


def jsonl(caminho: Path, linhas: list) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with caminho.open("w", encoding="utf-8") as fh:
        for l in linhas:
            fh.write(json.dumps(l, ensure_ascii=False) + "\n")


def primeiras(caminho: Path, n: int) -> list:
    fora = []
    with caminho.open(encoding="utf-8") as fh:
        for linha in fh:
            fora.append(json.loads(linha))
            if len(fora) >= n:
                break
    return fora


def main() -> int:
    import pyarrow.parquet as pq

    # raw: 3 registros como vieram da API
    arq = sorted(glob.glob(str(paths.RAW_RECORDS / "**" / "*.json.gz"), recursive=True))[0]
    with gzip.open(arq, "rt", encoding="utf-8") as fh:
        recs = json.load(fh)
    jsonl(DESTINO / "raw_records.jsonl", (recs if isinstance(recs, list) else recs["records"])[:3])

    # staging e processed: 10 linhas cada
    for camada, arquivo in (("staging", paths.STAGING / "documents.parquet"),
                            ("processed", paths.PROCESSED / "documents_clean.parquet")):
        linhas = pq.read_table(arquivo).slice(0, 10).to_pylist()
        jsonl(DESTINO / f"{camada}.jsonl", linhas)

    # o que a Processed descarta, com motivo
    jsonl(DESTINO / "processed_quarentena.jsonl",
          primeiras(paths.PROCESSED_REJECTED / "quarentena.jsonl", 10))
    jsonl(DESTINO / "processed_duplicatas.jsonl",
          primeiras(paths.PROCESSED_DEDUP / "duplicatas.jsonl", 10))

    # curated: 10 itens por produto
    jsonl(DESTINO / "curated_pretrain.jsonl",
          primeiras(paths.CURATED_PRETRAIN / "treino.jsonl", 10))
    sft = []
    for arq in sorted(paths.CURATED_SFT.glob("*.jsonl")):
        sft += [{"tarefa": arq.stem, **d} for d in primeiras(arq, 2)]
    jsonl(DESTINO / "curated_sft.jsonl", sft)
    jsonl(DESTINO / "curated_rag.jsonl", primeiras(paths.CURATED_RAG / "chunks.jsonl", 10))
    bench = []
    for arq in sorted(paths.CURATED_BENCHMARKS.glob("*.jsonl")):
        bench += [{"benchmark": arq.stem, **d} for d in primeiras(arq, 3)]
    jsonl(DESTINO / "curated_benchmarks.jsonl", bench)

    # os stats.json de cada camada — a linhagem completa
    stats = DESTINO / "stats"
    stats.mkdir(parents=True, exist_ok=True)
    for camada in ("staging", "processed", "curated"):
        origem = paths.DATA / camada / "_meta" / "stats.json"
        (stats / f"{camada}.json").write_text(origem.read_text(encoding="utf-8"),
                                              encoding="utf-8")
    baseline = paths.CURATED_BENCHMARKS / "baseline.json"
    (stats / "baseline.json").write_text(baseline.read_text(encoding="utf-8"),
                                         encoding="utf-8")

    total = sum(f.stat().st_size for f in DESTINO.rglob("*") if f.is_file())
    print(f"amostras em {DESTINO} — {total/1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
