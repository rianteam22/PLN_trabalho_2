"""Materializa Staging, Processed e Curated como shards .json.gz por id.

O navegador.html le .json.gz nativamente, mas nao le Parquet+zstd. Este export
resolve isso sem servidor: cada camada vira 100 shards em data/_navegador/,
particionados por FNV-1a(id) % 100 — a mesma funcao implementada em JS na
pagina, entao um clique carrega um shard so (~0,5 MB), nao a camada inteira.

    python tools/exporta_navegador.py
"""
from __future__ import annotations

import gzip
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from src import paths

N_SHARDS = 100
DESTINO = paths.DATA / "_navegador"


def fnv(s: str) -> int:
    h = 0x811C9DC5
    for b in s.encode("utf-8"):
        h = ((h ^ b) * 0x01000193) & 0xFFFFFFFF
    return h


def grava_shards(camada: str, por_id: dict[str, dict]) -> int:
    shards: dict[int, dict] = defaultdict(dict)
    for i, reg in por_id.items():
        shards[fnv(i) % N_SHARDS][i] = reg
    destino = DESTINO / camada
    destino.mkdir(parents=True, exist_ok=True)
    total = 0
    for n, conteudo in sorted(shards.items()):
        caminho = destino / f"shard={n:03d}.json.gz"
        with gzip.open(caminho, "wt", encoding="utf-8") as fh:
            json.dump(conteudo, fh, ensure_ascii=False)
        total += caminho.stat().st_size
    return total


def limpa(reg: dict) -> dict:
    return {k: v for k, v in reg.items() if v not in (None, [], "")}


def main() -> int:
    import pyarrow.parquet as pq

    t0 = time.time()

    tabela = pq.read_table(paths.STAGING / "documents.parquet").to_pylist()
    n = grava_shards("staging", {r["id"]: limpa(r) for r in tabela})
    print(f"staging   {len(tabela):>8,} docs  {n/1e6:6.1f} MB")

    tabela = pq.read_table(paths.PROCESSED / "documents_clean.parquet").to_pylist()
    processed = {r["id"]: {"status": "ok", **limpa(r)} for r in tabela}
    with open(paths.PROCESSED_REJECTED / "quarentena.jsonl", encoding="utf-8") as fh:
        for linha in fh:
            d = json.loads(linha)
            processed[d["id"]] = {"status": "quarentena", **limpa(d)}
    with open(paths.PROCESSED_DEDUP / "duplicatas.jsonl", encoding="utf-8") as fh:
        for linha in fh:
            d = json.loads(linha)
            processed[d["id"]] = {"status": "duplicata", **limpa(d)}
    n = grava_shards("processed", processed)
    print(f"processed {len(processed):>8,} docs  {n/1e6:6.1f} MB")

    curated: dict[str, dict] = defaultdict(dict)
    for split in ("treino", "validacao", "teste"):
        with open(paths.CURATED_PRETRAIN / f"{split}.jsonl", encoding="utf-8") as fh:
            for linha in fh:
                i = json.loads(linha)["meta"]["id"]
                curated[i]["pretrain"] = split
    for arq in sorted((paths.CURATED_SFT).glob("*.jsonl")):
        tarefa = arq.stem
        with open(arq, encoding="utf-8") as fh:
            for linha in fh:
                d = json.loads(linha)
                sft = curated[d["id"]].setdefault("sft", {})
                sft[tarefa] = sft.get(tarefa, 0) + 1
    with open(paths.CURATED_RAG / "chunks.jsonl", encoding="utf-8") as fh:
        for linha in fh:
            d = json.loads(linha)
            c = curated[d["doc_id"]]
            c["rag"] = c.get("rag", 0) + 1
    for arq in sorted((paths.CURATED_BENCHMARKS).glob("*.jsonl")):
        with open(arq, encoding="utf-8") as fh:
            for linha in fh:
                d = json.loads(linha)
                if "id" in d:
                    b = curated[d["id"]].setdefault("benchmarks", [])
                    if arq.stem not in b:
                        b.append(arq.stem)
    n = grava_shards("curated", dict(curated))
    print(f"curated   {len(curated):>8,} docs  {n/1e6:6.1f} MB")

    print(f"\n{time.time()-t0:.0f}s -> {DESTINO}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
