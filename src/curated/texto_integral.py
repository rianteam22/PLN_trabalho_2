from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from .. import lineage, paths
from .build import ANO_TESTE, ANO_VALIDACAO, TOKENS_POR_PALAVRA

log = logging.getLogger(__name__)


def _split(ano: int | None) -> str:
    if ano and ano >= ANO_TESTE:
        return "teste"
    if ano == ANO_VALIDACAO:
        return "validacao"
    return "treino"


def constroi(destino: Path | None = None) -> dict[str, Any]:
    destino = destino or (paths.CURATED / "pretrain_fulltext")
    destino.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    corpos = pq.read_table(paths.PROCESSED / "fulltext" / "documents_clean.parquet").to_pylist()
    docs = {d["id"]: d for d in pq.read_table(
        paths.PROCESSED / "documents_clean.parquet",
        columns=["id", "titulo", "ano", "nivel", "idioma", "instituicao"]).to_pylist()}

    saidas = {s: (destino / f"{s}.jsonl").open("w", encoding="utf-8")
              for s in ("treino", "validacao", "teste")}
    contagem = {s: 0 for s in saidas}
    palavras = 0

    for corpo in corpos:
        doc = docs[corpo["id"]]
        linha = {
            "text": (doc.get("titulo") or "") + "\n\n" + corpo["texto"],
            "meta": {
                "id": doc["id"], "ano": doc.get("ano"), "nivel": doc.get("nivel"),
                "idioma": doc.get("idioma"), "instituicao": doc.get("instituicao"),
                "n_paginas": corpo.get("n_paginas"),
                "sha256_pdf": corpo.get("sha256_pdf"),
            },
        }
        split = _split(doc.get("ano"))
        saidas[split].write(json.dumps(linha, ensure_ascii=False) + "\n")
        contagem[split] += 1
        palavras += corpo["texto"].count(" ") + 1

    for fh in saidas.values():
        fh.close()

    st = {
        "descricao": "Pre-treino sobre o texto integral: formata e divide por corte "
                     "temporal o que a Processed ja limpou e pseudonimizou.",
        "documentos": sum(contagem.values()),
        "splits": contagem,
        "tokens_estimados": int(palavras * TOKENS_POR_PALAVRA),
        "segundos": round(time.time() - t0, 1),
    }
    lineage.write_stats(destino, st)
    log.info("pretrain_fulltext: %d docs, ~%.1fM tokens", st["documentos"],
             st["tokens_estimados"] / 1e6)
    return st


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    st = constroi()
    print(f"documentos: {st['documentos']} {st['splits']}")
    print(f"tokens estimados: {st['tokens_estimados']:,}".replace(",", "."))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
