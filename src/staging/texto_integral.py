from __future__ import annotations

import glob
import gzip
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from .. import lineage, paths

log = logging.getLogger(__name__)

ESQUEMA = pa.schema([
    ("id", pa.string()),
    ("texto", pa.string()),
    ("n_paginas", pa.int32()),
    ("n_caracteres", pa.int64()),
    ("bytes_pdf", pa.int64()),
    ("sha256_pdf", pa.string()),
    ("url_pdf", pa.string()),
    ("url_origem", pa.string()),
    ("origem_link", pa.string()),
])


def build(saida: Path | None = None) -> dict[str, Any]:
    saida = saida or (paths.STAGING / "fulltext")
    saida.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    linhas: list[dict] = []
    vistos: set[str] = set()
    for caminho in sorted(glob.glob(str(paths.RAW_FULLTEXT / "**" / "*.json.gz"),
                                    recursive=True)):
        with gzip.open(caminho, "rt", encoding="utf-8") as fh:
            d = json.load(fh)
        if not d.get("id") or d["id"] in vistos:
            continue
        vistos.add(d["id"])
        linhas.append({k: d.get(k) for k in ESQUEMA.names})

    tabela = pa.Table.from_pylist(linhas, schema=ESQUEMA)
    pq.write_table(tabela, saida / "documents.parquet", compression="zstd")

    st = {
        "descricao": "Texto integral tipado, uma linha por tese, como saiu do PDF.",
        "linhas": len(linhas),
        "caracteres": sum(l["n_caracteres"] or 0 for l in linhas),
        "segundos": round(time.time() - t0, 1),
    }
    lineage.write_stats(saida, st)
    log.info("staging/fulltext: %d linhas em %.1fs", len(linhas), st["segundos"])
    return st


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    st = build()
    print(f"linhas: {st['linhas']} | caracteres: {st['caracteres']:,}".replace(",", "."))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
