from __future__ import annotations

import json
import logging
import re
import sys
import time
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from .. import lineage, paths
from ..lineage import StageReport
from .anonimizacao import Anonimizador, auditoria_nomes

log = logging.getLogger(__name__)

MIN_CARACTERES = 2000

_CONTROLES = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_ESPACOS = re.compile(r"[ \t]{2,}")
_QUEBRAS = re.compile(r"\n{3,}")

try:
    from ftfy import fix_encoding as _fix_encoding
except ImportError:
    def _fix_encoding(s: str) -> str:
        return s

ESQUEMA = pa.schema([
    ("id", pa.string()),
    ("texto", pa.string()),
    ("n_paginas", pa.int32()),
    ("n_caracteres", pa.int64()),
    ("sha256_pdf", pa.string()),
    ("url_origem", pa.string()),
])


def _limpa(texto: str) -> str:
    texto = _fix_encoding(texto)
    texto = _CONTROLES.sub(" ", texto)
    texto = _ESPACOS.sub(" ", texto)
    texto = _QUEBRAS.sub("\n\n", texto)
    return texto.strip()


def _nomes_reais(ids: set[str]) -> dict[str, dict[str, str]]:
    """Por id, o mapa nome real -> tipo, para pseudonimizar o corpo da tese."""
    tabela = pq.read_table(paths.STAGING / "documents.parquet",
                           columns=["id", "autor", "contribuidores"]).to_pylist()
    fora: dict[str, dict[str, str]] = {}
    for d in tabela:
        if d["id"] not in ids:
            continue
        nomes: dict[str, str] = {}
        if d.get("autor"):
            nomes[d["autor"]] = "AUTOR"
        for c in d.get("contribuidores") or []:
            if c and not c.startswith("http") and len(c) >= 8 and " " in c.strip():
                nomes[c] = "ORIENTADOR"
        fora[d["id"]] = nomes
    return fora


def executa(saida: Path | None = None) -> dict[str, Any]:
    saida = saida or (paths.PROCESSED / "fulltext")
    saida.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    brutos = pq.read_table(paths.STAGING / "fulltext" / "documents.parquet").to_pylist()
    tratados = set(pq.read_table(paths.PROCESSED / "documents_clean.parquet",
                                 columns=["id"])["id"].to_pylist())
    et = StageReport("Texto integral", len(brutos),
                     "Limpeza e pseudonimizacao do corpo das teses, com o mesmo "
                     "vault dos metadados. So entram documentos vivos na Processed.")

    nomes_por_id = _nomes_reais({b["id"] for b in brutos})
    anon = Anonimizador(paths.PROCESSED_PII)

    aceitos: list[dict] = []
    quarentena: list[dict] = []
    residuais: list[str] = []
    for b in brutos:
        if b["id"] not in tratados:
            et.descartou("fora_do_tratamento", 1)
            quarentena.append({"id": b["id"], "motivo": "fora_do_tratamento"})
            continue
        texto = _limpa(b.get("texto") or "")
        if len(texto) < MIN_CARACTERES:
            et.descartou("texto_curto", 1)
            quarentena.append({"id": b["id"], "motivo": "texto_curto",
                               "n_caracteres": len(texto)})
            continue
        nomes = nomes_por_id.get(b["id"], {})
        texto, _ = anon.limpa_texto(texto, nomes, titulados=True)
        if auditoria_nomes(texto, nomes):
            residuais.append(b["id"])
        aceitos.append({
            "id": b["id"], "texto": texto, "n_paginas": b.get("n_paginas"),
            "n_caracteres": len(texto), "sha256_pdf": b.get("sha256_pdf"),
            "url_origem": b.get("url_origem"),
        })

    anon.salva_vault()
    pq.write_table(pa.Table.from_pylist(aceitos, schema=ESQUEMA),
                   saida / "documents_clean.parquet", compression="zstd")
    with (saida / "quarentena.jsonl").open("w", encoding="utf-8") as fh:
        for q in quarentena:
            fh.write(json.dumps(q, ensure_ascii=False) + "\n")

    et.anota(caracteres=sum(a["n_caracteres"] for a in aceitos),
             **{f"pii_{k}": v for k, v in sorted(anon.contagem.items())})
    et.finaliza(len(aceitos))
    st = {
        "descricao": "Corpo das teses limpo e pseudonimizado; descartes com motivo "
                     "em quarentena.jsonl.",
        "entrada": len(brutos),
        "saida": len(aceitos),
        "etapas": [et.to_dict()],
        "auditoria_nomes": {
            "criterio": "prenome e ultimo sobrenome de autor ou contribuidor a ate "
                        "quatro palavras de distancia, sem acento e sem caixa",
            "documentos_auditados": len(aceitos),
            "documentos_com_nome_residual": len(residuais),
            "exemplos": residuais[:10],
        },
        "segundos": round(time.time() - t0, 1),
    }
    lineage.write_stats(saida, st)
    log.info("processed/fulltext: %d -> %d em %.1fs", len(brutos), len(aceitos),
             st["segundos"])
    return st


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    st = executa()
    print(f"entrada: {st['entrada']} | saida: {st['saida']}")
    for k, v in st["etapas"][0]["descartes"].items():
        print(f"  descarte {k}: {v}")
    au = st["auditoria_nomes"]
    print(f"auditoria de nomes: {au['documentos_com_nome_residual']} de {au['documentos_auditados']} com nome residual")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
