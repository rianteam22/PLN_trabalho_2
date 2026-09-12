"""Quantos documentos do corpus tem economia como TEMA, e nao so como mencao.

O corpus foi coletado com lookfor=economia em type=AllFields — qualquer registro
que mencione o termo em qualquer campo indexado entra. Este script separa a
mencao por onde ela aparece, em niveis exclusivos (cada documento conta uma vez,
no nivel mais forte):

    assunto  > titulo > resumo > outros campos > nenhum campo retido

    python tools/conta_tematica.py
"""
from __future__ import annotations

import re
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from src import paths

RE_ECON = re.compile(r"econom")


def norm(s) -> str:
    if not s:
        return ""
    if isinstance(s, list):
        s = " ".join(str(x) for x in s if x)
    t = unicodedata.normalize("NFKD", str(s).lower())
    return "".join(c for c in t if not unicodedata.combining(c))


def main() -> int:
    import pyarrow.parquet as pq

    cols = ["id", "titulo", "titulos", "resumo", "resumos", "assuntos",
            "editora", "citacao", "repositorio"]
    docs = pq.read_table(paths.STAGING / "documents.parquet", columns=cols).to_pylist()

    niveis = [
        ("assunto", lambda d: RE_ECON.search(norm(d["assuntos"]))),
        ("titulo", lambda d: RE_ECON.search(norm(d["titulo"]) + " " + norm(d["titulos"]))),
        ("resumo", lambda d: RE_ECON.search(norm(d["resumo"]) + " " + norm(d["resumos"]))),
        ("outros campos", lambda d: RE_ECON.search(
            norm(d["editora"]) + " " + norm(d["citacao"]) + " " + norm(d["repositorio"]))),
    ]

    contagem = {nome: 0 for nome, _ in niveis}
    contagem["nenhum"] = 0
    exemplos_nenhum = []

    for d in docs:
        for nome, casa in niveis:
            if casa(d):
                contagem[nome] += 1
                break
        else:
            contagem["nenhum"] += 1
            if len(exemplos_nenhum) < 8:
                exemplos_nenhum.append((d["id"], (d["titulo"] or "")[:70]))

    total = len(docs)
    print(f"{total:,} documentos na Staging — onde 'econom*' aparece "
          f"(nivel mais forte por documento):\n".replace(",", "."))
    acumulado = 0
    for nome in list(contagem):
        n = contagem[nome]
        acumulado += n
        print(f"  {nome:14} {n:>8,}   {n/total*100:5.1f}%   acumulado {acumulado:>8,}"
              .replace(",", "."))

    print("\nleitura: 'assunto' e tema declarado pelo autor/biblioteca; 'titulo' e"
          "\ntema quase certo; 'resumo' e mencao no texto; 'outros campos' costuma"
          "\nser o nome do programa de pos-graduacao; 'nenhum' entrou por campo que"
          "\nnao retemos ou por stemming do Solr.")
    if exemplos_nenhum:
        print("\nexemplos de 'nenhum':")
        for i, t in exemplos_nenhum:
            print(f"  {i}  {t}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
