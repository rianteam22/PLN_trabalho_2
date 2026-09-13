from __future__ import annotations

import glob
import gzip
import json
import logging
import re
import sys
import time
from pathlib import Path
from typing import Any

from .. import lineage, paths
from ..processed.anonimizacao import Anonimizador
from .build import ANO_TESTE, ANO_VALIDACAO, TOKENS_POR_PALAVRA

log = logging.getLogger(__name__)

_CONTROLES = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_ESPACOS = re.compile(r"[ \t]{2,}")
_QUEBRAS = re.compile(r"\n{3,}")

try:
    from ftfy import fix_encoding as _fix_encoding
except ImportError:
    def _fix_encoding(s: str) -> str:
        return s


def _limpa(texto: str) -> str:
    texto = _fix_encoding(texto)
    texto = _CONTROLES.sub(" ", texto)
    texto = _ESPACOS.sub(" ", texto)
    texto = _QUEBRAS.sub("\n\n", texto)
    return texto.strip()


def _split(ano: int | None) -> str:
    if ano and ano >= ANO_TESTE:
        return "teste"
    if ano == ANO_VALIDACAO:
        return "validacao"
    return "treino"


def _nomes_reais(ids: set[str]) -> dict[str, dict[str, str]]:
    """Por id, o mapa nome real -> tipo, para pseudonimizar o corpo da tese."""
    import pyarrow.parquet as pq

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


def constroi(destino: Path | None = None) -> dict[str, Any]:
    import pyarrow.parquet as pq

    destino = destino or (paths.CURATED / "pretrain_fulltext")
    destino.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    tratados = {d["id"]: d for d in pq.read_table(
        paths.PROCESSED / "documents_clean.parquet",
        columns=["id", "titulo", "ano", "nivel", "idioma", "instituicao"]).to_pylist()}

    arquivos = sorted(glob.glob(str(paths.RAW_FULLTEXT / "**" / "*.json.gz"),
                                recursive=True))
    log.info("texto integral: %d arquivos coletados, %d documentos tratados",
             len(arquivos), len(tratados))

    nomes_por_id = _nomes_reais(set(tratados))
    anon = Anonimizador(paths.PROCESSED_PII)

    saidas = {s: (destino / f"{s}.jsonl").open("w", encoding="utf-8")
              for s in ("treino", "validacao", "teste")}
    contagem = {s: 0 for s in saidas}
    fora_do_tratamento = curtos = 0
    palavras_total = 0

    for caminho in arquivos:
        with gzip.open(caminho, "rt", encoding="utf-8") as fh:
            bruto = json.load(fh)
        doc = tratados.get(bruto.get("id"))
        if doc is None:
            # Foi descartado na Processed (quarentena ou duplicata): o corte
            # de qualidade vale para o corpo tanto quanto valeu para o resumo.
            fora_do_tratamento += 1
            continue
        texto = _limpa(bruto.get("texto") or "")
        if len(texto) < 2000:
            curtos += 1
            continue
        texto, _ = anon.limpa_texto(texto, nomes_por_id.get(doc["id"], {}))

        split = _split(doc.get("ano"))
        linha = {
            "text": (doc.get("titulo") or "") + "\n\n" + texto,
            "meta": {
                "id": doc["id"], "ano": doc.get("ano"), "nivel": doc.get("nivel"),
                "idioma": doc.get("idioma"), "instituicao": doc.get("instituicao"),
                "n_paginas": bruto.get("n_paginas"),
                "sha256_pdf": bruto.get("sha256_pdf"),
            },
        }
        saidas[split].write(json.dumps(linha, ensure_ascii=False) + "\n")
        contagem[split] += 1
        palavras_total += texto.count(" ") + 1

    for fh in saidas.values():
        fh.close()
    anon.salva_vault()

    tokens = int(palavras_total * TOKENS_POR_PALAVRA)
    st = {
        "descricao": "Pre-treino sobre o texto integral das teses: corpo extraido do "
                     "PDF, limpo e pseudonimizado com o mesmo vault dos metadados. "
                     "So entram documentos que sobreviveram a camada Processed.",
        "documentos": sum(contagem.values()),
        "splits": contagem,
        "tokens_estimados": tokens,
        "fora_do_tratamento": fora_do_tratamento,
        "texto_curto": curtos,
        "segundos": round(time.time() - t0, 1),
    }
    lineage.write_stats(destino, st)
    log.info("pretrain_fulltext: %d docs (%s), ~%.1fM tokens; %d fora do tratamento, "
             "%d curtos", st["documentos"], contagem, tokens / 1e6,
             fora_do_tratamento, curtos)
    return st


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    st = constroi()
    print(f"\ndocumentos: {st['documentos']} {st['splits']}")
    print(f"tokens estimados: {st['tokens_estimados']:,}".replace(",", "."))
    print(f"fora do tratamento: {st['fora_do_tratamento']} | curtos: {st['texto_curto']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
