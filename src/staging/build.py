from __future__ import annotations

import argparse
import gzip
import json
import logging
import time
from pathlib import Path
from typing import Any, Iterator

import pyarrow as pa
import pyarrow.parquet as pq

from .. import lineage, paths

log = logging.getLogger(__name__)

SAIDA = "documents.parquet"

ALIASES: dict[str, tuple[str, ...]] = {
    "titulo": ("title", "title_short"),
    "titulos": ("dc.title.none.fl_str_mv", "dc.title.pt_BR.fl_str_mv",
                "dc.title.alternative.none.fl_str_mv", "title_alt"),
    "autor": ("author", "dc.contributor.author.fl_str_mv"),
    "contribuidores": ("dc.contributor.none.fl_str_mv", "dc.contributor.advisor1.fl_str_mv",
                       "dc.contributor.advisor-co1.fl_str_mv"),
    "resumo": ("description", "dc.description.abstract.fl_str_mv",
               "dc.description.none.fl_str_mv", "dc.description.resumo.fl_str_mv"),
    "assuntos": ("topic", "dc.subject.por.fl_str_mv", "dc.subject.none.fl_str_mv",
                 "dc.subject.eng.fl_str_mv"),
    "data_publicacao": ("publishDate",),
    "datas": ("dc.date.none.fl_str_mv", "dc.date.issued.fl_str_mv"),
    "formato": ("format",),
    "idioma": ("language", "dc.language.iso.fl_str_mv"),
    "instituicao": ("institution",),
    "instituicao_nome": ("instname_str",),
    "rede": ("network_acronym_str",),
    "repositorio": ("reponame_str",),
    "urls": ("url", "dc.identifier.uri.fl_str_mv"),
    "direitos": ("eu_rights_str_mv", "dc.rights.driver.fl_str_mv"),
    "editora": ("dc.publisher.none.fl_str_mv", "publisher.none.fl_str_mv"),
    "email_repositorio": ("repository.mail.fl_str_mv",),
    "oai": ("oai_identifier_str",),
    "citacao": ("identifier_str_mv",),
}

PADROES_CAMPO: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "resumo": (("description", "abstract"), ("sponsorship", "provenance")),
    "titulos": (("title",), ("sort", "spelling")),
    "assuntos": (("subject", "topic"), ()),
    "contribuidores": (("contributor",), ("author",)),
}

ACUMULA = {"titulos", "resumos", "assuntos", "contribuidores"}

ESCALARES = {"id", "titulo", "autor", "resumo", "data_publicacao", "formato", "idioma",
             "instituicao", "instituicao_nome", "rede", "repositorio", "direitos",
             "email_repositorio", "oai", "citacao"}


def _lista(v: Any) -> list[str]:
    """Qualquer coisa vira lista de strings não vazias."""
    if v is None:
        return []
    if isinstance(v, str):
        v = [v]
    elif not isinstance(v, (list, tuple)):
        v = [v]
    fora = []
    for x in v:
        if x is None:
            continue
        s = str(x).strip()
        if s:
            fora.append(s)
    return fora


def _campos_por_padrao(raw: dict[str, Any], campo: str) -> list[str]:
    """Valores de qualquer chave cujo nome case com o padrão do campo."""
    regra = PADROES_CAMPO.get(campo)
    if not regra:
        return []
    inclui, exclui = regra
    fora: list[str] = []
    for chave, valor in raw.items():
        baixo = chave.lower()
        if any(x in baixo for x in exclui):
            continue
        if any(i in baixo for i in inclui):
            fora.extend(_lista(valor))
    return fora


def _extrai(raw: dict[str, Any], campo: str, acumula: bool = False) -> list[str]:
    """Valores de um campo lógico, resolvendo alias e padrão."""
    fora: list[str] = []
    for nome in ALIASES.get(campo, (campo,)):
        if (vals := _lista(raw.get(nome))):
            if not acumula:
                return vals
            fora.extend(vals)
    if acumula or not fora:
        fora.extend(_campos_por_padrao(raw, campo))

    vistos, unicos = set(), []
    for v in fora:
        if v not in vistos:
            vistos.add(v)
            unicos.append(v)
    return unicos if acumula else unicos[:1] if unicos else []


def _linha(registro: dict[str, Any]) -> dict[str, Any] | None:
    raw = registro.get("rawData") or {}
    rid = registro.get("id") or raw.get("id")
    if not rid:
        return None

    linha: dict[str, Any] = {"id": str(rid)}
    for campo in ALIASES:
        vals = _extrai(raw, campo, acumula=campo in ACUMULA)
        if campo in ESCALARES:
            linha[campo] = vals[0] if vals else None
        else:
            linha[campo] = vals

    todos = _extrai(raw, "titulos", acumula=True)
    if linha["titulo"] and linha["titulo"] not in todos:
        todos = [linha["titulo"], *todos]
    linha["titulos"] = todos

    resumos = _extrai(raw, "resumo", acumula=True)
    linha["resumo"] = resumos[0] if resumos else None
    linha["resumos"] = resumos

    linha["n_caracteres_resumo"] = len(linha["resumo"] or "")
    return linha


def _le_registros(diretorio: Path) -> Iterator[dict[str, Any]]:
    """Lê ``raw/records/`` uma vez por id."""
    vistos: set[str] = set()
    n_repetidos = 0
    for f in sorted(diretorio.rglob("*.json.gz")):
        try:
            with gzip.open(f, "rt", encoding="utf-8") as fh:
                registros = json.load(fh)
        except (OSError, json.JSONDecodeError, EOFError) as exc:
            log.warning("arquivo ilegivel %s: %s", f.name, exc)
            continue
        for reg in registros:
            rid = reg.get("id")
            if rid is not None:
                if rid in vistos:
                    n_repetidos += 1
                    continue
                vistos.add(rid)
            yield reg
    if n_repetidos:
        log.info("raw: %d registros repetidos entre caminhos de coleta, %d ids unicos",
                 n_repetidos, len(vistos))


ESQUEMA = pa.schema([
    ("id", pa.string()),
    ("titulo", pa.string()),
    ("titulos", pa.list_(pa.string())),
    ("autor", pa.string()),
    ("contribuidores", pa.list_(pa.string())),
    ("resumo", pa.string()),
    ("resumos", pa.list_(pa.string())),
    ("n_caracteres_resumo", pa.int32()),
    ("assuntos", pa.list_(pa.string())),
    ("data_publicacao", pa.string()),
    ("datas", pa.list_(pa.string())),
    ("formato", pa.string()),
    ("idioma", pa.string()),
    ("instituicao", pa.string()),
    ("instituicao_nome", pa.string()),
    ("rede", pa.string()),
    ("repositorio", pa.string()),
    ("urls", pa.list_(pa.string())),
    ("direitos", pa.string()),
    ("editora", pa.list_(pa.string())),
    ("email_repositorio", pa.string()),
    ("oai", pa.string()),
    ("citacao", pa.string()),
])


def _estatisticas(tabela: pa.Table, segundos: float, n_lidos: int) -> dict[str, Any]:
    total = tabela.num_rows
    colunas = []
    for campo in tabela.schema:
        col = tabela.column(campo.name)
        if pa.types.is_list(campo.type):
            comprimentos = pa.compute.list_value_length(col.combine_chunks())
            nao_vazias = pa.compute.sum(
                pa.compute.greater(comprimentos.fill_null(0), 0)).as_py() or 0
            distintos = None
        else:
            nao_vazias = total - col.null_count
            try:
                distintos = pa.compute.count_distinct(col).as_py()
            except pa.ArrowNotImplementedError:
                distintos = None
        colunas.append({
            "nome": campo.name,
            "tipo": str(campo.type),
            "preenchida_pct": round(nao_vazias / total * 100, 1) if total else 0.0,
            "distintos": distintos,
        })

    amostra = []
    for i in range(min(2, total)):
        r = {k: tabela.column(k)[i].as_py() for k in ("id", "titulo", "autor",
                                                      "instituicao", "data_publicacao")}
        resumo = (tabela.column("resumo")[i].as_py() or "")[:300]
        amostra.append(json.dumps({**r, "resumo": resumo + ("…" if len(resumo) == 300 else "")},
                                  ensure_ascii=False, indent=1))

    com_resumo = pa.compute.sum(
        pa.compute.greater(tabela.column("n_caracteres_resumo"), 0)).as_py() or 0

    return {
        "descricao": "Dublin Core de ~166 repositórios convertido em tabela tipada. "
                     "Sem limpeza, sem deduplicação — só resolução de forma.",
        "linhas": total,
        "registros_lidos": n_lidos,
        "segundos": round(segundos, 1),
        "kpis": {
            "Documentos": total,
            "Com resumo": com_resumo,
            "Sem resumo": total - com_resumo,
        },
        "colunas": colunas,
        "amostra": amostra,
    }


def build(entrada: Path = paths.RAW_RECORDS, saida: Path = paths.STAGING) -> dict[str, Any]:
    t0 = time.time()
    saida.mkdir(parents=True, exist_ok=True)

    linhas, n_lidos, sem_id = [], 0, 0
    for registro in _le_registros(entrada):
        n_lidos += 1
        if (linha := _linha(registro)) is None:
            sem_id += 1
            continue
        linhas.append(linha)
        if n_lidos % 20_000 == 0:
            log.info("staging: %d registros lidos", n_lidos)

    if not linhas:
        raise SystemExit(f"nenhum registro em {entrada}. Rode a coleta primeiro.")

    tabela = pa.Table.from_pylist(linhas, schema=ESQUEMA)
    pq.write_table(tabela, saida / SAIDA, compression="zstd")

    st = _estatisticas(tabela, time.time() - t0, n_lidos)
    st["registros_sem_id"] = sem_id
    lineage.write_stats(saida, st)

    log.info("staging: %d linhas de %d registros em %.1fs -> %s",
             tabela.num_rows, n_lidos, st["segundos"], saida / SAIDA)
    return st


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Constroi a camada Staging.")
    ap.add_argument("--entrada", type=Path, default=paths.RAW_RECORDS)
    ap.add_argument("--saida", type=Path, default=paths.STAGING)
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    st = build(args.entrada, args.saida)
    print(f"\n{st['linhas']:,} linhas | {st['kpis']['Com resumo']:,} com resumo "
          f"| {st['segundos']}s".replace(",", "."))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
