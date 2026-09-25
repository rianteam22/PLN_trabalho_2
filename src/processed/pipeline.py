from __future__ import annotations

import argparse
import json
import logging
import time
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from .. import lineage, paths
from ..lineage import StageReport
from . import anonimizacao, deduplicacao, normalizacao, padronizacao

log = logging.getLogger(__name__)

SAIDA = "documents_clean.parquet"

ESQUEMA = pa.schema([
    ("id", pa.string()),
    ("oai", pa.string()),
    ("titulo", pa.string()),
    ("titulo_en", pa.string()),
    ("resumo", pa.string()),
    ("resumo_en", pa.string()),
    ("n_caracteres", pa.int32()),
    ("n_palavras", pa.int32()),
    ("assuntos", pa.list_(pa.string())),
    ("autor", pa.string()),
    ("orientadores", pa.list_(pa.string())),
    ("lattes_ids", pa.list_(pa.string())),
    ("orcid_ids", pa.list_(pa.string())),
    ("ano", pa.int32()),
    ("nivel", pa.string()),
    ("idioma", pa.string()),
    ("idioma_declarado", pa.string()),
    ("instituicao", pa.string()),
    ("instituicao_nome", pa.string()),
    ("acesso", pa.string()),
    ("urls", pa.list_(pa.string())),
    ("email_repositorio", pa.string()),
])


def _grava_jsonl(caminho: Path, linhas: list[dict]) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with caminho.open("w", encoding="utf-8") as fh:
        for linha in linhas:
            fh.write(json.dumps(linha, ensure_ascii=False) + "\n")


def executa(entrada: Path, saida: Path, limite: int | None = None) -> dict[str, Any]:
    t0 = time.time()
    saida.mkdir(parents=True, exist_ok=True)

    tabela = pq.read_table(entrada / "documents.parquet")
    registros = tabela.to_pylist()
    if limite:
        registros = registros[:limite]
    log.info("lidos %d registros da Staging", len(registros))

    etapas: list[StageReport] = []

    et = StageReport("Padronização", len(registros),
                     "Vocabulário e tipos únicos: ano validado, nível, idioma "
                     "reclassificado pelo texto, orientadores separados do Lattes.")
    problemas: Counter = Counter()
    padronizados = []
    for r in registros:
        reg, probs = padronizacao.padroniza(r)
        problemas.update(probs)
        padronizados.append(reg)
    et.anota(**{k: v for k, v in problemas.items()})
    etapas.append(et.finaliza(len(padronizados)))
    log.info("padronizacao: %s", dict(problemas))

    et = StageReport("Normalização", len(padronizados),
                     "Limpeza de texto e filtros de qualidade. Descartes vão "
                     "para _rejected/ com o motivo, não são apagados.")
    transformacoes: Counter = Counter()
    normalizados = []
    for reg in padronizados:
        reg, feitas = normalizacao.normaliza(reg)
        transformacoes.update(feitas)
        normalizados.append(reg)

    boilerplate = normalizacao.detecta_boilerplate(r.get("resumo") for r in normalizados)
    if boilerplate:
        log.info("boilerplate: %d textos distintos ocupando o campo de resumo em %d registros",
                 len(boilerplate), sum(boilerplate.values()))
        et.anota(textos_boilerplate=len(boilerplate))

    aprovados, rejeitados = [], []
    for reg in normalizados:
        if (motivo := normalizacao.avalia_qualidade(reg, boilerplate)):
            rejeitados.append({"id": reg["id"], "motivo": motivo,
                               "titulo": reg.get("titulo"),
                               "n_caracteres": reg.get("n_caracteres", 0),
                               "instituicao": reg.get("instituicao")})
            et.descartou(motivo, 1)
        else:
            aprovados.append(reg)
    et.anota(**{k: v for k, v in transformacoes.items()})
    etapas.append(et.finaliza(len(aprovados)))
    _grava_jsonl(paths.PROCESSED_REJECTED / "quarentena.jsonl", rejeitados)
    log.info("normalizacao: %d aprovados, %d em quarentena", len(aprovados), len(rejeitados))

    et = StageReport("Deduplicação", len(aprovados),
                     "Três níveis: hash exato, chave (título, autor, ano) e "
                     "MinHash/LSH com Jaccard ≥ 0,85. Clusters vão para _dedup/.")
    mantidos, duplicatas, dedup_stats = deduplicacao.deduplica(aprovados)
    for nivel in ("identico", "chave_de_negocio", "quase_duplicata"):
        et.descartou(nivel, dedup_stats[nivel])
    et.anota(clusters=dedup_stats["clusters"], maior_cluster=dedup_stats["maior_cluster"])
    etapas.append(et.finaliza(len(mantidos)))
    _grava_jsonl(paths.PROCESSED_DEDUP / "duplicatas.jsonl", duplicatas)

    et = StageReport("Anonimização", len(mantidos),
                     "Pseudonimização consistente por HMAC. O mapa reverso fica "
                     "em _pii/, fora da camada Curated.")
    anon = anonimizacao.Anonimizador(paths.PROCESSED_PII)
    limpos = [anon.anonimiza(r) for r in mantidos]
    st_anon = anon.estatisticas()
    et.anota(entidades_distintas=st_anon["entidades_distintas"],
             **st_anon["ocorrencias"])
    etapas.append(et.finaliza(len(limpos)))
    anon.salva_vault(recomeca=True)

    auditoria = anonimizacao.auditoria_residual(limpos)
    if auditoria["total_residual"]:
        log.error("PII RESIDUAL: %s | exemplos: %s",
                  auditoria["residual"], auditoria["exemplos"][:3])
    else:
        log.info("auditoria: nenhuma PII residual em %d registros amostrados",
                 auditoria["amostrados"])

    for r in limpos:
        for campo in ESQUEMA.names:
            r.setdefault(campo, None)
    final = pa.Table.from_pylist([{k: r[k] for k in ESQUEMA.names} for r in limpos],
                                 schema=ESQUEMA)
    pq.write_table(final, saida / SAIDA, compression="zstd")

    st = {
        "descricao": "Padronização → normalização → deduplicação → anonimização. "
                     "Cada descarte é registrado com o motivo.",
        "entrada": len(registros),
        "saida": len(limpos),
        "linhas": len(limpos),
        "segundos": round(time.time() - t0, 1),
        "etapas": [e.to_dict() for e in etapas],
        "kpis": {
            "Entrada (Staging)": len(registros),
            "Saída (Processed)": len(limpos),
            "Retidos": f"{len(limpos) / max(len(registros), 1) * 100:.1f}%",
        },
        "auditoria_pii": auditoria,
        "amostra": [json.dumps({k: (v[:280] + "…" if isinstance(v, str) and len(v) > 280 else v)
                                for k, v in limpos[i].items()
                                if k in ("id", "titulo", "autor", "orientadores",
                                         "ano", "nivel", "instituicao", "resumo")},
                               ensure_ascii=False, indent=1)
                    for i in range(min(2, len(limpos)))],
    }
    lineage.write_stats(saida, st)
    log.info("processed: %d -> %d registros em %.1fs", len(registros), len(limpos),
             st["segundos"])
    return st


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Pipeline de tratamento (camada Processed).")
    ap.add_argument("--entrada", type=Path, default=paths.STAGING)
    ap.add_argument("--saida", type=Path, default=paths.PROCESSED)
    ap.add_argument("--limite", type=int, default=None,
                    help="processa só os N primeiros registros (para iterar rápido)")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    st = executa(args.entrada, args.saida, args.limite)

    print(f"\n{'etapa':<18}{'entrada':>9}{'saída':>9}{'removidos':>11}")
    for e in st["etapas"]:
        print(f"{e['nome']:<18}{e['entrada']:>9,}{e['saida']:>9,}{e['removidos']:>11,}"
              .replace(",", "."))
    print(f"\nretidos: {st['kpis']['Retidos']} | PII residual: "
          f"{st['auditoria_pii']['total_residual']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
