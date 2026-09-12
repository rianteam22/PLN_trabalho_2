from __future__ import annotations

import gzip
import json
import sqlite3
import time
from collections import Counter
from pathlib import Path
from typing import Any

from .. import lineage, paths

ANO_MIN, ANO_MAX = 1900, 2030


_cache: dict[str, tuple[float, Any, Any]] = {}


def _cached(chave: str, ttl: float, assinatura: Any, calcula):
    """Memoiza ``calcula`` por ``ttl`` segundos, ou até ``assinatura`` mudar."""
    agora = time.time()
    if (item := _cache.get(chave)) is not None:
        t, sig, valor = item
        if sig == assinatura and agora - t < ttl:
            return valor
    valor = calcula()
    _cache[chave] = (agora, assinatura, valor)
    return valor


def _tamanho_dir(d: Path) -> tuple[int, int]:
    """``(n_arquivos, bytes)`` de uma árvore."""
    n = total = 0
    if not d.exists():
        return 0, 0
    for f in d.rglob("*"):
        if f.is_file():
            n += 1
            try:
                total += f.stat().st_size
            except OSError:
                pass
    return n, total


def _humano(n: int) -> str:
    for unidade in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.0f} {unidade}" if unidade == "B" else f"{n:.1f} {unidade}"
        n /= 1024
    return f"{n:.1f} PB"


def _checkpoint_resumo() -> dict[str, dict[str, int]]:
    if not paths.CHECKPOINT_DB.exists():
        return {}
    try:
        con = sqlite3.connect(f"file:{paths.CHECKPOINT_DB}?mode=ro", uri=True, timeout=5)
        try:
            linhas = con.execute(
                "SELECT kind, status, COUNT(*) FROM progress GROUP BY kind, status"
            ).fetchall()
        finally:
            con.close()
    except sqlite3.Error:
        return {}
    fora: dict[str, dict[str, int]] = {}
    for kind, status, n in linhas:
        fora.setdefault(kind, {})[status] = n
    return fora


def _ritmo_recente(janela_s: float = 300) -> dict[str, float]:
    """Itens por minuto nos últimos minutos, lido dos carimbos do checkpoint."""
    if not paths.CHECKPOINT_DB.exists():
        return {}
    corte = time.time() - janela_s
    try:
        con = sqlite3.connect(f"file:{paths.CHECKPOINT_DB}?mode=ro", uri=True, timeout=5)
        try:
            linhas = con.execute(
                "SELECT kind, COUNT(*), MIN(ts), MAX(ts) FROM progress "
                "WHERE ts > ? GROUP BY kind", (corte,)
            ).fetchall()
        finally:
            con.close()
    except sqlite3.Error:
        return {}
    fora = {}
    for kind, n, t0, t1 in linhas:
        span = max(t1 - t0, 1.0)
        fora[kind] = round(n / span * 60, 1)
    return fora


def _plano() -> dict[str, Any]:
    for f in sorted(paths.RAW_MANIFEST.glob("plan_*.json")):
        try:
            return json.loads(f.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
    return {}


def _distribuicoes(n_arquivos: int) -> dict[str, Any]:
    """Distribuições por ano, instituição e formato, a partir de ``raw/search``."""

    def calcula():
        anos, instituicoes, formatos, idiomas = Counter(), Counter(), Counter(), Counter()
        ids: set[str] = set()
        linhas = 0
        for f in paths.RAW_SEARCH.rglob("page=*.json.gz"):
            try:
                with gzip.open(f, "rt", encoding="utf-8") as fh:
                    dados = json.load(fh)
            except (OSError, json.JSONDecodeError, EOFError):
                continue
            for r in dados.get("records", []):
                linhas += 1
                if rid := r.get("id"):
                    ids.add(rid)
                for ano in r.get("publicationDates") or []:
                    anos[str(ano)[:4]] += 1
                for inst in r.get("institutions") or []:
                    instituicoes[inst] += 1
                for fmt in r.get("formats") or []:
                    formatos[fmt] += 1
                for lng in r.get("languages") or []:
                    idiomas[lng] += 1
        plausiveis, invalidos = {}, {}
        for a, n in anos.items():
            if a.isdigit() and ANO_MIN <= int(a) <= ANO_MAX:
                plausiveis[a] = n
            else:
                invalidos[a] = n

        return {
            "linhas_lidas": linhas,
            "ids_unicos": len(ids),
            "duplicatas": linhas - len(ids),
            "por_ano": sorted(plausiveis.items(), key=lambda kv: kv[0]),
            "anos_invalidos": sorted(invalidos.items(), key=lambda kv: -kv[1])[:12],
            "n_anos_invalidos": sum(invalidos.values()),
            "por_instituicao": instituicoes.most_common(15),
            "por_formato": formatos.most_common(),
            "por_idioma": idiomas.most_common(6),
            "n_instituicoes": len(instituicoes),
        }

    return _cached("dist", ttl=60, assinatura=n_arquivos, calcula=calcula)


def _log_recente(n: int = 14) -> list[str]:
    f = paths.RAW_MANIFEST / "harvest.log"
    if not f.exists():
        return []
    try:
        linhas = f.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    return linhas[-n:]


def _falhas(limite: int = 8) -> list[dict]:
    if not paths.CHECKPOINT_DB.exists():
        return []
    try:
        con = sqlite3.connect(f"file:{paths.CHECKPOINT_DB}?mode=ro", uri=True, timeout=5)
        try:
            linhas = con.execute(
                "SELECT kind, key, info FROM progress WHERE status = 'falhou' "
                "ORDER BY ts DESC LIMIT ?", (limite,)
            ).fetchall()
        finally:
            con.close()
    except sqlite3.Error:
        return []
    return [{"kind": k, "key": key, "erro": (json.loads(i).get("erro", "") if i else "")}
            for k, key, i in linhas]


def raw_stats() -> dict[str, Any]:
    plano = _plano()
    relatorio = plano.get("report", {})
    ckpt = _checkpoint_resumo()
    n_arq, bytes_ = _tamanho_dir(paths.RAW)

    paginas_ok = ckpt.get("search_page", {}).get("ok", 0)
    paginas_total = relatorio.get("n_paginas", 0)
    dist = _distribuicoes(n_arq) if paginas_ok else {}
    ids_unicos = dist.get("ids_unicos", 0)

    etapas = [
        {"nome": "Planejamento", "feito": relatorio.get("n_particoes", 0),
         "total": relatorio.get("n_particoes", 0),
         "detalhe": f"{relatorio.get('n_particoes', 0)} partições, "
                    f"{relatorio.get('requisicoes_planejamento', 0)} requisições"},
        {"nome": "Busca (metadados)", "feito": paginas_ok, "total": paginas_total,
         "detalhe": f"{paginas_ok}/{paginas_total} páginas"},
    ]

    rawdata_ok = ckpt.get("rawdata_page", {}).get("ok", 0)
    if rawdata_ok:
        etapas.append({
            "nome": "Dublin Core (busca)", "feito": rawdata_ok, "total": paginas_total,
            "detalhe": f"{rawdata_ok}/{paginas_total} páginas × 100 registros",
        })

    lotes_ok = ckpt.get("record_batch", {}).get("ok", 0)
    if lotes_ok:
        etapas.append({
            "nome": "Dublin Core (/record)", "feito": lotes_ok, "total": lotes_ok,
            "detalhe": f"{lotes_ok} lotes de 50 — caminho encerrado quando a BDTD "
                       f"passou a recusar URLs longas",
        })

    ft = ckpt.get("fulltext", {})
    if ft:
        tentados = sum(ft.values())
        obtidos = ft.get("ok", 0)
        # opcional: nao entra no criterio de completude da camada — e uma
        # extracao incremental por natureza, 13/21 nao significa "coleta aberta"
        etapas.append({
            "nome": "Texto integral (PDF)", "feito": obtidos, "total": tentados,
            "opcional": True,
            "detalhe": f"{obtidos} com texto de {tentados} tentados — "
                       + " · ".join(f"{k} {v}" for k, v in sorted(ft.items(),
                                                                  key=lambda kv: -kv[1])
                                    if k != "ok"),
        })

    return {
        "existe": bool(plano),
        "n_arquivos": n_arq,
        "bytes": bytes_,
        "tamanho": _humano(bytes_),
        "plano": {
            "total_declarado": relatorio.get("total_declarado"),
            "soma_particoes": relatorio.get("soma_particoes"),
            "registros_perdidos": relatorio.get("registros_perdidos"),
            "n_particoes": relatorio.get("n_particoes"),
            "n_paginas": relatorio.get("n_paginas"),
            "truncadas": len(relatorio.get("particoes_truncadas", []) or []),
        },
        "etapas": etapas,
        "checkpoint": ckpt,
        "ritmo_por_min": _ritmo_recente(),
        "distribuicoes": dist,
        "falhas": _falhas(),
        "log": _log_recente(),
    }


def _camada_publicada(diretorio: Path, titulo: str) -> dict[str, Any]:
    st = lineage.read_stats(diretorio)
    n_arq, bytes_ = _tamanho_dir(diretorio)
    return {
        "existe": st is not None,
        "titulo": titulo,
        "n_arquivos": n_arq,
        "bytes": bytes_,
        "tamanho": _humano(bytes_),
        **(st or {}),
    }


def snapshot() -> dict[str, Any]:
    """Retrato completo das quatro camadas."""
    return {
        "agora": time.strftime("%H:%M:%S"),
        "raw": raw_stats(),
        "staging": _camada_publicada(paths.STAGING, "Staging"),
        "processed": _camada_publicada(paths.PROCESSED, "Processed"),
        "curated": _camada_publicada(paths.CURATED, "Curated"),
    }
