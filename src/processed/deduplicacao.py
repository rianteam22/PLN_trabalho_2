from __future__ import annotations

import hashlib
import logging
import re
import unicodedata
from collections import defaultdict
from typing import Any, Iterable

from datasketch import MinHash, MinHashLSH

log = logging.getLogger(__name__)

LIMIAR_JACCARD = 0.85

N_PERM = 128

N_SHINGLE = 5

_NAO_ALFANUM = re.compile(r"[^\w\s]", re.UNICODE)
_ESPACOS = re.compile(r"\s+")


def chave_texto(texto: str | None) -> str:
    """Forma canônica para comparação: sem acento, sem pontuação, minúscula."""
    if not texto:
        return ""
    t = unicodedata.normalize("NFKD", texto.lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = _NAO_ALFANUM.sub(" ", t)
    return _ESPACOS.sub(" ", t).strip()


def _sha(texto: str) -> str:
    return hashlib.sha256(texto.encode("utf-8")).hexdigest()


LIMIAR_TITULO = 0.5  # trava: boilerplate identico ja fundiu 269 teses distintas


def titulos_compativeis(a: str | None, b: str | None) -> bool:
    """Trava contra fusão de trabalhos distintos."""
    ta, tb = set(a.split()), set(b.split())
    if not ta or not tb:
        return True
    return len(ta & tb) / len(ta | tb) >= LIMIAR_TITULO


def _completude(reg: dict[str, Any]) -> tuple:
    """Quanto um registro "vale" na disputa por representante do cluster."""
    return (
        len(reg.get("resumo") or ""),
        len(reg.get("assuntos") or []),
        sum(1 for c in ("titulo_en", "resumo_en", "autor", "ano", "acesso") if reg.get(c)),
        len(reg.get("orientadores") or []),
        reg.get("id") or "",
    )


def _minhash(texto: str) -> MinHash:
    m = MinHash(num_perm=N_PERM)
    palavras = texto.split()
    if len(palavras) < N_SHINGLE:
        for p in palavras:
            m.update(p.encode("utf-8"))
        return m
    for i in range(len(palavras) - N_SHINGLE + 1):
        m.update(" ".join(palavras[i:i + N_SHINGLE]).encode("utf-8"))
    return m


class _Clusters:
    """União de conjuntos (union-find) para juntar duplicatas dos três níveis."""

    def __init__(self) -> None:
        self.pai: dict[str, str] = {}

    def raiz(self, x: str) -> str:
        self.pai.setdefault(x, x)
        while self.pai[x] != x:
            self.pai[x] = self.pai[self.pai[x]]
            x = self.pai[x]
        return x

    def une(self, a: str, b: str) -> None:
        ra, rb = self.raiz(a), self.raiz(b)
        if ra != rb:
            self.pai[rb] = ra

    def grupos(self) -> dict[str, list[str]]:
        fora: dict[str, list[str]] = defaultdict(list)
        for x in self.pai:
            fora[self.raiz(x)].append(x)
        return {r: sorted(m) for r, m in fora.items() if len(m) > 1}


def deduplica(registros: Iterable[dict[str, Any]]) -> tuple[list[dict], list[dict], dict]:
    """Devolve ``(mantidos, duplicatas, estatísticas)``."""
    registros = list(registros)
    por_id = {r["id"]: r for r in registros}
    uniao = _Clusters()
    contagem = {"identico": 0, "chave_de_negocio": 0, "quase_duplicata": 0,
                "barrado_por_titulo": 0}

    titulos = {r["id"]: chave_texto(r.get("titulo")) for r in registros}

    por_hash: dict[str, list[str]] = defaultdict(list)
    for r in registros:
        h = _sha(chave_texto(r.get("resumo")) or chave_texto(r.get("titulo")))
        casou = False
        for anterior in por_hash[h]:
            if titulos_compativeis(titulos[anterior], titulos[r["id"]]):
                uniao.une(anterior, r["id"])
                contagem["identico"] += 1
                casou = True
                break
        if not casou:
            por_hash[h].append(r["id"])

    por_chave: dict[tuple, str] = {}
    for r in registros:
        titulo = chave_texto(r.get("titulo"))
        if not titulo:
            continue
        chave = (titulo, chave_texto(r.get("autor")), r.get("ano"))
        if (anterior := por_chave.get(chave)) is not None:
            if uniao.raiz(anterior) != uniao.raiz(r["id"]):
                contagem["chave_de_negocio"] += 1
            uniao.une(anterior, r["id"])
        else:
            por_chave[chave] = r["id"]

    lsh = MinHashLSH(threshold=LIMIAR_JACCARD, num_perm=N_PERM)
    assinaturas: dict[str, MinHash] = {}
    for i, r in enumerate(registros):
        texto = chave_texto(r.get("resumo"))
        if len(texto.split()) < N_SHINGLE * 2:
            continue
        m = _minhash(texto)
        for vizinho in lsh.query(m):
            if not titulos_compativeis(titulos[vizinho], titulos[r["id"]]):
                contagem["barrado_por_titulo"] += 1
                continue
            if uniao.raiz(vizinho) != uniao.raiz(r["id"]):
                contagem["quase_duplicata"] += 1
            uniao.une(vizinho, r["id"])
        lsh.insert(r["id"], m)
        assinaturas[r["id"]] = m
        if i and i % 20_000 == 0:
            log.info("dedup: %d/%d registros indexados", i, len(registros))

    grupos = uniao.grupos()
    descartados: set[str] = set()
    duplicatas: list[dict] = []
    for raiz, membros in grupos.items():
        vivos = [por_id[m] for m in membros if m in por_id]
        if len(vivos) < 2:
            continue
        representante = max(vivos, key=_completude)
        for r in vivos:
            if r["id"] == representante["id"]:
                continue
            descartados.add(r["id"])
            duplicatas.append({
                "id": r["id"],
                "representante": representante["id"],
                "cluster": raiz,
                "titulo": r.get("titulo"),
                "instituicao": r.get("instituicao"),
                "n_caracteres": len(r.get("resumo") or ""),
            })

    mantidos = [r for r in registros if r["id"] not in descartados]
    maiores = sorted(grupos.values(), key=len, reverse=True)[:5]
    stats = {
        **contagem,
        "clusters": len(grupos),
        "removidos": len(descartados),
        "maior_cluster": len(maiores[0]) if maiores else 0,
    }
    log.info("dedup: %d clusters, %d removidos de %d", len(grupos), len(descartados),
             len(registros))
    return mantidos, duplicatas, stats
