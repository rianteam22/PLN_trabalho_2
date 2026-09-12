from __future__ import annotations

import random
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.crawler.bdtd_client import MAX_FILTERS
from src.crawler.partitioner import DEFAULT_THRESHOLD, plan_partitions

FACET_CAP = 30


@dataclass
class Doc:
    format: str
    year: int
    institution: str


class FakeAPIError(AssertionError):
    """O particionador montou uma consulta que a API real recusaria."""


class FakeClient:
    """Cliente falso com as mesmas limitações medidas na API da BDTD."""

    def __init__(self, docs: list[Doc]) -> None:
        self.docs = docs
        self.n_requests = 0
        self.n_retries = 0


    _cache: dict[str, object] = {}

    @staticmethod
    def _compile_clause(clause: str):
        field, _, value = clause.strip().partition(":")
        field = {"publishDate": "year"}.get(field, field)

        if m := re.fullmatch(r"\[(\S+) TO (\S+)([\]}])", value):
            lo, hi, fecho = m.groups()
            if field == "year":
                lo_n = None if lo == "*" else int(lo)
                hi_n = None if hi == "*" else int(hi)
                incl = fecho == "]"

                def pred(d, lo_n=lo_n, hi_n=hi_n, incl=incl):
                    y = d.year
                    return ((lo_n is None or y >= lo_n)
                            and (hi_n is None or (y <= hi_n if incl else y < hi_n)))
            else:
                lo_s = None if lo == "*" else lo
                hi_s = None if hi == "*" else hi
                incl = fecho == "]"

                def pred(d, field=field, lo_s=lo_s, hi_s=hi_s, incl=incl):
                    v = str(getattr(d, field))
                    return ((lo_s is None or v >= lo_s)
                            and (hi_s is None or (v <= hi_s if incl else v < hi_s)))
            return pred

        alvo = value.strip('"')
        return lambda d, field=field, alvo=alvo: str(getattr(d, field)) == alvo

    @classmethod
    def _compile(cls, expr: str):
        if (fn := cls._cache.get(expr)) is not None:
            return fn
        corpo = expr.strip()
        if corpo.startswith("(") and corpo.endswith(")"):
            corpo = corpo[1:-1]
        preds = [cls._compile_clause(c) for c in corpo.split(" AND ")]
        fn = lambda d, preds=preds: all(p(d) for p in preds)
        cls._cache[expr] = fn
        return fn

    @classmethod
    def _expr_matches(cls, doc: Doc, expr: str) -> bool:
        """Avalia ``(a AND b AND c)`` — a forma que a API aceita num filtro só."""
        return cls._compile(expr)(doc)

    def _select(self, filters) -> list[Doc]:
        if len(filters) > MAX_FILTERS:
            raise FakeAPIError(
                f"{len(filters)} filter[] enviados; a API recusa acima de {MAX_FILTERS}"
            )
        self.n_requests += 1
        preds = [self._compile(f) for f in filters]
        return [d for d in self.docs if all(p(d) for p in preds)]


    def count(self, lookfor, *, filters=(), **kw) -> int:
        return len(self._select(filters))

    def facet(self, lookfor, name, *, filters=(), **kw) -> list[tuple[str, int]]:
        counts = Counter(getattr(d, name) for d in self._select(filters))
        return counts.most_common(FACET_CAP)


def make_corpus(n=40_000, seed=42) -> list[Doc]:
    """Corpus sintético com a mesma forma torta do real."""
    rng = random.Random(seed)
    grandes = [f"UNIV{i:02d}" for i in range(30)]
    cauda = [f"PEQ{i:03d}" for i in range(400)]
    docs = []
    for _ in range(n):
        fmt = "masterThesis" if rng.random() < 0.733 else "doctoralThesis"
        year = min(2026, max(1996, int(rng.gauss(2014, 7))))
        inst = rng.choice(grandes) if rng.random() < 0.75 else rng.choice(cauda)
        docs.append(Doc(fmt, year, inst))
    return docs


def _check(docs: list[Doc], label: str) -> None:
    client = FakeClient(docs)
    partitions, report = plan_partitions(client, "economia")

    triplas = {(d.format, d.year, d.institution) for d in docs}
    representantes = [Doc(*t) for t in triplas]
    descobertos = [
        d for d in representantes
        if not any(FakeClient._expr_matches(d, p.filter_expr) for p in partitions)
    ]
    assert not descobertos, (
        f"{label}: {len(descobertos)} combinacoes nao caem em nenhuma particao, "
        f"ex.: {descobertos[:3]}"
    )

    estouradas = [p for p in partitions if p.truncated]
    assert not estouradas, f"{label}: {len(estouradas)} particoes acima do teto: {estouradas[:2]}"

    assert report["registros_perdidos"] == 0, f"{label}: {report['registros_perdidos']} perdidos"
    assert report["soma_particoes"] >= len(docs)

    print(f"  {label}: {len(partitions)} particoes, {report['n_paginas']} paginas, "
          f"{client.n_requests} requisicoes de planejamento — cobertura total")


def test_cobertura_corpus_realista():
    _check(make_corpus(), "corpus realista (40k, mesma forma do real)")


def test_cobertura_ano_unico_denso():
    """Caso difícil: um único ano estourando o limite sozinho."""
    rng = random.Random(7)
    docs = [Doc("masterThesis", 2020,
                f"UNIV{rng.randrange(30):02d}" if rng.random() < 0.6
                else f"PEQ{rng.randrange(400):03d}")
            for _ in range(20_000)]
    _check(docs, "ano unico denso (20k em 2020)")


def test_cobertura_anos_fora_da_faixa():
    """Regressão: registros com ano fora da faixa densa não podem sumir."""
    docs = make_corpus(n=20_000, seed=5)
    docs += [Doc("masterThesis", 1687, "UNIV01"),
             Doc("doctoralThesis", 1899, "PEQ042"),
             Doc("masterThesis", 2067, "UNIV07")]
    docs += [Doc("masterThesis", 1990 + (i % 6), f"UNIV{i % 30:02d}") for i in range(3_000)]
    _check(docs, "anos fora da faixa densa (1687, 1899, 2067)")


def test_cobertura_instituicao_dominante():
    """Caso extremo: metade da base numa instituição só."""
    docs = ([Doc("masterThesis", 2020, "USP") for _ in range(9_000)]
            + [Doc("masterThesis", 2020, f"PEQ{i % 300:03d}") for i in range(3_000)])
    client = FakeClient(docs)
    partitions, report = plan_partitions(client, "economia")

    assert report["registros_perdidos"] > 0, "deveria admitir que ha registros inalcancaveis"
    assert report["particoes_truncadas"], "deveria listar a particao irredutivel"
    print(f"  instituicao dominante: {len(partitions)} particoes, "
          f"{report['registros_perdidos']} registros denunciados como inalcancaveis")


def test_respeita_teto_de_filtros():
    """O particionador nunca pode enviar mais de 2 ``filter[]``."""
    client = FakeClient(make_corpus(n=8_000, seed=3))
    partitions, _ = plan_partitions(client, "economia")
    assert partitions
    for p in partitions:
        assert p.filter_expr.startswith("(") and p.filter_expr.endswith(")")
    print(f"  teto de filtros respeitado em {len(partitions)} particoes")


def test_particoes_pequenas_nao_sao_divididas():
    """Base pequena deve virar poucas partições — sem subdivisão inútil."""
    docs = make_corpus(n=3_000, seed=1)
    client = FakeClient(docs)
    partitions, _ = plan_partitions(client, "economia")
    assert all(p.count <= DEFAULT_THRESHOLD for p in partitions)
    assert len(partitions) <= 8, f"dividiu demais: {len(partitions)} particoes para 3k registros"
    print(f"  base pequena (3k): {len(partitions)} particoes")


if __name__ == "__main__":
    import logging

    logging.basicConfig(level=logging.CRITICAL)
    testes = [test_cobertura_corpus_realista,
              test_cobertura_ano_unico_denso,
              test_cobertura_anos_fora_da_faixa,
              test_cobertura_instituicao_dominante,
              test_respeita_teto_de_filtros,
              test_particoes_pequenas_nao_sao_divididas]
    for fn in testes:
        print(f"\n{fn.__name__}")
        fn()
    print(f"\n{len(testes)} testes passaram.")
