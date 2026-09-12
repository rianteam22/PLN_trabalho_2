from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from typing import Sequence

from .bdtd_client import MAX_LIMIT, MAX_RECORDS_PER_QUERY, BDTDClient

log = logging.getLogger(__name__)

DEFAULT_THRESHOLD = 950  # folga sob o teto de 1000 registros por consulta

YEAR_LO = 1996
YEAR_HI = 2026

YEAR_FLOOR = 1500
YEAR_CEIL = 2200

_ALPHA = "-0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_"
_BASE = len(_ALPHA)
_IDX = {c: i for i, c in enumerate(_ALPHA)}
_WIDTH = 6


def _encode(s: str) -> int:
    v = 0
    for i in range(_WIDTH):
        c = s[i].upper() if i < len(s) else _ALPHA[0]
        v = v * _BASE + _IDX.get(c, 0)
    return v


def _decode(v: int) -> str:
    out: list[str] = []
    for _ in range(_WIDTH):
        v, r = divmod(v, _BASE)
        out.append(_ALPHA[r])
    return "".join(reversed(out))


def _mid_code(lo: str | None, hi: str | None) -> str | None:
    """Ponto médio lexicográfico entre dois códigos de instituição."""
    a = _encode(lo) if lo else 0
    b = _encode(hi) if hi else _BASE**_WIDTH - 1
    if b - a <= 1:
        return None
    mid = _decode((a + b) // 2)
    if (lo and mid <= lo) or (hi and mid >= hi):
        return None
    return mid


def _year_clause(lo: int | None, hi: int | None) -> str:
    return f"publishDate:[{lo if lo is not None else '*'} TO {hi if hi is not None else '*'}]"


def _inst_clause(lo: str | None, hi: str | None) -> str:
    """Intervalo alfabético com topo **exclusivo**."""
    return f"institution:[{lo or '*'} TO {hi or '*'}" + ("}" if hi else "]")


@dataclass(frozen=True)
class Partition:
    """Uma consulta que cabe no teto de paginação da API."""

    clauses: tuple[str, ...]
    count: int

    @property
    def filter_expr(self) -> str:
        """A expressão para o parâmetro ``filter[]``."""
        return "(" + " AND ".join(self.clauses) + ")"

    @property
    def n_pages(self) -> int:
        return min(-(-self.count // MAX_LIMIT), MAX_RECORDS_PER_QUERY // MAX_LIMIT)

    @property
    def truncated(self) -> bool:
        return self.count > MAX_RECORDS_PER_QUERY

    @property
    def key(self) -> str:
        """Identificador estável, usado como nome de diretório em ``raw/``."""
        return hashlib.sha1(self.filter_expr.encode()).hexdigest()[:12]

    def __str__(self) -> str:
        return f"{self.filter_expr} [{self.count}]"


class _Planner:
    def __init__(
        self,
        client: BDTDClient,
        lookfor: str,
        threshold: int = DEFAULT_THRESHOLD,
        search_type: str = "AllFields",
    ) -> None:
        self.client = client
        self.lookfor = lookfor
        self.threshold = threshold
        self.search_type = search_type
        self.leaves: list[Partition] = []
        self.truncated: list[Partition] = []

    def _count(self, clauses: Sequence[str]) -> int:
        expr = "(" + " AND ".join(clauses) + ")" if clauses else None
        return self.client.count(
            self.lookfor, filters=[expr] if expr else [], type=self.search_type
        )

    def _emit(self, clauses: Sequence[str], count: int) -> None:
        if count <= 0:
            return
        part = Partition(tuple(clauses), count)
        self.leaves.append(part)
        if part.truncated:
            self.truncated.append(part)
            log.error(
                "PARTICAO IRREDUTIVEL: %d registros em %s — acima do teto de %d. "
                "Apenas os primeiros %d serao coletados.",
                count, part.filter_expr, MAX_RECORDS_PER_QUERY, MAX_RECORDS_PER_QUERY,
            )


    def _split_institutions(
        self, base: Sequence[str], lo: str | None, hi: str | None, count: int | None = None
    ) -> None:
        """Divide o espaço alfabético de ``institution`` ao meio, recursivamente."""
        clauses = [*base, _inst_clause(lo, hi)]
        if count is None:
            count = self._count(clauses)
        if count == 0:
            return
        if count <= self.threshold:
            self._emit(clauses, count)
            return

        mid = _mid_code(lo, hi)
        if mid is None:
            self._emit(clauses, count)
            return
        self._split_institutions(base, lo, mid)
        self._split_institutions(base, mid, hi)


    def _year_pivot(self, lo: int | None, hi: int | None) -> int | None:
        """Onde cortar um intervalo de anos, **preservando as pontas abertas**."""
        if lo is not None and hi is not None:
            return (lo + hi) // 2 if lo < hi else None
        if lo is None and hi is None:
            return YEAR_LO - 1
        if lo is None:
            return (YEAR_FLOOR + hi) // 2 if hi > YEAR_FLOOR else None
        return (lo + YEAR_CEIL) // 2 if lo < YEAR_CEIL else None

    def _split_years(self, base: Sequence[str], lo: int | None, hi: int | None) -> None:
        """Divide um intervalo de anos até caber no limite."""
        clauses = [*base, _year_clause(lo, hi)]
        count = self._count(clauses)
        if count == 0:
            return
        if count <= self.threshold:
            self._emit(clauses, count)
            return

        pivot = self._year_pivot(lo, hi)
        if pivot is None:
            log.debug("intervalo [%s,%s] com %d registros; dividindo por institution",
                      lo, hi, count)
            self._split_institutions(clauses, None, None, count)
            return
        self._split_years(base, lo, pivot)
        self._split_years(base, pivot + 1, hi)


    def _split_format(self) -> None:
        total = self._count([])
        formats = self.client.facet(self.lookfor, "format", type=self.search_type)
        covered = sum(n for _, n in formats)

        groups = [[f'format:"{v}"'] for v, _ in formats]
        if covered != total:
            log.warning(
                "format nao e mais exaustivo (facetas somam %d de %d); "
                "adicionando varredura sem filtro de formato",
                covered, total,
            )
            groups.append([])

        for group in groups:
            self._split_years(group, None, None)

    def run(self) -> list[Partition]:
        self._split_format()
        return self.leaves


def plan_partitions(
    client: BDTDClient,
    lookfor: str,
    *,
    threshold: int = DEFAULT_THRESHOLD,
    search_type: str = "AllFields",
) -> tuple[list[Partition], dict]:
    """Monta o plano de coleta e o audita contra o total declarado pela API."""
    planner = _Planner(client, lookfor, threshold, search_type)
    total = planner._count([])
    log.info("planejando particoes para %r: %d registros", lookfor, total)

    reqs_before = client.n_requests
    partitions = planner.run()

    soma = sum(p.count for p in partitions)
    alcancavel = sum(min(p.count, MAX_RECORDS_PER_QUERY) for p in partitions)

    report = {
        "lookfor": lookfor,
        "total_declarado": total,
        "soma_particoes": soma,
        "alcancavel": alcancavel,
        "n_particoes": len(partitions),
        "n_paginas": sum(p.n_pages for p in partitions),
        "particoes_truncadas": [str(p) for p in planner.truncated],
        "registros_perdidos": max(0, total - alcancavel),
        "requisicoes_planejamento": client.n_requests - reqs_before,
    }

    if report["registros_perdidos"]:
        log.error("PLANO INCOMPLETO: %d registros inalcancaveis em %d particoes truncadas",
                  report["registros_perdidos"], len(planner.truncated))
    elif soma < total:
        log.error("PLANO INCOMPLETO: particoes somam %d de %d", soma, total)
    else:
        log.info("plano completo: %d particoes, %d paginas, cobrindo %d/%d registros",
                 len(partitions), report["n_paginas"], soma, total)
    return partitions, report
