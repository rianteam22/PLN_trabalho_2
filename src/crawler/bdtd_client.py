from __future__ import annotations

import logging
import random
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import requests

log = logging.getLogger(__name__)

API_BASE = "https://bdtd.ibict.br/vufind/api/v1"

MAX_LIMIT = 100
MAX_PAGE = 10  # medido; acima disto o servidor repete a pagina 10. PLANO.md
MAX_RECORDS_PER_QUERY = MAX_LIMIT * MAX_PAGE

MAX_FILTERS = 2  # o 3o filter[] devolve 429, que nao e limite de taxa. PLANO.md

BLOCK_COOLDOWN = 45

CONNECTION_FAILURES_UNTIL_BLOCKED = 5

DEFAULT_REQUEST_BUDGET = 3_000

USER_AGENT = (
    "PLN-Trabalho2-Crawler/1.0 (pesquisa academica; coleta de metadados BDTD) "
    "python-requests"
)

RECORD_FIELDS = ["id", "rawData"]

SEARCH_FIELDS = [
    "id",
    "title",
    "authors",
    "formats",
    "languages",
    "publicationDates",
    "institutions",
    "urls",
    "subjects",
]


class BDTDError(RuntimeError):
    """A API respondeu 200 mas com ``status: ERROR`` no corpo."""


class BDTDParada(BDTDError):
    """Motivo para encerrar a execucao inteira, nao apenas o item atual."""


class BDTDOrcamentoEsgotado(BDTDParada):
    """Parada voluntaria: o orcamento da execucao acabou."""


class BDTDBlocked(BDTDParada):
    """O servidor parou de aceitar conexoes deste IP."""


class _RateLimiter:
    """Espaçamento mínimo entre requisições, seguro entre threads."""

    MAX_INTERVAL = 30.0
    RECOVERY_STREAK = 20

    def __init__(self, min_interval: float) -> None:
        self._base_interval = min_interval
        self._min_interval = min_interval
        self._lock = threading.Lock()
        self._next_allowed = 0.0
        self._streak = 0

    @property
    def interval(self) -> float:
        return self._min_interval

    def slow_down(self, factor: float) -> None:
        with self._lock:
            self._min_interval = min(self._min_interval * factor, self.MAX_INTERVAL)
            self._streak = 0
        log.warning("ritmo reduzido para %.2f req/s", 1.0 / self._min_interval)

    def on_success(self) -> None:
        """Conta um acerto e devolve ritmo quando a sequência se sustenta."""
        with self._lock:
            if self._min_interval <= self._base_interval:
                return
            self._streak += 1
            if self._streak < self.RECOVERY_STREAK:
                return
            self._streak = 0
            self._min_interval = max(self._base_interval, self._min_interval / 1.5)
            novo = self._min_interval
        log.info("ritmo recuperado para %.2f req/s", 1.0 / novo)

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            sleep_for = self._next_allowed - now
            self._next_allowed = max(now, self._next_allowed) + self._min_interval
        if sleep_for > 0:
            time.sleep(sleep_for)


@dataclass
class BDTDClient:
    """Cliente com retry exponencial e rate limit."""

    requests_per_second: float = 0.5  # 2 req/s levou a bloqueio de IP. PLANO.md
    request_budget: int | None = DEFAULT_REQUEST_BUDGET
    contact: str | None = None
    max_retries: int = 7
    timeout: float = 90.0
    base_url: str = API_BASE
    session: requests.Session = field(default_factory=requests.Session, repr=False)

    n_requests: int = field(default=0, init=False)
    n_retries: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        self._limiter = _RateLimiter(1.0 / self.requests_per_second)
        self._n_429 = 0
        self._n_conn_fail = 0
        self._prepare_session()

    @property
    def user_agent(self) -> str:
        return f"{USER_AGENT} ({self.contact})" if self.contact else USER_AGENT

    def _prepare_session(self) -> None:
        self.session.headers.update({"User-Agent": self.user_agent,
                                     "Accept": "application/json"})

    def _reset_session(self) -> None:
        try:
            self.session.close()
        except Exception:
            pass
        self.session = requests.Session()
        self._prepare_session()


    def _get(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}/{path}"
        last_exc: Exception | None = None
        n_403 = 0

        for attempt in range(self.max_retries):
            if attempt:
                delay = min(2**attempt, 60) * (0.5 + random.random())
                log.warning("tentativa %d/%d falhou, nova em %.1fs: %s",
                            attempt, self.max_retries, delay, str(last_exc)[:160])
                self.n_retries += 1
                time.sleep(delay)

            if self.request_budget is not None and self.n_requests >= self.request_budget:
                raise BDTDOrcamentoEsgotado(
                    f"orcamento de {self.request_budget} requisicoes atingido nesta "
                    f"execucao. Pare, espere e retome — o checkpoint continua de onde "
                    f"parou. Este limite existe porque uma coleta anterior fez ~4.300 "
                    f"requisicoes em 36 minutos a 2 req/s e teve o IP bloqueado "
                    f"no firewall (curva medida em docs/PLANO.md)."
                )

            self._limiter.wait()
            try:
                self.n_requests += 1
                resp = self.session.get(url, params=params, timeout=self.timeout)
                self._n_conn_fail = 0
            except (requests.ConnectTimeout, requests.ConnectionError) as exc:
                self._n_conn_fail += 1
                last_exc = exc
                if self._n_conn_fail >= CONNECTION_FAILURES_UNTIL_BLOCKED:
                    raise BDTDBlocked(
                        f"{self._n_conn_fail} falhas de conexao seguidas com "
                        f"{self.base_url}. O servidor provavelmente bloqueou este IP. "
                        f"Confirme com: curl -m 15 https://bdtd.ibict.br/vufind/ — se "
                        f"expirar enquanto https://www.ibict.br/ responde, e firewall. "
                        f"Espere algumas horas e retome com --rps menor; nada do que "
                        f"ja foi coletado se perde."
                    ) from exc
                continue
            except requests.RequestException as exc:
                last_exc = exc
                continue

            if resp.status_code in (403, 429) or resp.status_code >= 500:
                last_exc = requests.HTTPError(f"HTTP {resp.status_code}")

                if resp.status_code == 403:
                    n_403 += 1
                    if n_403 >= 2:
                        comprimento = len(resp.url)
                        raise BDTDError(
                            f"HTTP 403 repetido em {url} com URL de {comprimento} "
                            f"chars. A BDTD recusa URLs longas: medido em 09/09, "
                            f"641 chars passam e 688 nao. Reduza o tamanho do lote "
                            f"em vez de repetir — repetir 403 leva a bloqueio de IP."
                        ) from last_exc
                if retry_after := resp.headers.get("Retry-After"):
                    try:
                        time.sleep(min(float(retry_after), 300))
                        continue
                    except ValueError:
                        pass
                if resp.status_code == 429:
                    self._n_429 += 1
                    log.warning(
                        "HTTP 429 (#%d) — pausando %ds. Atencao: na BDTD o 429 costuma "
                        "significar consulta recusada (mais de %d filter[]), nao excesso "
                        "de velocidade; confira os filtros antes de culpar o ritmo.",
                        self._n_429, BLOCK_COOLDOWN, MAX_FILTERS)
                    time.sleep(BLOCK_COOLDOWN)
                    self._limiter.slow_down(factor=1.15)
                    if self._n_429 % 3 == 0:
                        log.warning("terceiro 429 seguido — recriando a sessao")
                        self._reset_session()
                continue

            resp.raise_for_status()

            try:
                payload = resp.json()
            except ValueError as exc:
                last_exc = BDTDError(f"resposta nao-JSON de {url}: {resp.text[:200]!r}")
                continue

            if payload.get("status") == "ERROR":
                raise BDTDError(f"{payload.get('statusMessage')} (params={params})")

            self._n_429 = 0
            self._limiter.on_success()
            return payload

        raise BDTDError(f"{self.max_retries} tentativas falharam em {url}") from last_exc


    def search(
        self,
        lookfor: str,
        *,
        page: int = 1,
        limit: int = MAX_LIMIT,
        type: str = "AllFields",
        filters: Sequence[str] = (),
        facets: Sequence[str] = (),
        fields: Sequence[str] | None = None,
        sort: str = "year",
    ) -> dict[str, Any]:
        """Uma página de resultados de busca."""
        if not 0 <= limit <= MAX_LIMIT:
            raise ValueError(f"limit deve estar entre 0 e {MAX_LIMIT}, recebido {limit}")
        if len(filters) > MAX_FILTERS:
            raise ValueError(
                f"a API aceita no maximo {MAX_FILTERS} filter[], recebidos "
                f"{len(filters)}: {list(filters)}. Combine as condicoes com AND "
                'num filtro so, ex.: (format:"masterThesis" AND publishDate:[2024 TO 2024])'
            )
        if page > MAX_PAGE:
            raise ValueError(
                f"page={page} passa do teto de {MAX_PAGE}; o servidor repetiria a "
                f"pagina {MAX_PAGE}. Particione a consulta em vez de paginar mais fundo."
            )

        params: dict[str, Any] = {
            "lookfor": lookfor,
            "type": type,
            "page": page,
            "limit": limit,
            "sort": sort,
        }
        if filters:
            params["filter[]"] = list(filters)
        if facets:
            params["facet[]"] = list(facets)
        if fields:
            params["field[]"] = list(fields)
        return self._get("search", params)

    def count(self, lookfor: str, *, filters: Sequence[str] = (), **kw: Any) -> int:
        """Só o ``resultCount`` de uma consulta, sem trazer registro nenhum."""
        return int(self.search(lookfor, limit=0, filters=filters, **kw)["resultCount"])

    def facet(
        self, lookfor: str, name: str, *, filters: Sequence[str] = (), **kw: Any
    ) -> list[tuple[str, int]]:
        """Valores de uma faceta, como ``(valor, contagem)``."""
        payload = self.search(lookfor, limit=0, filters=filters, facets=[name], **kw)
        return [(f["value"], int(f["count"])) for f in payload.get("facets", {}).get(name, [])]

    def records(self, ids: Iterable[str], *, fields: Sequence[str] = RECORD_FIELDS) -> list[dict]:
        """Metadados completos de um lote de registros."""
        ids = list(ids)
        if not ids:
            return []
        params: dict[str, Any] = {"id[]": ids, "field[]": list(fields)}
        return self._get("record", params).get("records", [])
