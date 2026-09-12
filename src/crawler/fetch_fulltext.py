from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import logging
import sys
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import requests

from .. import lineage, paths
from . import resolvers
from .checkpoint import Checkpoint

log = logging.getLogger(__name__)

USER_AGENT = ("PLN-trabalho2/1.0 (coleta academica de teses; "
              "extrai texto e descarta o PDF)")

ESPERA_HOST = 3.0

POR_HOST = 5

TAMANHO_MAX_MB = 60

MIN_CARACTERES = 500

TIMEOUT = (10, 60)

DEFINITIVOS = ("ok", "sem_url", "sem_link", "robots", "spa_sem_html",
               "sem_camada_de_texto")


class Cortesia:
    """Relógio e ``robots.txt`` por host."""

    def __init__(self, espera: float = ESPERA_HOST) -> None:
        self.espera = espera
        self._ultimo: dict[str, float] = {}
        self._robots: dict[str, RobotFileParser | None] = {}

    def espera_vez(self, url: str) -> None:
        host = urlparse(url).netloc
        agora = time.monotonic()
        falta = self.espera - (agora - self._ultimo.get(host, 0.0))
        if falta > 0:
            time.sleep(falta)
        self._ultimo[host] = time.monotonic()

    def permitido(self, url: str) -> bool:
        """``robots.txt`` do host permite buscar esta URL?"""
        p = urlparse(url)
        host = f"{p.scheme}://{p.netloc}"
        if host not in self._robots:
            rp = RobotFileParser()
            rp.set_url(host + "/robots.txt")
            try:
                resp = requests.get(host + "/robots.txt", timeout=(5, 10),
                                    headers={"User-Agent": USER_AGENT})
                if resp.ok and "text" in resp.headers.get("content-type", ""):
                    rp.parse(resp.text.splitlines())
                else:
                    rp = None
            except requests.RequestException:
                rp = None
            self._robots[host] = rp
            log.debug("robots.txt de %s: %s", host, "lido" if rp else "ausente")
        rp = self._robots[host]
        return True if rp is None else rp.can_fetch(USER_AGENT, url)


@dataclass
class Resultado:
    doc_id: str
    estado: str
    texto: str = ""
    detalhe: dict[str, Any] = field(default_factory=dict)


def _baixa(sessao: requests.Session, url: str, tamanho_max: int) -> bytes:
    """Baixa em streaming, abortando se passar do teto ou não for PDF."""
    with sessao.get(url, stream=True, timeout=TIMEOUT, allow_redirects=True) as r:
        r.raise_for_status()
        pedacos, total = [], 0
        for pedaco in r.iter_content(chunk_size=65536):
            if not pedaco:
                continue
            if not pedacos and not pedaco.lstrip()[:5].startswith(b"%PDF-"):
                raise ValueError("nao e PDF (assinatura ausente)")
            pedacos.append(pedaco)
            total += len(pedaco)
            if total > tamanho_max:
                raise ValueError(f"passa de {tamanho_max // 1_000_000} MB")
        return b"".join(pedacos)


def _extrai_texto(pdf: bytes) -> tuple[str, int]:
    import pymupdf

    with pymupdf.open(stream=pdf, filetype="pdf") as doc:
        paginas = [p.get_text() for p in doc]
        return "\n\n".join(paginas).strip(), len(paginas)


def processa(
    doc: dict[str, Any],
    sessao: requests.Session,
    cortesia: Cortesia,
    *,
    tamanho_max: int,
) -> Resultado:
    """Um documento: resolve, baixa, extrai, descarta o PDF."""
    urls = [u for u in (doc.get("urls") or []) if u]
    if not urls:
        return Resultado(doc["id"], "sem_url")

    erro_de_rede: dict[str, Any] | None = None

    for pagina_url in urls[:2]:
        if not cortesia.permitido(pagina_url):
            return Resultado(doc["id"], "robots", detalhe={"url": pagina_url})
        cortesia.espera_vez(pagina_url)
        try:
            resp = sessao.get(pagina_url, timeout=TIMEOUT, allow_redirects=True)
            resp.raise_for_status()
        except requests.RequestException as exc:
            codigo = getattr(getattr(exc, "response", None), "status_code", None)
            erro_de_rede = {"url": pagina_url, "http": codigo,
                            "erro": f"{type(exc).__name__}: {str(exc)[:150]}"}
            log.debug("pagina %s: %s", pagina_url, exc)
            continue

        cand = resolvers.melhor(resp.text, resp.url)
        if cand is None:
            if resolvers.parece_spa(resp.text):
                return Resultado(doc["id"], "spa_sem_html",
                                 detalhe={"url": resp.url})
            erro_de_rede = None
            continue

        if not cortesia.permitido(cand.url):
            return Resultado(doc["id"], "robots", detalhe={"url": cand.url})
        cortesia.espera_vez(cand.url)
        try:
            pdf = _baixa(sessao, cand.url, tamanho_max)
        except (requests.RequestException, ValueError) as exc:
            return Resultado(doc["id"], "download_falhou",
                             detalhe={"url": cand.url, "erro": str(exc)[:200]})

        try:
            texto, n_paginas = _extrai_texto(pdf)
        except Exception as exc:
            return Resultado(doc["id"], "pdf_ilegivel",
                             detalhe={"url": cand.url, "erro": str(exc)[:200]})

        detalhe = {
            "url_pdf": cand.url,
            "url_origem": resp.url,
            "origem_link": cand.origem,
            "sha256_pdf": hashlib.sha256(pdf).hexdigest(),
            "bytes_pdf": len(pdf),
            "n_paginas": n_paginas,
            "n_caracteres": len(texto),
        }
        if len(texto) < MIN_CARACTERES:
            return Resultado(doc["id"], "sem_camada_de_texto", detalhe=detalhe)
        return Resultado(doc["id"], "ok", texto=texto, detalhe=detalhe)

    if erro_de_rede is not None:
        return Resultado(doc["id"], "pagina_falhou", detalhe=erro_de_rede)
    return Resultado(doc["id"], "sem_link")


def _host(doc: dict[str, Any]) -> str:
    for u in (doc.get("urls") or []):
        if u and (h := urlparse(u).netloc):
            return h
    return ""


def intercala(docs: list[dict], por_host: int) -> list[dict]:
    """Alterna entre hosts, no máximo ``por_host`` de cada."""
    filas: dict[str, deque] = defaultdict(deque)
    for d in docs:
        if h := _host(d):
            filas[h].append(d)

    usados: dict[str, int] = defaultdict(int)
    fora: list[dict] = []
    while filas:
        for h in list(filas):
            if usados[h] >= por_host:
                del filas[h]
                continue
            fora.append(filas[h].popleft())
            usados[h] += 1
            if not filas[h]:
                del filas[h]
    return fora


def _candidatos(entrada: Path, feitos: set[str]) -> list[dict]:
    import pyarrow.parquet as pq

    arquivo = entrada / "documents_clean.parquet"
    if not arquivo.exists():
        arquivo = entrada / "documents.parquet"
    tabela = pq.read_table(arquivo, columns=["id", "urls"])
    return [d for d in tabela.to_pylist()
            if d["id"] not in feitos and (d.get("urls") or [])]


def _grava(res: Resultado) -> Path:
    shard = paths.RAW_FULLTEXT / f"shard={hash(res.doc_id) % 100:02d}"
    shard.mkdir(parents=True, exist_ok=True)
    destino = shard / f"{res.doc_id}.json.gz"
    tmp = destino.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        json.dump({"id": res.doc_id, "texto": res.texto, **res.detalhe},
                  fh, ensure_ascii=False)
    tmp.replace(destino)
    return destino


def executa(
    quantidade: int,
    *,
    entrada: Path = paths.PROCESSED,
    por_host: int = POR_HOST,
    espera: float = ESPERA_HOST,
    tamanho_max_mb: int = TAMANHO_MAX_MB,
) -> dict[str, Any]:
    paths.ensure_dirs()
    ckpt = Checkpoint(paths.CHECKPOINT_DB)
    feitos = ckpt.done_keys("fulltext", definitivos=DEFINITIVOS)

    docs = _candidatos(entrada, feitos)
    fila = intercala(docs, por_host)[:quantidade]
    log.info("texto integral: %d documentos elegiveis, %d ja feitos, %d nesta execucao "
             "(%d hosts)", len(docs), len(feitos), len(fila),
             len({_host(d) for d in fila}))

    sessao = requests.Session()
    sessao.headers.update({"User-Agent": USER_AGENT,
                           "Accept": "text/html,application/pdf,*/*"})
    cortesia = Cortesia(espera)
    tamanho_max = tamanho_max_mb * 1_000_000

    contagem: dict[str, int] = defaultdict(int)
    caracteres = paginas = 0
    t0 = time.time()

    for i, doc in enumerate(fila, 1):
        res = processa(doc, sessao, cortesia, tamanho_max=tamanho_max)
        contagem[res.estado] += 1
        if res.estado == "ok":
            _grava(res)
            caracteres += res.detalhe["n_caracteres"]
            paginas += res.detalhe["n_paginas"]
        ckpt.mark("fulltext", res.doc_id, res.estado, **res.detalhe)
        log.info("[%d/%d] %-20s %s", i, len(fila), res.estado, doc["id"])

    segundos = time.time() - t0
    st = {
        "descricao": "Texto integral extraido dos repositorios; o PDF e descartado "
                     "apos a extracao, ficando sha256, tamanho e URL de origem.",
        "tentados": len(fila),
        "obtidos": contagem.get("ok", 0),
        "estados": dict(contagem),
        "n_paginas": paginas,
        "n_caracteres": caracteres,
        "segundos": round(segundos, 1),
        "kpis": {
            "Tentados": len(fila),
            "Com texto": contagem.get("ok", 0),
            "Taxa": f"{contagem.get('ok', 0) / max(len(fila), 1) * 100:.1f}%",
        },
    }
    lineage.write_stats(paths.RAW_FULLTEXT, st)
    return st


def _pergunta_quantidade() -> int:
    """Pergunta quantos documentos baixar, quando não veio por argumento."""
    while True:
        try:
            resposta = input("Quantos documentos baixar? [10] ").strip()
        except EOFError:
            return 10
        if not resposta:
            return 10
        if resposta.isdigit() and int(resposta) > 0:
            return int(resposta)
        print("  Informe um numero inteiro positivo (ou Enter para 10).")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Baixa PDFs dos repositorios, extrai o texto e descarta o arquivo.")
    ap.add_argument("--quantidade", type=int, default=None,
                    help="quantos documentos baixar nesta execucao; "
                         "se omitido, pergunta")
    ap.add_argument("--por-host", type=int, default=POR_HOST,
                    help=f"maximo de documentos por repositorio (padrao {POR_HOST})")
    ap.add_argument("--espera", type=float, default=ESPERA_HOST,
                    help=f"segundos entre requisicoes ao mesmo host (padrao {ESPERA_HOST})")
    ap.add_argument("--tamanho-max", type=int, default=TAMANHO_MAX_MB,
                    help=f"teto de download em MB (padrao {TAMANHO_MAX_MB})")
    ap.add_argument("--entrada", type=Path, default=paths.PROCESSED)
    args = ap.parse_args(argv)

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    quantidade = args.quantidade if args.quantidade is not None else _pergunta_quantidade()
    st = executa(quantidade, entrada=args.entrada, por_host=args.por_host,
                 espera=args.espera, tamanho_max_mb=args.tamanho_max)

    print(f"\ntentados {st['tentados']} | com texto {st['obtidos']} "
          f"({st['kpis']['Taxa']}) | {st['segundos']}s")
    for estado, n in sorted(st["estados"].items(), key=lambda kv: -kv[1]):
        print(f"  {estado:22} {n:>5}")
    if st["obtidos"]:
        print(f"\n{st['n_paginas']:,} paginas, {st['n_caracteres']:,} caracteres"
              .replace(",", "."))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
