from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import logging
import sys
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import requests

import threading
import zlib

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
        self._trava = threading.Lock()
        self._por_host: dict[str, threading.Lock] = {}

    def espera_vez(self, url: str) -> None:
        # Trava por host: redirecionadores como hdl.handle.net fazem lanes
        # diferentes tocarem o mesmo repositorio de destino, e o espacamento
        # precisa valer entre elas tambem.
        host = urlparse(url).netloc
        with self._trava:
            cadeado = self._por_host.setdefault(host, threading.Lock())
        with cadeado:
            agora = time.monotonic()
            falta = self.espera - (agora - self._ultimo.get(host, 0.0))
            if falta > 0:
                time.sleep(falta)
            self._ultimo[host] = time.monotonic()

    def marca(self, url: str) -> None:
        """Carimba o relogio do host desta URL, util apos redirects e downloads."""
        host = urlparse(url).netloc
        with self._trava:
            cadeado = self._por_host.setdefault(host, threading.Lock())
        with cadeado:
            self._ultimo[host] = time.monotonic()

    def permitido(self, url: str) -> bool:
        """``robots.txt`` do host permite buscar esta URL?"""
        p = urlparse(url)
        host = f"{p.scheme}://{p.netloc}"
        with self._trava:
            if host in self._robots:
                rp = self._robots[host]
                return True if rp is None else rp.can_fetch(USER_AGENT, url)
        # O GET do robots.txt tambem e uma requisicao ao host: espaca e carimba.
        self.espera_vez(host + "/robots.txt")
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
        self.marca(host + "/robots.txt")
        with self._trava:
            # Se outra lane chegou antes, o resultado dela vence: um timeout
            # tardio nao sobrescreve um robots ja parseado.
            rp = self._robots.setdefault(host, rp)
        log.debug("robots.txt de %s: %s", host, "lido" if rp else "ausente")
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
            cortesia.marca(resp.url)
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
            cortesia.marca(cand.url)
            return Resultado(doc["id"], "download_falhou",
                             detalhe={"url": cand.url, "erro": str(exc)[:200]})

        cortesia.marca(cand.url)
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


def _faixa(doc: dict[str, Any]) -> str:
    """Fila serial do documento: o host, ou o prefixo do handle, que aponta para um repositorio."""
    for u in (doc.get("urls") or []):
        if u and (p := urlparse(u)).netloc:
            if p.netloc == "hdl.handle.net":
                return f"{p.netloc}/{p.path.strip('/').split('/')[0]}"
            return p.netloc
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
    shard = paths.RAW_FULLTEXT / f"shard={zlib.crc32(res.doc_id.encode()) % 100:02d}"
    shard.mkdir(parents=True, exist_ok=True)
    destino = shard / f"{res.doc_id}.json.gz"
    tmp = destino.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        json.dump({"id": res.doc_id, "texto": res.texto, **res.detalhe},
                  fh, ensure_ascii=False)
    tmp.replace(destino)
    return destino


def _ids_tema_estrito(exige_resumo: bool = True) -> set[str]:
    """Ids com economia no assunto e, com ``exige_resumo``, tambem no resumo."""
    import re
    import unicodedata

    import pyarrow.parquet as pq

    def norm(v):
        if isinstance(v, list):
            v = " ".join(str(x) for x in v if x)
        s = unicodedata.normalize("NFKD", str(v or "").lower())
        return "".join(c for c in s if not unicodedata.combining(c))

    tabela = pq.read_table(paths.STAGING / "documents.parquet",
                           columns=["id", "assuntos", "resumo", "resumos"]).to_pylist()
    return {d["id"] for d in tabela
            if re.search(r"econom", norm(d["assuntos"]))
            and (not exige_resumo
                 or re.search(r"econom", norm(d["resumo"]) + " " + norm(d["resumos"])))}


def _ids_prioritarios() -> set[str]:
    """Ids com economia no assunto ou no titulo, o nucleo do tema."""
    import re
    import unicodedata

    import pyarrow.parquet as pq

    def norm(v):
        if isinstance(v, list):
            v = " ".join(str(x) for x in v if x)
        s = unicodedata.normalize("NFKD", str(v or "").lower())
        return "".join(c for c in s if not unicodedata.combining(c))

    tabela = pq.read_table(paths.STAGING / "documents.parquet",
                           columns=["id", "assuntos", "titulo"]).to_pylist()
    return {d["id"] for d in tabela
            if re.search(r"econom", norm(d["assuntos"]) + " " + norm(d["titulo"]))}


def executa(
    quantidade: int,
    *,
    entrada: Path = paths.PROCESSED,
    por_host: int = POR_HOST,
    espera: float = ESPERA_HOST,
    tamanho_max_mb: int = TAMANHO_MAX_MB,
    paralelo: int = 1,
    prioridade_tema: bool = False,
    tema_estrito: bool = False,
    tema_assunto: bool = False,
) -> dict[str, Any]:
    paths.ensure_dirs()
    ckpt = Checkpoint(paths.CHECKPOINT_DB)
    feitos = ckpt.done_keys("fulltext", definitivos=DEFINITIVOS)

    docs = _candidatos(entrada, feitos)
    if tema_estrito or tema_assunto:
        alvo = _ids_tema_estrito(exige_resumo=not tema_assunto)
        docs = [d for d in docs if d["id"] in alvo]
        log.info("tema: %d documentos pendentes com economia no assunto%s",
                 len(docs), "" if tema_assunto else " e no resumo")
    if prioridade_tema:
        prio = _ids_prioritarios()
        docs.sort(key=lambda d: d["id"] not in prio)
        log.info("prioridade tematica: %d dos %d elegiveis tem economia no "
                 "assunto ou titulo", sum(1 for d in docs if d["id"] in prio), len(docs))
    fila = intercala(docs, por_host)[:quantidade]
    log.info("texto integral: %d documentos elegiveis, %d ja feitos, %d nesta execucao "
             "(%d hosts, paralelo=%d)", len(docs), len(feitos), len(fila),
             len({_host(d) for d in fila}), paralelo)

    local = threading.local()

    def sessao_do_worker() -> requests.Session:
        s = getattr(local, "sessao", None)
        if s is None:
            s = requests.Session()
            s.headers.update({"User-Agent": USER_AGENT,
                              "Accept": "text/html,application/pdf,*/*"})
            local.sessao = s
        return s

    cortesia = Cortesia(espera)
    tamanho_max = tamanho_max_mb * 1_000_000

    contagem: dict[str, int] = defaultdict(int)
    caracteres = paginas = feitos_agora = 0
    trava = threading.Lock()
    t0 = time.time()

    def um_doc(doc: dict) -> Resultado:
        return processa(doc, sessao_do_worker(), cortesia, tamanho_max=tamanho_max)

    def registra(doc: dict, res: Resultado) -> None:
        nonlocal caracteres, paginas, feitos_agora
        if res.estado == "ok":
            _grava(res)
        ckpt.mark("fulltext", res.doc_id, res.estado, **res.detalhe)
        with trava:
            contagem[res.estado] += 1
            feitos_agora += 1
            n = feitos_agora
            if res.estado == "ok":
                caracteres += res.detalhe["n_caracteres"]
                paginas += res.detalhe["n_paginas"]
        if n % 25 == 0 or paralelo == 1:
            ritmo = n / max(time.time() - t0, 1) * 60
            log.info("[%d/%d] %-20s %s | %.0f docs/min",
                     n, len(fila), res.estado, doc["id"], ritmo)

    def toca(doc: dict) -> None:
        try:
            registra(doc, um_doc(doc))
        except Exception as exc:
            log.error("doc %s: erro interno %s: %s", doc["id"],
                      type(exc).__name__, str(exc)[:150])

    if paralelo <= 1:
        for doc in fila:
            toca(doc)
    else:
        # Cada host e processado por um unico worker, em serie, o que preserva
        # a cortesia por host mesmo com dezenas de hosts andando ao mesmo tempo.
        por_host_fila: dict[str, list] = defaultdict(list)
        for d in fila:
            por_host_fila[_faixa(d)].append(d)

        def processa_host(docs_do_host: list) -> None:
            for d in docs_do_host:
                toca(d)

        hosts_ordenados = sorted(por_host_fila.values(), key=len, reverse=True)
        with ThreadPoolExecutor(max_workers=paralelo) as pool:
            list(pool.map(processa_host, hosts_ordenados))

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
    ap.add_argument("--paralelo", type=int, default=1,
                    help="hosts atendidos ao mesmo tempo; cada host continua serial")
    ap.add_argument("--prioridade-tema", action="store_true",
                    help="coleta primeiro quem tem economia no assunto ou titulo")
    ap.add_argument("--tema-estrito", action="store_true",
                    help="coleta apenas quem tem economia no assunto E no resumo")
    ap.add_argument("--tema-assunto", action="store_true",
                    help="coleta quem tem economia no assunto, com ou sem no resumo")
    ap.add_argument("--entrada", type=Path, default=paths.PROCESSED)
    args = ap.parse_args(argv)

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    quantidade = args.quantidade if args.quantidade is not None else _pergunta_quantidade()
    st = executa(quantidade, entrada=args.entrada, por_host=args.por_host,
                 espera=args.espera, tamanho_max_mb=args.tamanho_max,
                 paralelo=args.paralelo, prioridade_tema=args.prioridade_tema,
                 tema_estrito=args.tema_estrito, tema_assunto=args.tema_assunto)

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
