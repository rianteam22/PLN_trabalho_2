from __future__ import annotations

import logging
import re
import warnings
from dataclasses import dataclass
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

log = logging.getLogger(__name__)

_RUIDO = re.compile(
    r"(ficha[-_ ]?catalografica|termo|autorizacao|licenc|capa|errata|anexo|"
    r"ata[-_ ]?de[-_ ]?defesa|folha[-_ ]?de[-_ ]?aprovacao|cover|license)",
    re.IGNORECASE,
)

_PDF_HREF = re.compile(r"\.pdf($|\?)", re.IGNORECASE)
_BITSTREAM = re.compile(r"/bitstreams?/", re.IGNORECASE)


@dataclass(frozen=True)
class Candidato:
    """Um link de PDF, com a evidência que o sustenta."""

    url: str
    origem: str
    confianca: int

    @property
    def suspeito(self) -> bool:
        return bool(_RUIDO.search(self.url))


def _absoluta(base: str, href: str) -> str | None:
    if not href:
        return None
    url = urljoin(base, href.strip())
    return url if urlparse(url).scheme in ("http", "https") else None


def candidatos(html: str, url_final: str) -> list[Candidato]:
    """Extrai links de PDF de uma página de item, em ordem de confiança."""
    sopa = BeautifulSoup(html, "lxml")
    fora: list[Candidato] = []
    vistos: set[str] = set()

    def junta(href: str | None, origem: str, confianca: int) -> None:
        url = _absoluta(url_final, href or "")
        if url and url not in vistos:
            vistos.add(url)
            fora.append(Candidato(url, origem, confianca))

    for meta in sopa.find_all("meta", attrs={"name": "citation_pdf_url"}):
        junta(meta.get("content"), "citation_pdf_url", 3)

    for a in sopa.find_all("a", href=True):
        href = a["href"]
        if _BITSTREAM.search(href):
            junta(href, "bitstream", 2)
        elif _PDF_HREF.search(href):
            junta(href, "href_pdf", 1)

    fora.sort(key=lambda c: (-c.confianca, c.suspeito))
    return fora


def melhor(html: str, url_final: str) -> Candidato | None:
    """O candidato mais provável, ou ``None`` se a página não oferece nenhum."""
    todos = candidatos(html, url_final)
    return todos[0] if todos else None


_SCRIPT = re.compile(r"<script\b", re.IGNORECASE)
_MARCADOR_ARQUIVO = re.compile(r"(bitstreams?/|\.pdf|citation_pdf_url)", re.IGNORECASE)


def parece_spa(html: str) -> bool:
    """A página foi montada no cliente, e o HTML que recebemos é casca?"""
    baixo = html.lower()
    if "<ds-app" in baixo or "ng-version" in baixo:
        return True
    return len(_SCRIPT.findall(html)) >= 3 and not _MARCADOR_ARQUIVO.search(html)
