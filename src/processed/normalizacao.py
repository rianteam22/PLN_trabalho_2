from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Iterable

try:
    from ftfy import fix_encoding as _fix_encoding
except ImportError:
    def _fix_encoding(s: str) -> str:
        return s

MIN_CARACTERES = 200

MAX_CARACTERES = 20_000

MIN_RAZAO_ALFA = 0.60

_CONTROLE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_ZERO_WIDTH = re.compile(r"[​-‏  ﻿­]")
_ESPACOS = re.compile(r"[ \t  - ]+")
_QUEBRAS = re.compile(r"\n{3,}")
_HIFENIZACAO = re.compile(r"([a-zà-ÿ])-\s*\n\s*([a-zà-ÿ])", re.I)

_BOILERPLATE = [
    (re.compile(r"^\s*(resumo|abstract|resumen|résumé)\s*[:.\-–—]\s*", re.I), ""),
    (re.compile(r"Submitted by .{0,120}?on \d{4}-\d{2}-\d{2}.{0,40}", re.I | re.S), ""),
    (re.compile(r"Made available in DSpace on .{0,80}", re.I), ""),
    (re.compile(r"Approved for entry into archive by .{0,120}", re.I | re.S), ""),
    (re.compile(r"^\s*(Dissertação|Tese)\s+\(Mestrado|Doutorado\).{0,120}?\)\s*", re.I), ""),
    (re.compile(r"Coordenação de Aperfeiçoamento de Pessoal.{0,60}", re.I), ""),
    (re.compile(r"\bCAPES\b\s*[-–]\s*Código de Financiamento \d+", re.I), ""),
]

_ALFA = re.compile(r"[^\W\d_]", re.UNICODE)

_TIPOGRAFICOS = str.maketrans({
    "‘": "'", "’": "'", "‚": "'", "‛": "'",
    "“": '"', "”": '"', "„": '"', "‟": '"',
    "′": "'", "″": '"',
})


def normaliza_texto(texto: str | None) -> tuple[str | None, list[str]]:
    """Limpa um texto. Devolve ``(texto, transformações aplicadas)``."""
    if not texto:
        return None, []
    original = texto
    aplicadas: list[str] = []

    if _CONTROLE.search(texto):
        texto = _CONTROLE.sub(" ", texto)
        aplicadas.append("controle_removido")
    if _ZERO_WIDTH.search(texto):
        texto = _ZERO_WIDTH.sub("", texto)
        aplicadas.append("zero_width_removido")

    consertado = _fix_encoding(texto)
    if consertado != texto:
        texto = consertado
        aplicadas.append("mojibake_corrigido")

    sem_curvas = texto.translate(_TIPOGRAFICOS)
    if sem_curvas != texto:
        texto = sem_curvas
        aplicadas.append("aspas_normalizadas")

    nfc = unicodedata.normalize("NFC", texto)
    if nfc != texto:
        texto = nfc
        aplicadas.append("nfc")

    if _HIFENIZACAO.search(texto):
        texto = _HIFENIZACAO.sub(r"\1\2", texto)
        aplicadas.append("hifenizacao_juntada")

    for padrao, troca in _BOILERPLATE:
        novo = padrao.sub(troca, texto)
        if novo != texto:
            texto = novo
            aplicadas.append("boilerplate_removido")

    texto = _ESPACOS.sub(" ", texto)
    texto = _QUEBRAS.sub("\n\n", texto)
    texto = texto.strip()

    if texto != original.strip() and "espacos_colapsados" not in aplicadas:
        if not aplicadas:
            aplicadas.append("espacos_colapsados")
    return (texto or None), aplicadas


MIN_REPETICOES_BOILERPLATE = 5


def detecta_boilerplate(textos: Iterable[str | None],
                        minimo: int = MIN_REPETICOES_BOILERPLATE) -> dict[str, int]:
    """Textos que se repetem tanto que não podem ser resumo de verdade."""
    contagem = Counter(t for t in textos if t)
    return {t: n for t, n in contagem.items() if n >= minimo}


def razao_alfabetica(texto: str) -> float:
    sem_espaco = [c for c in texto if not c.isspace()]
    if not sem_espaco:
        return 0.0
    return sum(1 for c in sem_espaco if _ALFA.match(c)) / len(sem_espaco)


def avalia_qualidade(registro: dict, boilerplate: dict[str, int] | None = None) -> str | None:
    """Motivo da quarentena, ou ``None`` se o registro serve."""
    resumo = registro.get("resumo")
    if not resumo:
        return "sem_resumo"
    if boilerplate and resumo in boilerplate:
        return "resumo_boilerplate"
    n = len(resumo)
    if n < MIN_CARACTERES:
        return "resumo_curto"
    if n > MAX_CARACTERES:
        return "resumo_longo_demais"
    if razao_alfabetica(resumo) < MIN_RAZAO_ALFA:
        return "pouco_texto_alfabetico"
    if not registro.get("titulo"):
        return "sem_titulo"
    if registro.get("idioma") not in ("pt", "en", "es"):
        return "idioma_fora_do_escopo"
    return None


def normaliza(registro: dict) -> tuple[dict, list[str]]:
    """Normaliza os campos textuais de um registro padronizado."""
    aplicadas: list[str] = []
    for campo in ("titulo", "titulo_en", "resumo", "resumo_en"):
        texto, feito = normaliza_texto(registro.get(campo))
        registro[campo] = texto
        aplicadas.extend(feito)

    registro["assuntos"] = [
        t for t in (normaliza_texto(a)[0] for a in registro.get("assuntos") or []) if t
    ]
    registro["n_caracteres"] = len(registro.get("resumo") or "")
    registro["n_palavras"] = len((registro.get("resumo") or "").split())
    return registro, aplicadas
