from __future__ import annotations

import re
from typing import Any

ANO_MIN, ANO_MAX = 1900, 2030

NIVEL = {"masterThesis": "mestrado", "doctoralThesis": "doutorado"}

IDIOMA_ISO = {"por": "pt", "eng": "en", "spa": "es", "fra": "fr", "fre": "fr",
              "ita": "it", "ger": "de", "deu": "de"}

ACESSO = {"openAccess": "aberto", "embargoedAccess": "embargado",
          "restrictedAccess": "restrito", "closedAccess": "fechado"}

_LATTES = re.compile(r"lattes\.cnpq\.br/(\d+)", re.I)
_ORCID = re.compile(r"orcid\.org/([\dX-]+)", re.I)
_SO_URL = re.compile(r"^https?://", re.I)

_PT = frozenset("de da do das dos que para com uma não como por mais sobre entre "
                "foi são pesquisa trabalho estudo resultados objetivo".split())
_EN = frozenset("the of and to in that for with this was were research study "
                "results objective findings paper thesis".split())

_PALAVRA = re.compile(r"[a-zà-ÿ]+", re.I)


def detecta_idioma(texto: str | None) -> str | None:
    """``pt``, ``en`` ou ``None`` quando não há texto suficiente para decidir."""
    if not texto or len(texto) < 60:
        return None
    palavras = [p.lower() for p in _PALAVRA.findall(texto[:1500])]
    if len(palavras) < 20:
        return None
    pt = sum(1 for p in palavras if p in _PT)
    en = sum(1 for p in palavras if p in _EN)
    if pt == en:
        return None
    return "pt" if pt > en else "en"


def _nome_proprio(nome: str) -> str:
    """``CIASCA, Davi Navarro`` -> ``Ciasca, Davi Navarro``."""
    if not nome or nome != nome.upper():
        return nome
    particulas = {"de", "da", "do", "das", "dos", "e", "di", "del", "van", "von"}
    partes = []
    for i, p in enumerate(nome.split()):
        baixo = p.lower()
        partes.append(baixo if (i and baixo.strip(",") in particulas) else baixo.capitalize())
    return " ".join(partes)


def _separa_contribuidores(valores: list[str]) -> dict[str, list[str]]:
    """Reparte ``dc.contributor``, que mistura pessoas, Lattes e ORCID."""
    pessoas, lattes, orcid = [], [], []
    for v in valores:
        if m := _LATTES.search(v):
            lattes.append(m.group(1))
        elif m := _ORCID.search(v):
            orcid.append(m.group(1))
        elif _SO_URL.match(v):
            continue
        else:
            pessoas.append(_nome_proprio(v.strip()))
    return {"orientadores": pessoas, "lattes_ids": lattes, "orcid_ids": orcid}


def _escolhe_por_idioma(textos: list[str], alvo: str) -> str | None:
    for t in textos:
        if detecta_idioma(t) == alvo:
            return t
    return None


def padroniza(linha: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Devolve ``(registro padronizado, problemas encontrados)``."""
    problemas: list[str] = []
    fora: dict[str, Any] = {"id": linha["id"], "oai": linha.get("oai")}

    bruto = (linha.get("data_publicacao") or "").strip()[:4]
    ano = None
    if bruto.isdigit():
        n = int(bruto)
        if ANO_MIN <= n <= ANO_MAX:
            ano = n
        else:
            problemas.append("ano_fora_da_faixa")
    elif bruto:
        problemas.append("ano_nao_numerico")
    else:
        problemas.append("sem_ano")
    fora["ano"] = ano
    fora["ano_bruto"] = bruto or None

    fora["nivel"] = NIVEL.get(linha.get("formato") or "")
    if fora["nivel"] is None:
        problemas.append("formato_desconhecido")

    declarado = IDIOMA_ISO.get((linha.get("idioma") or "").lower())
    observado = detecta_idioma(linha.get("resumo"))
    fora["idioma_declarado"] = declarado
    fora["idioma"] = observado or declarado
    if declarado and observado and declarado != observado:
        problemas.append("idioma_divergente")

    titulos = linha.get("titulos") or []
    resumos = linha.get("resumos") or []
    fora["titulo"] = linha.get("titulo")
    fora["titulo_en"] = _escolhe_por_idioma([t for t in titulos if t != fora["titulo"]], "en")
    fora["resumo"] = linha.get("resumo")
    fora["resumo_en"] = _escolhe_por_idioma([r for r in resumos if r != fora["resumo"]], "en")

    if observado == "en":
        if (pt := _escolhe_por_idioma(resumos, "pt")):
            fora["resumo_en"], fora["resumo"] = fora["resumo"], pt
            fora["idioma"] = "pt"
            problemas.append("resumo_reordenado")

    fora["autor"] = _nome_proprio(linha.get("autor") or "") or None
    fora.update(_separa_contribuidores(linha.get("contribuidores") or []))

    fora["instituicao"] = linha.get("instituicao")
    fora["instituicao_nome"] = linha.get("instituicao_nome")
    fora["acesso"] = ACESSO.get(linha.get("direitos") or "", linha.get("direitos"))
    fora["assuntos"] = [a.strip() for a in (linha.get("assuntos") or []) if a.strip()]
    fora["urls"] = linha.get("urls") or []
    fora["email_repositorio"] = linha.get("email_repositorio")

    return fora, problemas
