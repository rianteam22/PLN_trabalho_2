from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import unicodedata
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

log = logging.getLogger(__name__)

ARQUIVO_CHAVE = "chave.txt"
ARQUIVO_VAULT = "vault.json"
DIGITOS_ROTULO = 10

PADROES: list[tuple[str, re.Pattern]] = [
    ("email", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    ("lattes", re.compile(r"(?:https?://)?lattes\.cnpq\.br/\d+", re.I)),
    ("orcid", re.compile(r"(?:https?://)?orcid\.org/[\dX-]{15,25}", re.I)),
    ("cpf", re.compile(r"\b\d{3}\.\d{3}\.\d{3}-\d{2}\b")),
    ("cnpj", re.compile(r"\b\d{2}\.\d{3}\.\d{3}/\d{4}-\d{2}\b")),
    # Exige DDD entre parenteses, rotulo de telefone ou celular 9XXXX-XXXX:
    # sequencias soltas de digitos em tabelas nao sao telefone.
    ("telefone", re.compile(
        r"(?:\+55\s?)?\(\d{2}\)\s?9?\d{4}[\s-]?\d{4}(?!\d)"
        r"|(?i:\b(?:tel(?:efone)?|fone|fax|cel(?:ular)?)\b\.?:?\s*)"
        r"(?P<v>(?:\+55\s?)?\d{2}[\s.-]?9?\d{4}[\s.-]?\d{4})(?!\d)"
        r"|(?<![\d.,-])\b9\d{4}-\d{4}(?!\d)")),
    ("cep", re.compile(r"\b\d{5}-\d{3}\b")),
]

PISTAS = {"email": "@", "lattes": "lattes", "orcid": "orcid"}

MIN_NOME_TEXTO = 8
PARTICULAS = frozenset({"da", "de", "do", "das", "dos", "e", "del", "di", "van", "von"})
SUFIXOS = frozenset({"neto", "filho", "junior", "sobrinho"})
PAPEIS = frozenset({"orientador", "orientadora", "coorientador", "coorientadora",
                    "examinador", "examinadora", "presidente", "membro", "banca",
                    "titular", "suplente", "externo", "externa", "interno", "interna",
                    "universidade", "departamento", "programa", "faculdade"})

_MAIUSCULA = "A-ZÀ-ÖØ-Þ"
_PALAVRA = rf"(?:[{_MAIUSCULA}][A-Za-zÀ-ÖØ-öø-ÿ'\u2019-]+|[{_MAIUSCULA}]\.)"
_TITULO = r"(?:prof(?:ª|a|essora|essor)?|dr(?:ª|a)?|doutora?)\.?"
TITULADO = re.compile(
    rf"(?<!\w)(?i:{_TITULO})(?:[ \t]+(?i:{_TITULO}))*[ \t]+"
    rf"(?P<nome>{_PALAVRA}(?:[ \t]+(?:(?i:d[aeo]s?)[ \t]+)?{_PALAVRA}){{1,6}})")


def _tabela_dobra() -> dict[int, int]:
    """Minuscula e sem acento, caractere por caractere, sem mudar posicoes."""
    tabela = {c: c + 32 for c in range(ord("A"), ord("Z") + 1)}
    for c in range(0xC0, 0x250):
        base = unicodedata.normalize("NFKD", chr(c))[0].lower()
        if len(base) == 1 and base != chr(c):
            tabela[c] = ord(base)
    return tabela


_DOBRA = _tabela_dobra()


def _dobra(s: str) -> str:
    return s.translate(_DOBRA)


def _partes(nome: str) -> tuple[list[str], list[str]]:
    """(prenomes, sobrenomes) dobrados, de 'Sobrenome, Prenome' ou da ordem direta."""
    nome = _dobra(" ".join(nome.split()))
    if "," in nome:
        sob, _, dado = nome.partition(",")
        return dado.split(), sob.split()
    t = nome.split()
    k = 2 if len(t) >= 3 and t[-1] in SUFIXOS else 1
    return t[:-k], t[-k:]


@lru_cache(maxsize=200_000)
def _padroes_nome(nome: str) -> tuple[re.Pattern, ...]:
    """Formas do nome no texto dobrado: direta, invertida, com iniciais e abreviada."""
    dado, sob = _partes(nome)
    if not dado or not sob:
        return ()
    e, s = re.escape, r"\s+"
    formas = [s.join(e(t) for t in dado + sob),
              s.join(e(t) for t in sob) + r",\s*" + e(dado[0])
              + "".join(rf"(?:\s+{e(t)})?" for t in dado[1:])]
    if len(dado[0]) > 1:
        formas.append(s.join(e(t) for t in sob) + r",\s*" + e(dado[0][0]) + r"\."
                      + "".join(rf"(?:\s*{e(t[0])}\.)?" for t in dado[1:]
                                if t not in PARTICULAS))
    ultimo = sob[-2] if sob[-1] in SUFIXOS and len(sob) >= 2 else sob[-1]
    if len(dado[0]) >= 3 and len(ultimo) >= 3:
        cauda = rf"(?:\s+{e(sob[-1])})?" if ultimo != sob[-1] else ""
        formas.append(e(dado[0]) + r"(?:\s+[\w.'\u2019-]+){0,4}?\s+" + e(ultimo) + cauda)
    return tuple(re.compile(rf"{f}(?!\w)") for f in formas)


def _parece_nome(trecho: str, estrito: bool) -> bool:
    """O nome completo exato so precisa comecar em maiuscula; as formas flexiveis, toda palavra."""
    tokens = trecho.split()
    if not estrito:
        return tokens[0][0].isupper()
    return all(t[0].isupper() or _dobra(t).strip(".,") in PARTICULAS for t in tokens)


def nomes_titulados(texto: str) -> list[str]:
    """Nomes precedidos de Prof., Dr. e afins (banca, citacoes), sem o cargo que os segue."""
    vistos: dict[str, str] = {}
    for m in TITULADO.finditer(texto):
        tokens = m.group("nome").split()
        for k, tok in enumerate(tokens):
            if _dobra(tok).strip(".,") in PAPEIS:
                tokens = tokens[:k]
                break
        while tokens and _dobra(tokens[-1]) in PARTICULAS:
            tokens.pop()
        if sum(1 for t in tokens if len(t.rstrip(".")) > 1) >= 2:
            nome = " ".join(tokens)
            vistos.setdefault(_dobra(nome), nome)
    return list(vistos.values())


class Anonimizador:
    """Pseudonimizador consistente entre registros e entre execuções."""

    def __init__(self, dir_pii: Path, chave: bytes | None = None) -> None:
        self.dir_pii = Path(dir_pii)
        self.dir_pii.mkdir(parents=True, exist_ok=True)
        self.chave = chave or self._carrega_chave()
        self._mapa: dict[str, str] = {}
        self.contagem: Counter = Counter()


    def _carrega_chave(self) -> bytes:
        """Chave do ambiente, ou uma gerada e guardada fora da Curated."""
        if (env := os.environ.get("PLN_PII_KEY")):
            return env.encode()
        arquivo = self.dir_pii / ARQUIVO_CHAVE
        if arquivo.exists():
            return arquivo.read_text(encoding="utf-8").strip().encode()
        chave = secrets.token_hex(32)
        arquivo.write_text(chave, encoding="utf-8")
        log.warning("chave de pseudonimizacao gerada em %s; nao versione este arquivo",
                    arquivo)
        return chave.encode()


    def rotulo(self, tipo: str, valor: str) -> str:
        """``[ORIENTADOR_2b9c41f0a7]``: estável para o mesmo valor e a mesma chave."""
        canon = self._canoniza(valor)
        cache = f"{tipo}\x00{canon}"
        if (pronto := self._mapa.get(cache)) is not None:
            return pronto
        digest = hmac.new(self.chave, canon.encode("utf-8"), hashlib.sha256).hexdigest()
        rotulo = f"[{tipo.upper()}_{digest[:DIGITOS_ROTULO]}]"
        self._mapa[cache] = rotulo
        return rotulo

    @staticmethod
    def _canoniza(valor: str) -> str:
        """Sem acento e em minúscula, para que grafias variantes colidam."""
        t = unicodedata.normalize("NFKD", valor.strip().lower())
        return " ".join("".join(c for c in t if not unicodedata.combining(c)).split())


    def _troca_padrao(self, m: re.Match, tipo: str, achados: Counter) -> str:
        achados[tipo] += 1
        if m.groupdict().get("v"):
            return m.group(0)[:m.start("v") - m.start()] + self.rotulo(tipo, m.group("v"))
        return self.rotulo(tipo, m.group(0))

    def limpa_texto(self, texto: str | None, nomes: dict[str, str],
                    titulados: bool = False) -> tuple[str | None, Counter]:
        """Substitui PII num texto livre; com ``titulados``, também nomes após Prof./Dr."""
        if not texto:
            return texto, Counter()
        texto = unicodedata.normalize("NFC", texto)
        achados: Counter = Counter()

        baixo = texto.lower()
        for tipo, padrao in PADROES:
            if (pista := PISTAS.get(tipo)) and pista not in baixo:
                continue
            texto = padrao.sub(lambda m, tipo=tipo: self._troca_padrao(m, tipo, achados),
                               texto)

        candidatos = [(n, t) for n, t in nomes.items() if len(n.strip()) >= MIN_NOME_TEXTO]
        if titulados:
            conhecidos = {_dobra(" ".join(n.split())) for n, _ in candidatos}
            for n in nomes_titulados(texto):
                if _dobra(n) not in conhecidos:
                    candidatos.append((n, "PESSOA"))

        dobrado = texto.translate(_DOBRA)
        ocupado = bytearray(len(texto))
        trechos: list[tuple[int, int, str]] = []
        for nome, tipo in candidatos:
            rot = None
            for k, padrao in enumerate(_padroes_nome(nome)):
                for m in padrao.finditer(dobrado):
                    i, f = m.span()
                    if (i and (dobrado[i - 1].isalnum() or dobrado[i - 1] == "_")
                            or any(ocupado[i:f]) or not _parece_nome(texto[i:f], k > 0)):
                        continue
                    if rot is None:
                        rot = self.rotulo(tipo, nome)
                        achados[f"nome_{tipo}"] += 1
                    ocupado[i:f] = b"\x01" * (f - i)
                    trechos.append((i, f, rot))

        if trechos:
            partes, pos = [], 0
            for i, f, rot in sorted(trechos):
                partes += [texto[pos:i], rot]
                pos = f
            partes.append(texto[pos:])
            texto = "".join(partes)

        self.contagem.update(achados)
        return texto, achados


    def anonimiza(self, reg: dict[str, Any]) -> dict[str, Any]:
        """Anonimiza campos estruturados e texto livre de um registro."""
        nomes: dict[str, str] = {}
        if reg.get("autor"):
            nomes[reg["autor"]] = "autor"
        for o in reg.get("orientadores") or []:
            nomes.setdefault(o, "orientador")

        if reg.get("autor"):
            reg["autor"] = self.rotulo("autor", reg["autor"])
            self.contagem["autor"] += 1
        reg["orientadores"] = [self.rotulo("orientador", o)
                               for o in reg.get("orientadores") or []]
        self.contagem["orientador"] += len(reg["orientadores"])

        for campo, tipo in (("lattes_ids", "lattes"), ("orcid_ids", "orcid")):
            if reg.get(campo):
                reg[campo] = [self.rotulo(tipo, v) for v in reg[campo]]
                self.contagem[tipo] += len(reg[campo])

        if reg.get("email_repositorio"):
            reg["email_repositorio"] = self.rotulo("email", reg["email_repositorio"])
            self.contagem["email"] += 1

        for campo in ("resumo", "resumo_en", "titulo", "titulo_en"):
            reg[campo], _ = self.limpa_texto(reg.get(campo), nomes)

        return reg


    def salva_vault(self, recomeca: bool = False) -> Path:
        """Grava o mapa reverso **fora** da camada Curated, acumulando o de outras etapas."""
        destino = self.dir_pii / ARQUIVO_VAULT
        mapa: dict[str, dict[str, str]] = {}
        if destino.exists() and not recomeca:
            try:
                mapa = json.loads(destino.read_text(encoding="utf-8")).get("mapa", {})
            except (OSError, ValueError):
                log.warning("vault ilegivel em %s; sera recriado", destino)
        for cache, rotulo in self._mapa.items():
            tipo, _, valor = cache.partition("\x00")
            mapa[rotulo] = {"tipo": tipo, "valor": valor}
        destino.write_text(json.dumps(
            {"aviso": "DADO PESSOAL. Nao versionar, nao publicar, nao copiar para curated/.",
             "n_entidades": len(mapa), "mapa": mapa},
            ensure_ascii=False, indent=1), encoding="utf-8")
        return destino

    def estatisticas(self) -> dict[str, Any]:
        return {
            "entidades_distintas": len(self._mapa),
            "ocorrencias": dict(self.contagem),
            "total_ocorrencias": sum(self.contagem.values()),
        }


def auditoria_residual(registros: Iterable[dict], amostra: int = 400) -> dict[str, Any]:
    """Procura PII que sobrou, numa amostra da saída."""
    achados: Counter = Counter()
    exemplos: list[str] = []
    n = 0
    for reg in registros:
        if n >= amostra:
            break
        n += 1
        for campo in ("resumo", "titulo", "autor"):
            texto = reg.get(campo) or ""
            for tipo, padrao in PADROES:
                for m in padrao.finditer(texto):
                    achados[tipo] += 1
                    if len(exemplos) < 5:
                        exemplos.append(f"{tipo} em {reg['id']}: {m.group(0)[:40]}")
    return {"amostrados": n, "residual": dict(achados),
            "total_residual": sum(achados.values()), "exemplos": exemplos}


def auditoria_nomes(texto: str, nomes: Iterable[str]) -> list[str]:
    """Nomes conhecidos ainda legíveis: prenome e último sobrenome a até quatro palavras."""
    dobrado = _dobra(texto)
    restos = []
    for nome in nomes:
        dado, sob = _partes(nome)
        if not dado or not sob or len(dado[0]) < 3:
            continue
        padrao = (rf"(?<!\w){re.escape(dado[0])}(?:\s+[\w.'\u2019-]+){{0,4}}?"
                  rf"\s+{re.escape(sob[-1])}(?!\w)")
        if re.search(padrao, dobrado):
            restos.append(nome)
    return restos
