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
from pathlib import Path
from typing import Any, Iterable

log = logging.getLogger(__name__)

ARQUIVO_CHAVE = "chave.txt"
ARQUIVO_VAULT = "vault.json"

PADROES: list[tuple[str, re.Pattern]] = [
    ("email", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    ("lattes", re.compile(r"(?:https?://)?lattes\.cnpq\.br/\d+", re.I)),
    ("orcid", re.compile(r"(?:https?://)?orcid\.org/[\dX-]{15,25}", re.I)),
    ("cpf", re.compile(r"\b\d{3}\.\d{3}\.\d{3}-\d{2}\b")),
    ("cnpj", re.compile(r"\b\d{2}\.\d{3}\.\d{3}/\d{4}-\d{2}\b")),
    ("telefone", re.compile(r"\(?\b\d{2}\)?[\s.-]?9?\d{4}[\s.-]?\d{4}\b")),
    ("cep", re.compile(r"\b\d{5}-\d{3}\b")),
]

MIN_NOME_TEXTO = 8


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
        log.warning("chave de pseudonimizacao gerada em %s — nao versione este arquivo",
                    arquivo)
        return chave.encode()


    def rotulo(self, tipo: str, valor: str) -> str:
        """``[ORIENTADOR_2b9c]`` — estável para o mesmo valor e a mesma chave."""
        canon = self._canoniza(valor)
        cache = f"{tipo}\x00{canon}"
        if (pronto := self._mapa.get(cache)) is not None:
            return pronto
        digest = hmac.new(self.chave, canon.encode("utf-8"), hashlib.sha256).hexdigest()
        rotulo = f"[{tipo.upper()}_{digest[:4]}]"
        self._mapa[cache] = rotulo
        return rotulo

    @staticmethod
    def _canoniza(valor: str) -> str:
        """Sem acento e em minúscula, para que grafias variantes colidam."""
        t = unicodedata.normalize("NFKD", valor.strip().lower())
        return " ".join("".join(c for c in t if not unicodedata.combining(c)).split())


    def _variantes(self, nome: str) -> list[str]:
        """Formas em que um nome pode aparecer no texto."""
        nome = nome.strip()
        if len(nome) < MIN_NOME_TEXTO:
            return []
        formas = {nome}
        if "," in nome:
            sobrenome, _, resto = nome.partition(",")
            if (invertido := f"{resto.strip()} {sobrenome.strip()}".strip()):
                formas.add(invertido)
        else:
            partes = nome.split()
            if len(partes) >= 2:
                formas.add(f"{partes[-1]}, {' '.join(partes[:-1])}")
        return [f for f in formas if len(f) >= MIN_NOME_TEXTO]

    def limpa_texto(self, texto: str | None, nomes: dict[str, str]) -> tuple[str | None, Counter]:
        """Substitui PII num texto livre."""
        if not texto:
            return texto, Counter()
        achados: Counter = Counter()

        for tipo, padrao in PADROES:
            def troca(m, tipo=tipo, achados=achados):
                achados[tipo] += 1
                return self.rotulo(tipo, m.group(0))
            texto = padrao.sub(troca, texto)

        for nome, tipo in nomes.items():
            for variante in self._variantes(nome):
                padrao = re.compile(rf"\b{re.escape(variante)}\b", re.I)
                if padrao.search(texto):
                    texto = padrao.sub(self.rotulo(tipo, nome), texto)
                    achados[f"nome_{tipo}"] += 1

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


    def salva_vault(self) -> Path:
        """Grava o mapa reverso **fora** da camada Curated."""
        destino = self.dir_pii / ARQUIVO_VAULT
        mapa = {}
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
