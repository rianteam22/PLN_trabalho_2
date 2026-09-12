from __future__ import annotations

import math
import pickle
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

K1, B = 1.5, 0.75

_TOKEN = re.compile(r"[^\W\d_]{2,}", re.UNICODE)

STOPWORDS = frozenset("""
a o as os um uma de do da dos das em no na nos nas por para com sem sob sobre
e ou que se ao aos as e mais menos como quando onde qual quais este esta estes
estas esse essa isso aquilo seu sua seus suas foi ser sao entre apos ate
the of and to in that for with this was were are is be by on at as from it its
""".split())


def tokeniza(texto: str) -> list[str]:
    """Minúsculas, sem acento, sem palavra funcional."""
    t = unicodedata.normalize("NFKD", texto.lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    return [p for p in _TOKEN.findall(t) if p not in STOPWORDS]


class BM25:
    def __init__(self) -> None:
        self.ids: list[str] = []
        self.tamanhos: list[int] = []
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.tamanho_medio = 0.0

    def indexa(self, documentos: list[tuple[str, str]]) -> "BM25":
        """``documentos`` é uma lista de ``(id, texto)``."""
        for doc_id, texto in documentos:
            tokens = tokeniza(texto)
            pos = len(self.ids)
            self.ids.append(doc_id)
            self.tamanhos.append(len(tokens))
            for termo, n in Counter(tokens).items():
                self.postings[termo].append((pos, n))
        self.tamanho_medio = (sum(self.tamanhos) / len(self.tamanhos)) if self.tamanhos else 0.0
        return self

    def busca(self, consulta: str, k: int = 10) -> list[tuple[str, float]]:
        tokens = tokeniza(consulta)
        if not tokens or not self.ids:
            return []
        n_docs = len(self.ids)
        notas: dict[int, float] = defaultdict(float)
        for termo in set(tokens):
            postagens = self.postings.get(termo)
            if not postagens:
                continue
            idf = math.log(1 + (n_docs - len(postagens) + 0.5) / (len(postagens) + 0.5))
            for pos, freq in postagens:
                norma = 1 - B + B * self.tamanhos[pos] / (self.tamanho_medio or 1)
                notas[pos] += idf * freq * (K1 + 1) / (freq + K1 * norma)
        melhores = sorted(notas.items(), key=lambda kv: -kv[1])[:k]
        return [(self.ids[pos], round(nota, 4)) for pos, nota in melhores]

    def salva(self, caminho: Path) -> Path:
        caminho.parent.mkdir(parents=True, exist_ok=True)
        with caminho.open("wb") as fh:
            pickle.dump({"ids": self.ids, "tamanhos": self.tamanhos,
                         "postings": dict(self.postings),
                         "tamanho_medio": self.tamanho_medio}, fh, protocol=5)
        return caminho

    @classmethod
    def carrega(cls, caminho: Path) -> "BM25":
        indice = cls()
        with Path(caminho).open("rb") as fh:
            dados = pickle.load(fh)
        indice.ids = dados["ids"]
        indice.tamanhos = dados["tamanhos"]
        indice.postings = defaultdict(list, dados["postings"])
        indice.tamanho_medio = dados["tamanho_medio"]
        return indice
