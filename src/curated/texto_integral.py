from __future__ import annotations

import json
import logging
import random
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from .. import lineage, paths
from .bm25 import BM25
from .build import PALAVRAS_CHUNK, SOBREPOSICAO, TOKENS_POR_PALAVRA

log = logging.getLogger(__name__)

PALAVRAS_ENTRADA_SFT = 1200
PALAVRAS_ENTRADA_BENCH = 300
CHUNKS_INDEXADOS_POR_DOC = 5
CONSULTAS_BASELINE = 500
FRACAO_VALIDACAO = 0.2
FRACAO_TESTE = 0.1
SEMENTE_SPLIT = 13


def _atribui_splits(ids) -> dict[str, str]:
    ordem = sorted(ids)
    random.Random(SEMENTE_SPLIT).shuffle(ordem)
    n_teste = round(len(ordem) * FRACAO_TESTE)
    n_val = round(len(ordem) * FRACAO_VALIDACAO)
    splits = {}
    for i, d in enumerate(ordem):
        if i < n_teste:
            splits[d] = "teste"
        elif i < n_teste + n_val:
            splits[d] = "validacao"
        else:
            splits[d] = "treino"
    return splits


def _jsonl(caminho: Path, linhas) -> int:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with caminho.open("w", encoding="utf-8") as fh:
        for l in linhas:
            fh.write(json.dumps(l, ensure_ascii=False) + "\n")
            n += 1
    return n


def constroi_pretrain(corpos, docs, splits, destino: Path) -> dict[str, Any]:
    destino.mkdir(parents=True, exist_ok=True)
    saidas = {s: (destino / f"{s}.jsonl").open("w", encoding="utf-8")
              for s in ("treino", "validacao", "teste")}
    contagem = {s: 0 for s in saidas}
    palavras = 0
    for corpo in corpos:
        doc = docs[corpo["id"]]
        linha = {
            "text": (doc.get("titulo") or "") + "\n\n" + corpo["texto"],
            "meta": {
                "id": doc["id"], "ano": doc.get("ano"), "nivel": doc.get("nivel"),
                "idioma": doc.get("idioma"), "instituicao": doc.get("instituicao"),
                "n_paginas": corpo.get("n_paginas"),
                "sha256_pdf": corpo.get("sha256_pdf"),
            },
        }
        s = splits[doc["id"]]
        saidas[s].write(json.dumps(linha, ensure_ascii=False) + "\n")
        contagem[s] += 1
        palavras += corpo["texto"].count(" ") + 1
    for fh in saidas.values():
        fh.close()
    return {"documentos": sum(contagem.values()), "splits": contagem,
            "tokens_estimados": int(palavras * TOKENS_POR_PALAVRA)}


def _sem_titulo(trecho: str, titulo: str | None) -> str:
    """Remove o titulo do proprio documento do texto a indexar.

    A capa e os cabecalhos repetem o titulo, e a consulta do benchmark E o
    titulo: sem esta remocao o recall@1 mede casamento de string com a capa
    (deu 98% na primeira medicao). Vale so para o indice; o corpus de chunks
    fica integro.
    """
    if not titulo or len(titulo) < 12:
        return trecho
    padrao = re.compile(r"\s+".join(re.escape(w) for w in titulo.split()),
                        re.IGNORECASE)
    return padrao.sub(" ", trecho)


def constroi_rag(corpos, docs, destino: Path) -> dict[str, Any]:
    """Chunks do corpo inteiro; indice BM25 sobre os primeiros chunks de cada doc.

    Indexar 1,4 milhao de chunks em Python puro nao cabe em memoria; os
    primeiros chunks concentram introducao e problema de pesquisa, suficientes
    para rotear a consulta ate o documento. O corpus completo de chunks fica
    disponivel para leitura e para indexadores externos.
    """
    destino.mkdir(parents=True, exist_ok=True)
    passo = PALAVRAS_CHUNK - SOBREPOSICAO
    n_chunks = 0
    indexaveis: list[tuple[str, str]] = []
    with (destino / "chunks.jsonl").open("w", encoding="utf-8") as fh:
        for corpo in corpos:
            doc = docs[corpo["id"]]
            palavras = corpo["texto"].split()
            for i, ini in enumerate(range(0, max(len(palavras) - SOBREPOSICAO, 1), passo)):
                trecho = " ".join(palavras[ini:ini + PALAVRAS_CHUNK])
                if len(trecho) < 200:
                    continue
                fh.write(json.dumps({
                    "chunk_id": f"{corpo['id']}#{i}", "doc_id": corpo["id"],
                    "texto": trecho, "titulo": doc.get("titulo"),
                    "ano": doc.get("ano"), "nivel": doc.get("nivel"),
                    "idioma": doc.get("idioma"), "instituicao": doc.get("instituicao"),
                }, ensure_ascii=False) + "\n")
                n_chunks += 1
                if i < CHUNKS_INDEXADOS_POR_DOC:
                    indexaveis.append((f"{corpo['id']}#{i}",
                                       _sem_titulo(trecho, doc.get("titulo"))))

    indice = BM25().indexa(indexaveis)
    indice.salva(destino / "indice_bm25.pkl")
    return {"chunks": n_chunks, "chunks_indexados": len(indexaveis),
            "termos_indexados": len(indice.postings),
            "palavras_por_chunk": PALAVRAS_CHUNK, "sobreposicao": SOBREPOSICAO}


def constroi_sft(corpos, docs, splits, destino: Path) -> dict[str, Any]:
    destino.mkdir(parents=True, exist_ok=True)

    def inicio(texto: str, n: int) -> str:
        return " ".join(texto.split()[:n])

    resumir, chaves, titulos = [], [], []
    for corpo in corpos:
        doc = docs[corpo["id"]]
        cabeca = inicio(corpo["texto"], PALAVRAS_ENTRADA_SFT)
        s = splits[doc["id"]]
        if doc.get("resumo"):
            resumir.append({"split": s, "id": doc["id"],
                            "instruction": "Escreva o resumo desta tese a partir do inicio do texto.",
                            "input": cabeca, "output": doc["resumo"]})
        if doc.get("assuntos"):
            chaves.append({"split": s, "id": doc["id"],
                           "instruction": "Liste as palavras-chave do trabalho a partir do inicio do texto.",
                           "input": cabeca, "output": "; ".join(doc["assuntos"][:8])})
        if doc.get("titulo"):
            titulos.append({"split": s, "id": doc["id"],
                            "instruction": "Proponha um titulo academico para a tese a partir do inicio do texto.",
                            "input": cabeca, "output": doc["titulo"]})
    tarefas = {
        "resumo_do_texto": _jsonl(destino / "resumo_do_texto.jsonl", resumir),
        "palavras_chave_do_texto": _jsonl(destino / "palavras_chave_do_texto.jsonl", chaves),
        "titulo_do_texto": _jsonl(destino / "titulo_do_texto.jsonl", titulos),
    }
    return {"pares": sum(tarefas.values()), "tarefas": tarefas}


def constroi_benchmarks(corpos, docs, splits, destino: Path,
                        indice: Path) -> dict[str, Any]:
    destino.mkdir(parents=True, exist_ok=True)

    niveis = {"mestrado": 0, "doutorado": 0}
    casos_nivel, casos_rec = [], []
    for corpo in corpos:
        doc = docs[corpo["id"]]
        if splits[doc["id"]] != "teste":
            continue
        if doc.get("nivel") in niveis:
            casos_nivel.append({
                "id": doc["id"],
                "input": " ".join(corpo["texto"].split()[:PALAVRAS_ENTRADA_BENCH]),
                "gold": doc["nivel"], "opcoes": ["mestrado", "doutorado"],
            })
            niveis[doc["nivel"]] += 1
        if doc.get("titulo"):
            casos_rec.append({"id": doc["id"], "consulta": doc["titulo"],
                              "gold_doc": doc["id"]})
    _jsonl(destino / "classificacao_nivel.jsonl", casos_nivel)
    _jsonl(destino / "recuperacao.jsonl", casos_rec)

    bm25 = BM25.carrega(indice)
    amostra = random.Random(13).sample(casos_rec, min(CONSULTAS_BASELINE, len(casos_rec)))
    a1 = a10 = mrr = 0.0
    for caso in amostra:
        achados = bm25.busca(caso["consulta"], k=30)
        docs_ordem: list[str] = []
        for chunk_id, _ in achados:
            d = chunk_id.rsplit("#", 1)[0]
            if d not in docs_ordem:
                docs_ordem.append(d)
        docs_ordem = docs_ordem[:10]
        if caso["gold_doc"] in docs_ordem:
            pos = docs_ordem.index(caso["gold_doc"]) + 1
            a10 += 1
            mrr += 1 / pos
            if pos == 1:
                a1 += 1
    n = max(len(amostra), 1)
    maioria = max(niveis, key=niveis.get) if casos_nivel else None
    baseline = {
        "recuperacao_bm25": {"recall@1": round(a1 / n, 3),
                             "recall@10": round(a10 / n, 3),
                             "mrr@10": round(mrr / n, 3), "consultas": len(amostra)},
        "classificacao_nivel_maioria": {
            "acuracia": round(niveis[maioria] / len(casos_nivel), 3) if casos_nivel else None,
            "classe": maioria, "casos": len(casos_nivel)},
    }
    (destino / "baseline.json").write_text(
        json.dumps(baseline, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"casos": len(casos_nivel) + len(casos_rec), "baseline": baseline}


def constroi(base: Path | None = None) -> dict[str, Any]:
    base = base or paths.CURATED
    t0 = time.time()

    # A Curated e derivada do texto integral; produtos anteriores (inclusive os
    # baseados em resumo) sao removidos e reconstruidos, nunca misturados.
    for antigo in ("pretrain", "sft", "rag", "benchmarks",
                   "pretrain_fulltext", "sft_fulltext", "rag_fulltext",
                   "benchmarks_fulltext"):
        shutil.rmtree(base / antigo, ignore_errors=True)

    corpos = pq.read_table(paths.PROCESSED / "fulltext" / "documents_clean.parquet").to_pylist()
    docs = {d["id"]: d for d in pq.read_table(
        paths.PROCESSED / "documents_clean.parquet",
        columns=["id", "titulo", "resumo", "assuntos", "ano", "nivel",
                 "idioma", "instituicao"]).to_pylist()}

    splits = _atribui_splits([c["id"] for c in corpos])
    r_pre = constroi_pretrain(corpos, docs, splits, base / "pretrain")
    r_rag = constroi_rag(corpos, docs, base / "rag")
    r_sft = constroi_sft(corpos, docs, splits, base / "sft")
    r_ben = constroi_benchmarks(corpos, docs, splits, base / "benchmarks",
                                base / "rag" / "indice_bm25.pkl")

    itens = (r_pre["documentos"] + r_rag["chunks"] + r_sft["pares"] + r_ben["casos"])
    st = {
        "descricao": "Curated derivada do texto integral das teses, tratado pela "
                     "Processed. O resumo aparece apenas como alvo supervisionado "
                     "da tarefa de resumir.",
        "documentos_de_origem": len(corpos),
        "kpis": {
            "Documentos de origem": len(corpos),
            "Itens publicados": itens,
            "Tokens de pré-treino": f"{r_pre['tokens_estimados'] / 1e6:.1f}M",
        },
        "split": {"metodo": "aleatorio", "treino": 0.7, "validacao": FRACAO_VALIDACAO,
                  "teste": FRACAO_TESTE, "semente": SEMENTE_SPLIT},
        "pretrain": r_pre, "rag": r_rag, "sft": r_sft, "benchmarks": r_ben,
        "segundos": round(time.time() - t0, 1),
    }
    lineage.write_stats(base, st)
    log.info("curated (texto integral): %d docs -> pretrain %d, rag %d chunks, "
             "sft %d pares, bench %d casos em %.0fs", len(corpos),
             r_pre["documentos"], r_rag["chunks"], r_sft["pares"], r_ben["casos"],
             st["segundos"])
    return st


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    st = constroi()
    print(f"\ndocumentos de origem : {st['documentos_de_origem']}")
    print(f"pretrain : {st['pretrain']['documentos']} docs, "
          f"~{st['pretrain']['tokens_estimados']/1e6:.0f}M tokens {st['pretrain']['splits']}")
    print(f"rag      : {st['rag']['chunks']} chunks, indice sobre "
          f"{st['rag']['chunks_indexados']} ({st['rag']['termos_indexados']} termos)")
    print(f"sft      : {st['sft']['pares']} pares {st['sft']['tarefas']}")
    print(f"bench    : {st['benchmarks']['casos']} casos")
    print("baseline :", json.dumps(st["benchmarks"]["baseline"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
