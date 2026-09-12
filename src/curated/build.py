from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import time
from pathlib import Path
from typing import Any, Iterable

import pyarrow.parquet as pq

from .. import lineage, paths
from .bm25 import BM25

log = logging.getLogger(__name__)

ANO_TESTE = 2024
ANO_VALIDACAO = 2023

PALAVRAS_CHUNK = 220
SOBREPOSICAO = 40

TOKENS_POR_PALAVRA = 1.45


def _escreve_jsonl(caminho: Path, linhas: Iterable[dict]) -> int:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with caminho.open("w", encoding="utf-8") as fh:
        for linha in linhas:
            fh.write(json.dumps(linha, ensure_ascii=False) + "\n")
            n += 1
    return n


def _split(ano: int | None) -> str:
    if ano is None:
        return "treino"
    if ano >= ANO_TESTE:
        return "teste"
    if ano == ANO_VALIDACAO:
        return "validacao"
    return "treino"


def constroi_pretrain(docs: list[dict], destino: Path) -> dict[str, Any]:
    """Documento linearizado, um por linha, só português."""
    contagem = {"treino": 0, "validacao": 0, "teste": 0}
    palavras = 0
    por_split: dict[str, list[dict]] = {k: [] for k in contagem}

    for d in docs:
        if d.get("idioma") != "pt" or not d.get("resumo"):
            continue
        partes = [d["titulo"] or ""]
        if d.get("assuntos"):
            partes.append("Palavras-chave: " + "; ".join(d["assuntos"][:8]))
        partes.append(d["resumo"])
        texto = "\n\n".join(p for p in partes if p)
        split = _split(d.get("ano"))
        palavras += len(texto.split())
        por_split[split].append({
            "text": texto,
            "meta": {"id": d["id"], "ano": d.get("ano"), "nivel": d.get("nivel"),
                     "instituicao": d.get("instituicao")},
        })
        contagem[split] += 1

    for split, linhas in por_split.items():
        _escreve_jsonl(destino / f"{split}.jsonl", linhas)

    tokens = int(palavras * TOKENS_POR_PALAVRA)
    return {"nome": "Pré-treino continuado", "itens": sum(contagem.values()),
            "unidade": "documentos",
            "detalhe": f"{tokens/1e6:.1f}M tokens estimados · só pt · "
                       f"treino {contagem['treino']}, val {contagem['validacao']}, "
                       f"teste {contagem['teste']}",
            "splits": contagem, "tokens_estimados": tokens}


def constroi_sft(docs: list[dict], destino: Path) -> dict[str, Any]:
    """Pares instrução/resposta derivados dos metadados."""
    tarefas: dict[str, list[dict]] = {t: [] for t in
                                      ("resumir", "palavras_chave", "classificar_nivel",
                                       "titulo_a_partir_do_resumo", "traduzir_titulo")}

    for d in docs:
        resumo, titulo = d.get("resumo"), d.get("titulo")
        if not (resumo and titulo):
            continue
        split = _split(d.get("ano"))
        base = {"split": split, "id": d["id"]}

        if d.get("idioma") == "pt":
            tarefas["resumir"].append({
                **base,
                "instruction": "Escreva o resumo de uma dissertação ou tese a partir do título.",
                "input": titulo, "output": resumo})
            tarefas["titulo_a_partir_do_resumo"].append({
                **base,
                "instruction": "Proponha um título acadêmico para o resumo a seguir.",
                "input": resumo, "output": titulo})

        if len(d.get("assuntos") or []) >= 3:
            tarefas["palavras_chave"].append({
                **base,
                "instruction": "Liste as palavras-chave que descrevem o trabalho.",
                "input": resumo, "output": "; ".join(d["assuntos"][:8])})

        if d.get("nivel"):
            tarefas["classificar_nivel"].append({
                **base,
                "instruction": "Classifique o trabalho como 'mestrado' ou 'doutorado'.",
                "input": resumo[:1200], "output": d["nivel"]})

        if d.get("titulo_en") and d["titulo_en"] != titulo:
            tarefas["traduzir_titulo"].append({
                **base,
                "instruction": "Traduza para o inglês o título acadêmico a seguir.",
                "input": titulo, "output": d["titulo_en"]})

    total = 0
    detalhes = []
    for nome, linhas in tarefas.items():
        n = _escreve_jsonl(destino / f"{nome}.jsonl", linhas)
        total += n
        detalhes.append(f"{nome} {n}")
    return {"nome": "Fine-tuning (SFT)", "itens": total, "unidade": "pares",
            "detalhe": " · ".join(detalhes),
            "por_tarefa": {k: len(v) for k, v in tarefas.items()}}


def _fatia(texto: str, tamanho: int, sobreposicao: int) -> list[str]:
    palavras = texto.split()
    if len(palavras) <= tamanho:
        return [texto]
    passo = tamanho - sobreposicao
    return [" ".join(palavras[i:i + tamanho]) for i in range(0, len(palavras), passo)
            if palavras[i:i + tamanho]]


def constroi_rag(docs: list[dict], destino: Path) -> tuple[dict[str, Any], BM25]:
    """Trechos recuperáveis, com metadados filtráveis e índice BM25."""
    trechos = []
    for d in docs:
        if not d.get("resumo"):
            continue
        for i, pedaco in enumerate(_fatia(d["resumo"], PALAVRAS_CHUNK, SOBREPOSICAO)):
            trechos.append({
                "chunk_id": f"{d['id']}#{i}",
                "doc_id": d["id"],
                "texto": pedaco,
                "titulo": d.get("titulo"),
                "ano": d.get("ano"),
                "nivel": d.get("nivel"),
                "instituicao": d.get("instituicao"),
                "idioma": d.get("idioma"),
            })
    _escreve_jsonl(destino / "chunks.jsonl", trechos)

    indice = BM25().indexa([(t["chunk_id"], t["texto"]) for t in trechos])
    indice.salva(destino / "indice_bm25.pkl")

    media = sum(len(t["texto"].split()) for t in trechos) / max(len(trechos), 1)
    return ({"nome": "RAG", "itens": len(trechos), "unidade": "trechos",
             "detalhe": f"~{media:.0f} palavras por trecho · sobreposição {SOBREPOSICAO} · "
                        f"índice BM25 com {len(indice.postings)} termos",
             "termos_indexados": len(indice.postings)}, indice)


def constroi_benchmarks(docs: list[dict], destino: Path, indice: BM25) -> dict[str, Any]:
    """Tarefas com gabarito, mais uma linha de base medida de verdade."""
    rng = random.Random(42)
    teste = [d for d in docs if _split(d.get("ano")) == "teste" and d.get("resumo")]
    log.info("benchmarks: %d documentos no split de teste (ano >= %d)", len(teste), ANO_TESTE)

    tarefas: dict[str, list[dict]] = {}

    tarefas["classificacao_nivel"] = [
        {"id": d["id"], "input": d["resumo"][:1500], "gold": d["nivel"],
         "opcoes": ["mestrado", "doutorado"]}
        for d in teste if d.get("nivel")
    ]

    tarefas["palavras_chave"] = [
        {"id": d["id"], "input": d["resumo"][:2000], "gold": d["assuntos"][:8]}
        for d in teste if len(d.get("assuntos") or []) >= 3
    ]

    amostra = rng.sample(teste, min(500, len(teste)))
    tarefas["recuperacao"] = [
        {"id": d["id"], "consulta": d["titulo"], "gold_doc": d["id"]}
        for d in amostra if d.get("titulo")
    ]

    for nome, linhas in tarefas.items():
        _escreve_jsonl(destino / f"{nome}.jsonl", linhas)

    acertos_1 = acertos_10 = 0
    rr = 0.0
    for caso in tarefas["recuperacao"]:
        resultados = indice.busca(caso["consulta"], k=10)
        docs_encontrados = []
        for chunk_id, _ in resultados:
            doc = chunk_id.split("#")[0]
            if doc not in docs_encontrados:
                docs_encontrados.append(doc)
        if caso["gold_doc"] in docs_encontrados:
            posicao = docs_encontrados.index(caso["gold_doc"]) + 1
            rr += 1 / posicao
            acertos_10 += 1
            if posicao == 1:
                acertos_1 += 1
    n = max(len(tarefas["recuperacao"]), 1)

    niveis = [c["gold"] for c in tarefas["classificacao_nivel"]]
    maioria = max(set(niveis), key=niveis.count) if niveis else None
    acuracia_maioria = niveis.count(maioria) / len(niveis) if niveis else 0.0

    linha_de_base = {
        "recuperacao_bm25": {
            "recall@1": round(acertos_1 / n, 3),
            "recall@10": round(acertos_10 / n, 3),
            "mrr@10": round(rr / n, 3),
            "consultas": n,
        },
        "classificacao_nivel_maioria": {
            "acuracia": round(acuracia_maioria, 3),
            "classe": maioria,
            "casos": len(niveis),
        },
    }
    (destino / "baseline.json").write_text(
        json.dumps(linha_de_base, ensure_ascii=False, indent=1), encoding="utf-8")

    total = sum(len(v) for v in tarefas.values())
    return {"nome": "Benchmarks", "itens": total, "unidade": "casos de teste",
            "detalhe": f"split temporal (≥{ANO_TESTE}) · BM25 recall@10 "
                       f"{linha_de_base['recuperacao_bm25']['recall@10']:.0%} · "
                       f"maioria {acuracia_maioria:.0%}",
            "por_tarefa": {k: len(v) for k, v in tarefas.items()},
            "baseline": linha_de_base}


def executa(entrada: Path = paths.PROCESSED, saida: Path = paths.CURATED) -> dict[str, Any]:
    t0 = time.time()
    docs = pq.read_table(entrada / "documents_clean.parquet").to_pylist()
    log.info("curated: %d documentos da camada Processed", len(docs))

    produtos = []
    produtos.append(constroi_pretrain(docs, paths.CURATED_PRETRAIN))
    log.info("pretrain: %s", produtos[-1]["detalhe"])
    produtos.append(constroi_sft(docs, paths.CURATED_SFT))
    log.info("sft: %d pares", produtos[-1]["itens"])
    rag, indice = constroi_rag(docs, paths.CURATED_RAG)
    produtos.append(rag)
    log.info("rag: %d trechos", rag["itens"])
    produtos.append(constroi_benchmarks(docs, paths.CURATED_BENCHMARKS, indice))
    log.info("benchmarks: %s", produtos[-1]["detalhe"])

    st = {
        "descricao": "Quatro produtos a partir do mesmo corpus tratado. "
                     "Splits temporais para evitar vazamento entre trabalhos irmãos.",
        "total_itens": sum(p["itens"] for p in produtos),
        "documentos_de_origem": len(docs),
        "segundos": round(time.time() - t0, 1),
        "produtos": produtos,
        "kpis": {
            "Documentos de origem": len(docs),
            "Itens publicados": sum(p["itens"] for p in produtos),
            "Tokens de pré-treino": f"{produtos[0]['tokens_estimados']/1e6:.1f}M",
        },
    }
    lineage.write_stats(saida, st)
    return st


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Constroi a camada Curated.")
    ap.add_argument("--entrada", type=Path, default=paths.PROCESSED)
    ap.add_argument("--saida", type=Path, default=paths.CURATED)
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    st = executa(args.entrada, args.saida)
    print()
    for p in st["produtos"]:
        print(f"{p['nome']:<24}{p['itens']:>8,} {p['unidade']}".replace(",", "."))
        print(f"{'':<24}{p['detalhe']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
