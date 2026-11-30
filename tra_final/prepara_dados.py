"""Etapa 0 do Trabalho Final: arquivos lidos pelos notebooks, derivados da Curated.

Uso:
    python tra_final/prepara_dados.py                  # todos os passos
    python tra_final/prepara_dados.py --so passagens   # um passo só

Lê data/curated/pretrain, data/curated/rag/chunks.jsonl e
data/processed/fulltext/documents_clean.parquet, sem alterá-los, e grava em --saida
(padrão data/trabalho_final/dados, copiado depois para MyDrive/pln_final/dados/):
excluidos.csv, q1_segmentos.jsonl, chunks.jsonl.gz, passagens.jsonl e manifesto.json.
A exclusão vem depois do split da Curated, sem refazer o sorteio.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import itertools
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import pyarrow.parquet as pq

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from src.processed.anonimizacao import _PALAVRA, _TITULO, PAPEIS, PARTICULAS, _dobra  # noqa: E402

PRETRAIN = RAIZ / "data" / "curated" / "pretrain"
CHUNKS = RAIZ / "data" / "curated" / "rag" / "chunks.jsonl"
TEXTO_INTEGRAL = RAIZ / "data" / "processed" / "fulltext" / "documents_clean.parquet"
SAIDA = RAIZ / "data" / "trabalho_final" / "dados"

SPLITS = ("treino", "validacao", "teste")
SEMENTE = 13
MIN_PALAVRAS = 2000
PALAVRAS_SEGMENTO = 1000  # com 700, 48 segmentos (inglês) ficavam abaixo de 1.024 tokens do Qwen3
VALIDACAO_Q1 = 200
PALAVRAS_CHUNK, SOBREPOSICAO = 220, 40  # como src/curated/build.py: o trecho k começa na palavra 180 k do corpo
INICIO_PADRAO = 0.08  # sem título de introdução: 9 de 10 introduções com título começam antes de 11% da tese
TETO_RECORTE = 0.35  # fração da tese: o recorte medido até a metodologia tem mediana de 28%
PASSAGENS = {"treino": 650, "validacao": 100, "teste": 140}  # folga para o juiz da Q2 (2026-11-19)
TENTATIVAS = 10
MAX_DIGITOS = 0.10
MAX_ANOS = 4

# Aceites do índice (tra_final/planejamento/README.md) e medição anterior do corte.
RESTANTES = {"treino": 5461, "validacao": 1559, "teste": 774}
EXCLUIDOS = {"texto_curto": {"treino": 48, "validacao": 16, "teste": 13},
             "pdf_repetido": {"treino": 4, "teste": 1}}
CORTE_SEM_EXCLUSOES = (6564, 181559)  # base limpa da terceira reconstrução de 2026-11-19 (antes 6565 e 181946)

ARQUIVOS = ("excluidos.csv", "q1_segmentos.jsonl", "chunks.jsonl.gz", "passagens.jsonl")

# TITULADO do plano B: o de src aceita só [ \t]+, este aceita também uma quebra de linha.
_SEP = r"(?:[ \t]+|[ \t]*\n[ \t]*)"
TITULADO_B = re.compile(
    rf"(?<!\w)(?i:{_TITULO})(?:{_SEP}(?i:{_TITULO}))*{_SEP}"
    rf"(?P<nome>{_PALAVRA}(?:{_SEP}(?:(?i:d[aeo]s?){_SEP})?{_PALAVRA}){{1,6}})")

PSEUDONIMO = re.compile(r"\[([A-Z]+)_[0-9a-f]{10}\]")
HASH = re.compile(r"_[0-9a-f]{10}\]")
MARCA = re.compile(r"\[(?:[A-Z]+_[0-9a-f]{10}|PESSOA)\]")
REFERENCIAS = re.compile(r"\bREFER[ÊE]NCIAS\b|\bBIBLIOGRAFIA\b")
ANO = re.compile(r"\b(?:19|20)\d{2}\b")
PALAVRA = re.compile(r"\w+")
# Trecho pré-textual (agradecimentos, resumo, listas) que cai dentro do recorte, e caractere ilegível que
# sobrou da extração (a limpeza da Processed de 2026-11-19 tira os dois últimos, aqui só por garantia).
PRE_TEXTUAL = re.compile(r"\b(?:AGRADECIMENTOS?|RESUMO|ABSTRACT|SUMÁRIO|DEDICATÓRIA|EPÍGRAFE|FICHA CATALOGRÁFICA"
                         r"|LISTA DE (?:TABELAS|FIGURAS|QUADROS|GRÁFICOS|SIGLAS|ABREVIATURAS))\b")
# Sumário e listas que o recorte ainda pega quando a tese tem muitas páginas antes da introdução (13 de 890 trechos
# na primeira execução de 2026-11-19): pontilhado de sumário ou "Lista de ..." em qualquer caixa.
PONTILHADO = re.compile(r"(?:\. ?){4,}")
LISTAS = re.compile(r"\blista de (?:tabelas|figuras|quadros|gr[aá]ficos|siglas|abreviaturas|ilustra[cç][oõ]es|mapas|s[ií]mbolos)\b", re.I)
ILEGIVEL = re.compile("[-�]")
# Introdução e referencial teórico (orientação de 2026-11-19, Q1 a Q4): do título da introdução ao primeiro título
# de metodologia ou resultados, até TETO_RECORTE da tese. Título de primeiro nível numa linha só e seguido de prosa,
# pois o sumário repete os títulos com o número da página.
_INTRO = r"introdu[cç][aã]o"
_DEPOIS = (r"metodologia|procedimentos metodol[oó]gicos|aspectos metodol[oó]gicos|materia(?:l|is) e m[eé]todos"
           r"|m[eé]todos?|estrat[eé]gia emp[ií]rica|dados e metodologia|resultados(?: e discuss[aã]o| obtidos)?"
           r"|an[aá]lise (?:e discuss[aã]o )?dos resultados|discuss[aã]o dos resultados"
           r"|apresenta[cç][aã]o (?:e an[aá]lise )?dos resultados")
TITULO_SECAO = re.compile(r"^[ \t]*(?:cap[ií]tulo[ \t]+[\dIVX]+[ \t]*[-–:.]?[ \t]*)?(?:\d{1,2}[ \t]*[-–.]?[ \t]*)?"
                          rf"(?:(?P<intro>{_INTRO})|(?P<depois>{_DEPOIS}))[ \t]*[:.]?[ \t]*$", re.I | re.M)
FUNCIONAIS_PT = frozenset("de do da dos das que em no na nos nas um uma para com não por "
                          "pela pelo como mais ao aos à é são foi também entre sobre ou".split())
FUNCIONAIS_EN = frozenset("the of and to in is that for with on by are this be from which "
                          "it an at or was were not have has".split())


def _rng(*chaves) -> random.Random:
    """Gerador da semente 13 por finalidade e tese, independente da ordem de leitura."""
    return random.Random(":".join(map(str, (SEMENTE, *chaves))))


# TITULADO

def nomes_titulados_b(texto: str) -> set[str]:
    """Nomes após Prof., Dr. e afins, com o corte de nomes_titulados (src), na forma dobrada."""
    nomes = set()
    for m in TITULADO_B.finditer(texto):
        tokens = m.group("nome").split()
        for k, tok in enumerate(tokens):
            if _dobra(tok).strip(".,") in PAPEIS:
                tokens = tokens[:k]
                break
        while tokens and _dobra(tokens[-1]) in PARTICULAS:
            tokens.pop()
        if sum(1 for t in tokens if len(t.rstrip(".")) > 1) >= 2:
            nomes.add(_dobra(" ".join(tokens)))
    return nomes


@lru_cache(maxsize=4096)
def _padrao_nomes(nomes: tuple[str, ...]) -> re.Pattern:
    """Forma direta de cada nome, com qualquer espaço entre as palavras, a mais longa antes.

    O fim do nome segue _PALAVRA: nota de rodapé ou ligadura colada ao nome não impede a troca.
    """
    formas = (r"\s+".join(map(re.escape, n.split())) for n in sorted(nomes, key=len, reverse=True))
    return re.compile(rf"(?<!\w)(?:{'|'.join(formas)})(?![A-Za-zÀ-ÖØ-öø-ÿ'’-])")


def troca_nomes(texto: str, nomes: set[str]) -> tuple[str, int]:
    """Troca os nomes por [PESSOA], casando no texto dobrado como limpa_texto (src)."""
    if not nomes:
        return texto, 0
    partes, pos = [], 0
    for m in _padrao_nomes(tuple(sorted(nomes))).finditer(_dobra(texto)):
        if texto[m.start()].isupper():
            partes += [texto[pos:m.start()], "[PESSOA]"]
            pos = m.end()
    if not partes:
        return texto, 0
    return "".join(partes) + texto[pos:], len(partes) // 2


def aplica_titulado(texto: str) -> tuple[str, int]:
    return troca_nomes(texto, nomes_titulados_b(texto))


# Leitura

def _le_meta() -> dict[str, tuple[str, str]]:
    """doc_id: (split, sha256_pdf), com json só da meta, que fecha cada linha."""
    meta = {}
    for split in SPLITS:
        with (PRETRAIN / f"{split}.jsonl").open(encoding="utf-8") as fh:
            for linha in fh:
                m = json.loads("{" + linha[linha.rindex(', "meta": {') + 2:])["meta"]
                meta[m["id"]] = (split, m["sha256_pdf"])
    return meta


def _excluidos(saida: Path) -> set[str]:
    with (saida / "excluidos.csv").open(encoding="utf-8", newline="") as fh:
        return {r["doc_id"] for r in csv.DictReader(fh)}


def _restantes(saida: Path) -> dict[str, str]:
    fora = _excluidos(saida)
    return {d: s for d, (s, _) in _le_meta().items() if d not in fora}


def _teses_chunks(caminho: Path, abre=open):
    """(doc_id, [(linha, registro)]) por tese, que é contígua no arquivo."""
    vistos, atual, grupo = set(), None, []
    with abre(caminho, "rt", encoding="utf-8") as fh:
        for linha in fh:
            reg = json.loads(linha)
            if reg["doc_id"] != atual:
                if grupo:
                    yield atual, grupo
                atual, grupo = reg["doc_id"], []
                assert atual not in vistos, f"tese fora de ordem: {atual}"
                vistos.add(atual)
            grupo.append((linha, reg))
    if grupo:
        yield atual, grupo


def _escreve_jsonl(caminho: Path, linhas) -> None:
    with caminho.open("w", encoding="utf-8", newline="\n") as fh:
        for linha in linhas:
            fh.write(json.dumps(linha, ensure_ascii=False) + "\n")


def _por_split(contagem: Counter) -> dict[str, int]:
    return {s: contagem[s] for s in SPLITS if contagem[s]}


# Passos, um por arquivo

def escreve_excluidos(saida: Path) -> dict:
    """Textos com menos de 2.000 palavras e cópias de PDF além da cópia do treino."""
    meta = _le_meta()
    palavras = {}
    colunas = ("id", "texto", "sha256_pdf")
    for lote in pq.ParquetFile(TEXTO_INTEGRAL).iter_batches(batch_size=256, columns=list(colunas)):
        for doc_id, texto, sha in zip(*(lote.column(c).to_pylist() for c in colunas)):
            assert meta[doc_id][1] == sha, f"sha256 diverge em {doc_id}"
            palavras[doc_id] = len(texto.split())
    assert palavras.keys() == meta.keys()

    motivo = {d: "texto_curto" for d, n in palavras.items() if n < MIN_PALAVRAS}
    grupos = defaultdict(list)
    for d, (_, sha) in meta.items():
        if d not in motivo:
            grupos[sha].append(d)
    for docs in grupos.values():
        treino = sorted(d for d in docs if meta[d][0] == "treino")
        if len(docs) > 1 and treino:
            motivo.update({d: "pdf_repetido" for d in docs if d != treino[0]})

    linhas = sorted(((d, meta[d][0], m) for d, m in motivo.items()),
                    key=lambda r: (r[2], SPLITS.index(r[1]), r[0]))
    with (saida / "excluidos.csv").open("w", encoding="utf-8", newline="") as fh:
        escritor = csv.writer(fh, lineterminator="\n")
        escritor.writerow(("doc_id", "split", "motivo"))
        escritor.writerows(linhas)

    por_motivo = {m: _por_split(Counter(s for _, s, mm in linhas if mm == m)) for m in EXCLUIDOS}
    restantes = Counter(s for d, (s, _) in meta.items() if d not in motivo)
    sha = {s: {h for d, (ss, h) in meta.items() if ss == s and d not in motivo} for s in SPLITS}
    assert por_motivo == EXCLUIDOS, por_motivo
    assert _por_split(restantes) == RESTANTES, restantes
    assert not sha["treino"] & sha["teste"] and not sha["treino"] & sha["validacao"]
    return {"linhas": len(linhas), "por_motivo": por_motivo, "restantes": _por_split(restantes)}


def _prosa(texto: str, pos: int) -> bool:
    """Depois do título vem texto corrido: poucos números entre 80 palavras e sem pontilhado de sumário."""
    depois = texto[pos:pos + 1500]
    palavras = depois.split()[:80]
    return (len(palavras) >= 60 and "...." not in depois[:600]
            and sum(any(c.isdigit() for c in p) for p in palavras) < 0.12 * len(palavras))


def recorte_secoes(texto: str) -> tuple[int, int, str]:
    """(início, fim, origem) da introdução e do referencial teórico, em palavras de texto.split().

    origem diz se cada ponta veio de um título ou da regra padrão (INICIO_PADRAO, TETO_RECORTE).
    """
    n, total = len(texto), len(texto.split())
    titulos = [m for m in TITULO_SECAO.finditer(texto) if m.start() >= 0.02 * n and _prosa(texto, m.end())]
    intro = next((m.start() for m in titulos if m.group("intro")), None)
    pos_ini = intro if intro is not None else int(INICIO_PADRAO * n)
    depois = next((m.start() for m in titulos if m.group("depois") and m.start() > max(pos_ini, 0.04 * n)), None)
    ini = len(texto[:pos_ini].split())
    teto = min(total, ini + int(TETO_RECORTE * total))
    fim = min(len(texto[:depois].split()), teto) if depois is not None else teto
    origem = ("titulo" if intro is not None else "padrao") + "-" + (
        "titulo" if depois is not None and fim < teto else "teto")
    return ini, max(fim, ini + 1), origem


def _colapsa(texto: str) -> str:
    """Sem U+FFFD, sem espaços repetidos e sem quebras de linha seguidas."""
    linhas = (" ".join(l.split()) for l in texto.replace("�", "").split("\n"))
    return "\n".join(l for l in linhas if l)


def escreve_q1_segmentos(saida: Path) -> dict:
    """Um segmento de 1.000 palavras por tese do treino e do teste e de 200 da validação.

    O segmento começa no recorte de introdução e referencial teórico (recorte_secoes) e, se o recorte tiver
    menos de 1.000 palavras, passa do fim dele. inicio é a posição em palavras no texto limpo e com o TITULADO.
    """
    restantes = _restantes(saida)
    validacao = sorted(d for d, s in restantes.items() if s == "validacao")
    sorteadas = set(_rng("q1_validacao").sample(validacao, VALIDACAO_Q1))
    contagem, trocas_texto, trocas_segmento, origens = Counter(), 0, 0, Counter()

    def segmentos():
        nonlocal trocas_texto, trocas_segmento
        for split in SPLITS:
            with (PRETRAIN / f"{split}.jsonl").open(encoding="utf-8") as fh:
                for linha in fh:
                    reg = json.loads(linha)
                    doc_id = reg["meta"]["id"]
                    if doc_id not in restantes or (split == "validacao" and doc_id not in sorteadas):
                        continue
                    texto, n = aplica_titulado(_colapsa(reg["text"]))
                    trocas_texto += n
                    total = len(texto.split())
                    ini, fim, origem = recorte_secoes(texto)
                    origens[origem] += 1
                    menor = min(ini, total - PALAVRAS_SEGMENTO)
                    maior = max(menor, min(fim, total) - PALAVRAS_SEGMENTO)
                    inicio = _rng("q1", doc_id).randint(menor, maior)
                    janela = list(itertools.islice(re.finditer(r"\S+", texto),
                                                   inicio, inicio + PALAVRAS_SEGMENTO))
                    segmento = texto[janela[0].start():janela[-1].end()]
                    trocas_segmento += segmento.count("[PESSOA]")  # antes de reduzir os pseudônimos
                    segmento = PSEUDONIMO.sub(r"[\1]", segmento)
                    assert not HASH.search(segmento) and len(segmento.split()) == PALAVRAS_SEGMENTO
                    contagem[split] += 1
                    yield {"doc_id": doc_id, "split": split, "inicio": inicio, "texto": segmento}

    _escreve_jsonl(saida / "q1_segmentos.jsonl", segmentos())
    esperado = {**RESTANTES, "validacao": VALIDACAO_Q1}
    assert _por_split(contagem) == esperado, contagem
    return {"por_split": _por_split(contagem), "recorte": dict(origens),
            "trocas_titulado": {"textos_inteiros": trocas_texto, "segmentos": trocas_segmento}}


def _corte_referencias(textos: list[str]) -> int:
    """Último trecho da segunda metade com o cabeçalho de referências, ou len(textos)."""
    n = len(textos)
    segunda_metade = range((n + 1) // 2, n)
    return next((k for k in reversed(segunda_metade) if REFERENCIAS.search(textos[k])), n)


def _abre_gz(caminho: Path):
    """gzip sem data no cabeçalho, para o sha256 se repetir entre execuções."""
    return io.TextIOWrapper(gzip.GzipFile(caminho, "wb", compresslevel=6, mtime=0),
                            encoding="utf-8", newline="\n")


def escreve_chunks(saida: Path) -> dict:
    """Trechos sem as teses excluídas e sem a cauda de referências, com o TITULADO."""
    restantes = _restantes(saida)
    teses, trechos, est = Counter(), Counter(), Counter()
    with _abre_gz(saida / "chunks.jsonl.gz") as out:
        for doc_id, grupo in _teses_chunks(CHUNKS):
            textos = [r["texto"] for _, r in grupo]
            corte = _corte_referencias(textos)
            est["cabecalho_sem_exclusoes"] += corte < len(textos)
            est["cauda_sem_exclusoes"] += len(textos) - corte
            if doc_id not in restantes:
                est["trechos_de_excluidas"] += len(textos)
                continue
            est["cabecalho"] += corte < len(textos)
            est["cauda"] += len(textos) - corte
            nomes = set().union(*map(nomes_titulados_b, textos))
            for linha, reg in grupo[:corte]:
                texto, n = troca_nomes(reg["texto"], nomes)
                if n:
                    est["trocas"] += n
                    linha = json.dumps({**reg, "texto": texto}, ensure_ascii=False) + "\n"
                out.write(linha)
            teses[restantes[doc_id]] += 1
            trechos[restantes[doc_id]] += corte

    assert (est["cabecalho_sem_exclusoes"], est["cauda_sem_exclusoes"]) == CORTE_SEM_EXCLUSOES, est
    assert _por_split(teses) == RESTANTES, teses
    return {"teses_por_split": _por_split(teses), "trechos_por_split": _por_split(trechos),
            "trechos": sum(trechos.values()), "trocas_titulado": est["trocas"],
            "referencias": {"teses_com_cabecalho": est["cabecalho"],
                            "trechos_removidos": est["cauda"],
                            "sem_exclusoes": {"teses_com_cabecalho": est["cabecalho_sem_exclusoes"],
                                              "trechos_removidos": est["cauda_sem_exclusoes"]}},
            "trechos_de_teses_excluidas": est["trechos_de_excluidas"]}


def serve_como_passagem(texto: str) -> bool:
    """Português, sem pseudônimo nem [PESSOA], sem título pré-textual, sumário, lista nem caractere ilegível, dígitos abaixo de 10% dos caracteres sem
    espaço e menos de 4 anos."""
    palavras = PALAVRA.findall(texto.lower())
    pt = sum(p in FUNCIONAIS_PT for p in palavras)
    en = sum(p in FUNCIONAIS_EN for p in palavras)
    digitos = sum(c.isdigit() for c in texto)
    return (pt > en and not MARCA.search(texto)
            and digitos < MAX_DIGITOS * (len(texto) - texto.count(" "))
            and len(ANO.findall(texto)) < MAX_ANOS
            and not PRE_TEXTUAL.search(texto) and not ILEGIVEL.search(texto)
            and not PONTILHADO.search(texto) and not LISTAS.search(texto))


def _recortes_corpo(restantes: dict[str, str]) -> dict[str, tuple[int, int, str]]:
    """recorte_secoes de cada tese, em palavras do corpo (o texto de pretrain/ começa com o título e uma linha vazia)."""
    recortes = {}
    for split in SPLITS:
        with (PRETRAIN / f"{split}.jsonl").open(encoding="utf-8") as fh:
            for linha in fh:
                reg = json.loads(linha)
                if reg["meta"]["id"] in restantes:
                    titulo = len(reg["text"].split("\n\n", 1)[0].split())
                    ini, fim, origem = recorte_secoes(reg["text"])
                    recortes[reg["meta"]["id"]] = (max(0, ini - titulo), max(1, fim - titulo), origem)
    return recortes


def escolhe_trecho(doc_id: str, trechos: list[dict], recorte: tuple[int, int, str]
                   ) -> tuple[tuple[str, str] | None, int]:
    """Até 10 trechos sorteados sem reposição dentro do recorte de introdução e referencial, o primeiro que serve.

    Recorte menor que um trecho: os trechos que o tocam. Devolve ((chunk_id, passagem) ou None, trocas do TITULADO).
    """
    ini, fim, _ = recorte
    trocas, passo = 0, PALAVRAS_CHUNK - SOBREPOSICAO
    inicios = [int(r["chunk_id"].rsplit("#", 1)[1]) * passo for r in trechos]
    faixa = ([k for k, a in enumerate(inicios) if ini <= a and a + PALAVRAS_CHUNK <= fim]
             or [k for k, a in enumerate(inicios) if a < fim and a + PALAVRAS_CHUNK > ini])
    for k in _rng("passagem", doc_id).sample(faixa, min(TENTATIVAS, len(faixa))):
        texto, t = aplica_titulado(trechos[k]["texto"])
        trocas += t
        if serve_como_passagem(texto):
            return (trechos[k]["chunk_id"], texto), trocas
    return None, trocas


def escreve_passagens(saida: Path) -> dict:
    """Uma passagem por tese da introdução ou do referencial teórico, em 650, 100 e 140 teses sorteadas."""
    restantes = _restantes(saida)
    recortes = _recortes_corpo(restantes)
    escolhido, ids_chunks, trocas = {}, set(), 0
    for doc_id, grupo in _teses_chunks(saida / "chunks.jsonl.gz", gzip.open):
        assert doc_id in restantes, doc_id
        regs = [r for _, r in grupo]
        ids_chunks.update(r["chunk_id"] for r in regs)
        trecho, t = escolhe_trecho(doc_id, regs, recortes[doc_id])
        trocas += t
        if trecho:
            escolhido[doc_id] = trecho

    linhas, puladas = [], {}
    for split in SPLITS:
        ordem = sorted(d for d, s in restantes.items() if s == split)
        _rng("passagens", split).shuffle(ordem)
        validas = [d for d in ordem if d in escolhido][:PASSAGENS[split]]
        assert len(validas) == PASSAGENS[split], split
        puladas[split] = ordem.index(validas[-1]) + 1 - len(validas)
        for k, doc_id in enumerate(validas, 1):
            chunk_id, texto = escolhido[doc_id]
            linhas.append({"id": f"{split}_{k:03d}", "doc_id": doc_id, "split": split,
                           "chunk_id": chunk_id, "recorte": recortes[doc_id][2], "passagem": texto})

    assert all(l["chunk_id"] in ids_chunks for l in linhas)
    assert len({l["doc_id"] for l in linhas}) == len(linhas)
    assert all(restantes[l["doc_id"]] == l["split"] and serve_como_passagem(l["passagem"])
               for l in linhas)
    _escreve_jsonl(saida / "passagens.jsonl", linhas)
    return {"por_split": _por_split(Counter(l["split"] for l in linhas)),
            "recorte": dict(Counter(l["recorte"] for l in linhas)),
            "teses_puladas": puladas, "teses_com_trecho_valido": len(escolhido),
            "trocas_titulado": trocas}


def _sha256(caminho: Path) -> str:
    h = hashlib.sha256()
    with caminho.open("rb") as fh:
        while bloco := fh.read(1 << 20):
            h.update(bloco)
    return h.hexdigest()


def escreve_manifesto(saida: Path, etapas: dict) -> dict:
    arquivos = {nome: {"bytes": (saida / nome).stat().st_size, "sha256": _sha256(saida / nome)}
                for nome in ARQUIVOS if (saida / nome).exists()}
    manifesto = {"gerado_em": datetime.now().isoformat(timespec="seconds"),
                 "script": "tra_final/prepara_dados.py", "semente": SEMENTE,
                 "etapas": etapas, "arquivos": arquivos}
    (saida / "manifesto.json").write_text(json.dumps(manifesto, ensure_ascii=False, indent=1) + "\n",
                                          encoding="utf-8", newline="\n")
    return manifesto


PASSOS = {"excluidos": escreve_excluidos, "q1": escreve_q1_segmentos,
          "chunks": escreve_chunks, "passagens": escreve_passagens}


def _resumo(m: dict) -> str:
    e = m["etapas"]
    linhas = [f"Etapa 0 em {m['gerado_em']}"]
    if "excluidos" in e:
        linhas.append(f"excluidos.csv: {e['excluidos']['linhas']} teses {e['excluidos']['por_motivo']}, "
                      f"restam {e['excluidos']['restantes']}")
    if "q1" in e:
        linhas.append(f"q1_segmentos.jsonl: {e['q1']['por_split']}, recorte {e['q1'].get('recorte')}, "
                      f"trocas do TITULADO {e['q1']['trocas_titulado']}")
    if "chunks" in e:
        c, r = e["chunks"], e["chunks"]["referencias"]
        linhas.append(f"chunks.jsonl.gz: {c['trechos']:,} trechos de {c['teses_por_split']}, "
                      f"trocas do TITULADO {c['trocas_titulado']:,}")
        linhas.append(f"  cauda de referências: {r['teses_com_cabecalho']:,} teses, "
                      f"{r['trechos_removidos']:,} trechos (sem exclusões: "
                      f"{r['sem_exclusoes']['teses_com_cabecalho']:,} e "
                      f"{r['sem_exclusoes']['trechos_removidos']:,}), "
                      f"{c['trechos_de_teses_excluidas']:,} trechos de teses excluídas")
    if "passagens" in e:
        p = e["passagens"]
        linhas.append(f"passagens.jsonl: {p['por_split']}, recorte {p.get('recorte')}, "
                      f"teses puladas {p['teses_puladas']}, trocas do TITULADO {p['trocas_titulado']}")
    linhas += [f"  {nome}: {a['bytes'] / 2**20:,.1f} MB, sha256 {a['sha256'][:16]}"
               for nome, a in m["arquivos"].items()]
    linhas.append("tempo por passo (s): " + ", ".join(
        f"{k} {v['segundos']}" for k, v in e.items() if "segundos" in v))
    return "\n".join(linhas)


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--saida", type=Path, default=SAIDA)
    ap.add_argument("--so", choices=[*PASSOS, "manifesto"], help="roda só este passo")
    args = ap.parse_args(argv)
    args.saida.mkdir(parents=True, exist_ok=True)

    anterior = args.saida / "manifesto.json"
    etapas = json.loads(anterior.read_text(encoding="utf-8"))["etapas"] if anterior.exists() else {}
    for nome, passo in PASSOS.items():
        if args.so in (None, nome):
            print(f"{nome}...", flush=True)
            t0 = time.time()
            etapas[nome] = passo(args.saida)
            etapas[nome]["segundos"] = round(time.time() - t0, 1)
    print(_resumo(escreve_manifesto(args.saida, etapas)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
