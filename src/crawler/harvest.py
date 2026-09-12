from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import logging
import time
from dataclasses import asdict
from pathlib import Path
from typing import Iterable, Iterator, Sequence

from .. import paths
from .bdtd_client import (RECORD_FIELDS, SEARCH_FIELDS, BDTDBlocked, BDTDClient,
                          BDTDError, BDTDOrcamentoEsgotado,
                          BDTDParada)
from .checkpoint import Checkpoint
from .partitioner import Partition, plan_partitions

log = logging.getLogger(__name__)

RECORD_BATCH = 10  # 12 ids (641 chars de URL) passam, 13 dao 403. PLANO.md


def _write_json_gz(path: Path, payload: object) -> None:
    """Grava JSON comprimido de forma atômica."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False)
    tmp.replace(path)


def _chunks(seq: Sequence[str], size: int) -> Iterator[list[str]]:
    for i in range(0, len(seq), size):
        yield list(seq[i : i + size])


def build_plan(client: BDTDClient, lookfor: str, *, search_type: str = "AllFields",
               force: bool = False) -> list[Partition]:
    """Planeja as partições, reaproveitando o plano em disco se já existir."""
    plan_path = paths.RAW_MANIFEST / f"plan_{lookfor}.json"

    if plan_path.exists() and not force:
        data = json.loads(plan_path.read_text(encoding="utf-8"))
        log.info("plano reaproveitado de %s (%d particoes)", plan_path, len(data["partitions"]))
        return [Partition(tuple(p["clauses"]), p["count"]) for p in data["partitions"]]

    partitions, report = plan_partitions(client, lookfor, search_type=search_type)
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(
        json.dumps(
            {"report": report,
             "partitions": [{**asdict(p), "clauses": list(p.clauses),
                             "filter_expr": p.filter_expr, "key": p.key}
                            for p in partitions]},
            ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    log.info("plano gravado em %s", plan_path)
    return partitions


def harvest_search(
    client: BDTDClient,
    partitions: Sequence[Partition],
    ckpt: Checkpoint,
    lookfor: str,
    *,
    search_type: str = "AllFields",
) -> dict:
    """Percorre todas as páginas de todas as partições para ``raw/search/``."""
    total_pages = sum(p.n_pages for p in partitions)
    done = ckpt.done_keys("search_page")
    log.info("busca: %d paginas no plano, %d ja coletadas", total_pages, len(done))

    n_new = n_records = 0
    t0 = time.time()

    for i, part in enumerate(partitions, 1):
        out_dir = paths.RAW_SEARCH / f"partition={part.key}"
        for page in range(1, part.n_pages + 1):
            key = f"{part.key}:{page}"
            if key in done:
                continue

            try:
                payload = client.search(
                    lookfor, page=page, filters=[part.filter_expr],
                    fields=SEARCH_FIELDS, type=search_type,
                )
            except BDTDParada:
                raise
            except BDTDError as exc:
                log.error("pagina %s falhou: %s", key, exc)
                ckpt.mark("search_page", key, "falhou", erro=str(exc)[:300])
                continue

            records = payload.get("records", [])
            _write_json_gz(out_dir / f"page={page:03d}.json.gz",
                           {"filter": part.filter_expr, "page": page, **payload})
            ckpt.mark("search_page", key, "ok", n=len(records))
            n_new += 1
            n_records += len(records)

            if n_new % 100 == 0:
                rate = n_new / max(time.time() - t0, 1)
                falta = (total_pages - len(done) - n_new) / max(rate, 0.01)
                log.info("busca: %d/%d paginas | %.1f pag/s | ~%.0f min restantes",
                         len(done) + n_new, total_pages, rate, falta / 60)

        if part.truncated:
            log.warning("particao truncada, %d registros inalcancaveis: %s",
                        part.count - part.n_pages * 100, part)
        if i % 20 == 0:
            log.info("particao %d/%d concluida", i, len(partitions))

    stats = {"paginas_novas": n_new, "registros_lidos": n_records,
             "segundos": round(time.time() - t0)}
    log.info("busca concluida: %s", stats)
    return stats


def collect_ids(search_dir: Path = paths.RAW_SEARCH) -> list[str]:
    """Lê ``raw/search/`` e devolve os ids únicos, em ordem estável."""
    ids: set[str] = set()
    n_files = n_rows = 0
    for path in sorted(search_dir.rglob("page=*.json.gz")):
        n_files += 1
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            for rec in json.load(fh).get("records", []):
                n_rows += 1
                if rid := rec.get("id"):
                    ids.add(rid)
    log.info("ids: %d unicos de %d linhas em %d arquivos (%d duplicatas entre particoes)",
             len(ids), n_rows, n_files, n_rows - len(ids))
    return sorted(ids)


def harvest_records(
    client: BDTDClient,
    ids: Sequence[str],
    ckpt: Checkpoint,
    *,
    batch_size: int = RECORD_BATCH,
) -> dict:
    """Puxa o Dublin Core completo (``rawData``) em lotes para ``raw/records/``."""
    batches = list(_chunks(ids, batch_size))
    done = ckpt.done_keys("record_batch")
    log.info("registros: %d ids em %d lotes, %d lotes ja coletados",
             len(ids), len(batches), len(done))

    n_new = n_records = 0
    t0 = time.time()

    for i, batch in enumerate(batches):
        key = hashlib.sha1("|".join(batch).encode()).hexdigest()[:16]
        if key in done:
            continue

        try:
            records = client.records(batch, fields=RECORD_FIELDS)
        except BDTDParada:
            raise
        except BDTDError as exc:
            log.error("lote %s falhou: %s", key, str(exc)[:200])
            ckpt.mark("record_batch", key, "falhou", erro=str(exc)[:300], n_ids=len(batch))
            continue

        shard = paths.RAW_RECORDS / f"shard={i // 100:03d}"
        _write_json_gz(shard / f"batch={key}.json.gz", records)
        ckpt.mark("record_batch", key, "ok", n=len(records), pedidos=len(batch))
        n_new += 1
        n_records += len(records)

        if len(records) < len(batch):
            log.warning("lote %s devolveu %d de %d registros", key, len(records), len(batch))
        if n_new % 50 == 0:
            pendentes = len(batches) - len(done & {hashlib.sha1(
                "|".join(b).encode()).hexdigest()[:16] for b in batches})
            rate = n_new / max(time.time() - t0, 1)
            falta = max(pendentes - n_new, 0) / max(rate, 0.01)
            log.info("registros: %d/%d lotes novos | ~%.0f min restantes",
                     n_new, max(pendentes, n_new), falta / 60)

    stats = {"lotes_novos": n_new, "registros_obtidos": n_records,
             "segundos": round(time.time() - t0)}
    log.info("registros concluidos: %s", stats)
    return stats


def ids_sem_rawdata() -> list[str]:
    """Ids que a busca listou mas que nao tem ``rawData`` gravado."""
    vistos = _ids_ja_coletados()
    return [i for i in collect_ids() if i not in vistos]


def _ids_ja_coletados(records_dir: Path = paths.RAW_RECORDS) -> set[str]:
    """Ids que ja tem ``rawData`` gravado, venham de ``/record`` ou da busca."""
    ids: set[str] = set()
    for path in records_dir.rglob("*.json.gz"):
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            payload = json.load(fh)
        for rec in (payload if isinstance(payload, list) else payload.get("records", [])):
            if rid := rec.get("id"):
                ids.add(rid)
    return ids


def harvest_rawdata(
    client: BDTDClient,
    partitions: Sequence[Partition],
    ckpt: Checkpoint,
    lookfor: str,
    *,
    search_type: str = "AllFields",
) -> dict:
    """Puxa o Dublin Core completo **pela busca**, nao pelo ``/record``."""
    ja = _ids_ja_coletados()
    done = ckpt.done_keys("rawdata_page")
    total_pages = sum(p.n_pages for p in partitions)
    log.info("rawdata: %d paginas no plano, %d ja feitas, %d ids ja com rawData",
             total_pages, len(done), len(ja))

    n_new = n_records = n_puladas = 0
    t0 = time.time()

    for part in partitions:
        for page in range(1, part.n_pages + 1):
            key = f"{part.key}:{page}"
            if key in done:
                continue

            origem = paths.RAW_SEARCH / f"partition={part.key}" / f"page={page:03d}.json.gz"
            if origem.exists():
                with gzip.open(origem, "rt", encoding="utf-8") as fh:
                    ids_pagina = {r["id"] for r in json.load(fh).get("records", [])
                                  if r.get("id")}
                if ids_pagina and ids_pagina <= ja:
                    ckpt.mark("rawdata_page", key, "ok", n=0, pulada=True)
                    n_puladas += 1
                    continue

            try:
                payload = client.search(
                    lookfor, page=page, filters=[part.filter_expr],
                    fields=RECORD_FIELDS, type=search_type,
                )
            except BDTDParada:
                raise
            except BDTDError as exc:
                log.error("rawdata %s falhou: %s", key, str(exc)[:200])
                ckpt.mark("rawdata_page", key, "falhou", erro=str(exc)[:300])
                continue

            registros = payload.get("records", [])
            shard = paths.RAW_RECORDS / f"shard=busca{abs(hash(part.key)) % 100:02d}"
            _write_json_gz(shard / f"page={part.key}-{page:03d}.json.gz", registros)
            ckpt.mark("rawdata_page", key, "ok", n=len(registros))
            ja.update(r["id"] for r in registros if r.get("id"))
            n_new += 1
            n_records += len(registros)

            if n_new % 25 == 0:
                ritmo = n_new / max(time.time() - t0, 1)
                falta = (total_pages - len(done) - n_new - n_puladas) / max(ritmo, 0.001)
                log.info("rawdata: %d paginas novas, %d registros | ~%.0f min restantes",
                         n_new, n_records, falta / 60)

    stats = {"paginas_novas": n_new, "paginas_puladas": n_puladas,
             "registros_obtidos": n_records, "segundos": round(time.time() - t0)}
    log.info("rawdata concluido: %s", stats)
    return stats


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Coleta metadados da BDTD para a camada Raw.")
    ap.add_argument("--lookfor", default="economia", help="termo do tema")
    ap.add_argument("--type", default="AllFields", choices=["AllFields", "Subject", "Title"])
    ap.add_argument("--etapa", default="tudo",
                    choices=["plano", "busca", "rawdata", "faltantes", "records",
                             "tudo"],
                    help="'rawdata' traz o Dublin Core pela busca (100/requisicao); "
                         "'records' e o caminho antigo pelo /record, hoje limitado "
                         "a ~10 ids por URL")
    ap.add_argument("--rps", type=float, default=None,
                    help="requisicoes por segundo (padrao: 0,5, conservador de proposito)")
    ap.add_argument("--orcamento", type=int, default=None,
                    help="requisicoes nesta execucao antes de parar sozinho (padrao: 3000)")
    ap.add_argument("--contato", default=None,
                    help="e-mail para o User-Agent, para o servico poder avisar antes de banir")
    ap.add_argument("--replanejar", action="store_true", help="ignora o plano em disco")
    args = ap.parse_args(argv)

    paths.ensure_dirs()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(paths.RAW_MANIFEST / "harvest.log", encoding="utf-8"),
                  logging.StreamHandler()],
    )

    opts = {}
    if args.rps:
        opts["requests_per_second"] = args.rps
    if args.orcamento is not None:
        opts["request_budget"] = args.orcamento
    if args.contato:
        opts["contact"] = args.contato
    client = BDTDClient(**opts)
    ckpt = Checkpoint(paths.CHECKPOINT_DB)
    t0 = time.time()

    try:
        partitions = build_plan(client, args.lookfor, search_type=args.type,
                                force=args.replanejar)
        if args.etapa == "plano":
            return 0

        if args.etapa in ("busca", "tudo"):
            harvest_search(client, partitions, ckpt, args.lookfor, search_type=args.type)

        if args.etapa in ("rawdata", "tudo"):
            harvest_rawdata(client, partitions, ckpt, args.lookfor,
                            search_type=args.type)

        if args.etapa in ("faltantes", "tudo"):
            faltam = ids_sem_rawdata()
            if faltam:
                log.info("reconciliacao: %d ids sem rawData", len(faltam))
                harvest_records(client, faltam, ckpt)
            else:
                log.info("reconciliacao: nada a fazer, a base esta fechada")

        if args.etapa == "records":
            harvest_records(client, collect_ids(), ckpt)
    except BDTDOrcamentoEsgotado as exc:
        log.info("PARADA PLANEJADA: %s", exc)
        log.info("progresso preservado: %s", ckpt.summary())
        return 0
    except BDTDBlocked as exc:
        log.warning("COLETA INTERROMPIDA: %s", exc)
        log.info("progresso preservado: %s", ckpt.summary())
        log.info("para retomar: python -m src.crawler.harvest --lookfor %s", args.lookfor)
        return 2

    log.info("total: %.1f min | %d requisicoes | %d retries",
             (time.time() - t0) / 60, client.n_requests, client.n_retries)
    log.info("checkpoint: %s", ckpt.summary())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
