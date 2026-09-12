from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator

SCHEMA = """
CREATE TABLE IF NOT EXISTS progress (
    kind    TEXT NOT NULL,          -- 'search_page' | 'record_batch' | 'fulltext'
    key     TEXT NOT NULL,          -- identificador da unidade dentro do kind
    status  TEXT NOT NULL,          -- 'ok' | 'falhou' | 'sem_pdf' | 'pulado'
    info    TEXT,                   -- JSON com detalhes (tamanho, erro, url...)
    ts      REAL NOT NULL,
    PRIMARY KEY (kind, key)
);
CREATE INDEX IF NOT EXISTS idx_progress_status ON progress (kind, status);
"""


class Checkpoint:
    """Registro do que já foi coletado, seguro para uso concorrente."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        with self._cursor() as cur:
            cur.executescript(SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self.path, timeout=60.0)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            self._local.conn = conn
        return conn

    @contextmanager
    def _cursor(self) -> Iterator[sqlite3.Cursor]:
        conn = self._conn()
        cur = conn.cursor()
        try:
            yield cur
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            cur.close()


    def mark(self, kind: str, key: str, status: str = "ok", **info: Any) -> None:
        """Registra uma unidade concluída. Regravar sobrescreve."""
        with self._cursor() as cur:
            cur.execute(
                "INSERT OR REPLACE INTO progress (kind, key, status, info, ts) "
                "VALUES (?, ?, ?, ?, ?)",
                (kind, key, status, json.dumps(info, ensure_ascii=False) if info else None,
                 time.time()),
            )


    DEFINITIVOS = ("ok", "sem_pdf", "pulado")

    def done_keys(self, kind: str, *, only_ok: bool = True,
                  definitivos: Iterable[str] | None = None) -> set[str]:
        """Chaves já processadas, para filtrar a lista de trabalho de uma vez."""
        sql = "SELECT key FROM progress WHERE kind = ?"
        params: list[Any] = [kind]
        if only_ok:
            estados = tuple(definitivos) if definitivos else self.DEFINITIVOS
            sql += " AND status IN (%s)" % ", ".join("?" * len(estados))
            params.extend(estados)
        with self._cursor() as cur:
            return {row[0] for row in cur.execute(sql, params)}

    def pending(self, kind: str, keys: Iterable[str], *, only_ok: bool = True) -> list[str]:
        """Filtra ``keys``, devolvendo só o que ainda falta."""
        done = self.done_keys(kind, only_ok=only_ok)
        return [k for k in keys if k not in done]

    def summary(self, kind: str | None = None) -> dict[str, Counter]:
        """Contagem por ``kind`` e ``status`` — a matéria-prima do relatório."""
        sql = "SELECT kind, status, COUNT(*) FROM progress"
        params: list[Any] = []
        if kind:
            sql += " WHERE kind = ?"
            params.append(kind)
        sql += " GROUP BY kind, status"
        out: dict[str, Counter] = {}
        with self._cursor() as cur:
            for k, status, n in cur.execute(sql, params):
                out.setdefault(k, Counter())[status] = n
        return out

    def failures(self, kind: str, limit: int = 50) -> list[tuple[str, dict]]:
        """Unidades que falharam, com o motivo — para diagnosticar resolvers."""
        with self._cursor() as cur:
            rows = cur.execute(
                "SELECT key, info FROM progress WHERE kind = ? AND status = 'falhou' "
                "ORDER BY ts DESC LIMIT ?",
                (kind, limit),
            ).fetchall()
        return [(k, json.loads(i) if i else {}) for k, i in rows]

    def close(self) -> None:
        if conn := getattr(self._local, "conn", None):
            conn.close()
            self._local.conn = None
