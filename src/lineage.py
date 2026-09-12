from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

STATS_FILENAME = "stats.json"


def _meta_dir(layer_dir: Path) -> Path:
    return Path(layer_dir) / "_meta"


def write_stats(layer_dir: Path, payload: dict[str, Any]) -> Path:
    """Grava as estatísticas de uma camada, de forma atômica."""
    meta = _meta_dir(layer_dir)
    meta.mkdir(parents=True, exist_ok=True)
    destino = meta / STATS_FILENAME

    completo = {"atualizado_em": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                **payload}
    fd, tmp = tempfile.mkstemp(dir=meta, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(completo, fh, ensure_ascii=False, indent=1)
        os.replace(tmp, destino)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return destino


def read_stats(layer_dir: Path) -> dict[str, Any] | None:
    """Lê as estatísticas de uma camada, ou ``None`` se ainda não foi construída."""
    caminho = _meta_dir(Path(layer_dir)) / STATS_FILENAME
    if not caminho.exists():
        return None
    try:
        return json.loads(caminho.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


class StageReport:
    """Acumula o antes/depois de uma etapa do pipeline."""

    def __init__(self, nome: str, entrada: int, descricao: str = "") -> None:
        self.nome = nome
        self.descricao = descricao
        self.entrada = entrada
        self.saida: int | None = None
        self.descartes: dict[str, int] = {}
        self.detalhes: dict[str, Any] = {}
        self._t0 = datetime.now(timezone.utc)
        self._segundos: float | None = None

    def descartou(self, motivo: str, n: int) -> None:
        if n:
            self.descartes[motivo] = self.descartes.get(motivo, 0) + n

    def anota(self, **kv: Any) -> None:
        self.detalhes.update(kv)

    def finaliza(self, saida: int) -> "StageReport":
        self.saida = saida
        self._segundos = (datetime.now(timezone.utc) - self._t0).total_seconds()
        return self

    @property
    def segundos(self) -> float:
        if self._segundos is not None:
            return self._segundos
        return (datetime.now(timezone.utc) - self._t0).total_seconds()

    def to_dict(self) -> dict[str, Any]:
        saida = self.entrada if self.saida is None else self.saida
        return {
            "nome": self.nome,
            "descricao": self.descricao,
            "entrada": self.entrada,
            "saida": saida,
            "removidos": self.entrada - saida,
            "descartes": self.descartes,
            "detalhes": self.detalhes,
            "segundos": round(self.segundos, 1),
        }
