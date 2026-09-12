"""Roda todos os testes do projeto: python tests/run.py"""
from __future__ import annotations

import importlib
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main() -> int:
    falhas = total = 0
    for arquivo in sorted(Path(__file__).parent.glob("test_*.py")):
        modulo = importlib.import_module(arquivo.stem)
        print(f"\n{arquivo.stem}")
        for nome in sorted(n for n in dir(modulo) if n.startswith("test_")):
            total += 1
            try:
                getattr(modulo, nome)()
            except Exception:
                falhas += 1
                print(f"  FALHOU {nome}")
                traceback.print_exc(limit=3)
    print(f"\n{total - falhas}/{total} testes passaram")
    return 1 if falhas else 0


if __name__ == "__main__":
    raise SystemExit(main())
