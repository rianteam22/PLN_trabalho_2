import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

URL = "https://bdtd.ibict.br/vufind/api/v1/search"
COOLDOWN = 120


def make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": "PLN-Trabalho2-Crawler/1.0 (pesquisa academica)",
                      "Accept": "application/json"})
    return s


def sustained(interval: float, n: int) -> dict:
    s = make_session()
    t0 = time.time()
    ok = 0
    for i in range(n):
        if i:
            time.sleep(interval)
        try:
            r = s.get(URL, params={"lookfor": "economia", "type": "AllFields",
                                   "limit": 0, "page": 1,
                                   "filter[]": f"publishDate:[{1996 + i % 30} TO 2026]"},
                      timeout=45)
        except Exception as exc:
            print(f"    req #{i+1}: {type(exc).__name__}", flush=True)
            continue
        if r.status_code == 429:
            el = time.time() - t0
            return {"interval": interval, "ok": ok, "falhou_em": i + 1,
                    "segundos": round(el, 1),
                    "taxa_efetiva": round(ok / el, 2) if el else 0,
                    "retry_after": r.headers.get("Retry-After")}
        if r.status_code == 200:
            ok += 1
    el = time.time() - t0
    return {"interval": interval, "ok": ok, "falhou_em": None,
            "segundos": round(el, 1), "taxa_efetiva": round(ok / el, 2) if el else 0}


if __name__ == "__main__":
    print("intervalo | requisicoes | 429 na # | segundos | req/s efetivo", flush=True)
    for interval in (0.5, 1.0, 2.0, 3.0):
        print(f"  esfriando {COOLDOWN}s...", flush=True)
        time.sleep(COOLDOWN)
        res = sustained(interval, 80)
        marca = f"429 na #{res['falhou_em']}" if res["falhou_em"] else "limpo ate 80"
        print(f"  {interval:>5.1f}s | {res['ok']:>11d} | {marca:>9} | "
              f"{res['segundos']:>8.1f} | {res['taxa_efetiva']}", flush=True)
        if not res["falhou_em"]:
            print(f"  --> {1/interval:.1f} req/s aguenta 80 requisicoes seguidas", flush=True)
            break
