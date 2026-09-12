import time

import requests

URL = "https://bdtd.ibict.br/vufind/api/v1/search"
INTERVAL = 0.5
N = 20
BASE = {"lookfor": "economia", "type": "AllFields", "limit": 0}

FORMATOS = {
    "sem sort, sem facet": {},
    "com sort=year":       {"sort": "year"},
    "com facet[]":         {"facet[]": "institution"},
    "sort + facet":        {"sort": "year", "facet[]": "institution"},
}


def run(extra: dict) -> tuple[int, int, int | None]:
    s = requests.Session()
    s.headers.update({"User-Agent": "PLN-Trabalho2-Crawler/1.0 (pesquisa academica)",
                      "Accept": "application/json"})
    ok = blocked = 0
    first = None
    for i in range(N):
        if i:
            time.sleep(INTERVAL)
        params = {**BASE, **extra, "filter[]": f"publishDate:[{1996 + i} TO 2026]"}
        try:
            r = s.get(URL, params=params, timeout=45)
        except Exception:
            continue
        if r.status_code == 429:
            blocked += 1
            first = first or i + 1
        elif r.status_code == 200:
            ok += 1
    return ok, blocked, first


if __name__ == "__main__":
    print(f"{N} requisicoes por formato, {1/INTERVAL:.0f} req/s, 2 rodadas alternadas")
    print("(pausa de 90s antes de comecar, para sair de qualquer bloqueio)\n", flush=True)
    time.sleep(90)

    placar = {k: [0, 0] for k in FORMATOS}
    for rodada in (1, 2):
        for label, extra in FORMATOS.items():
            ok, blocked, first = run(extra)
            placar[label][0] += ok
            placar[label][1] += blocked
            marca = f"1o 429 na #{first}" if first else "nenhum 429"
            print(f"  rodada {rodada} | {label:<20} | {ok:2d} OK, {blocked:2d} bloq | {marca}",
                  flush=True)
            time.sleep(45)

    print("\n=== TOTAL (de 40 requisicoes cada) ===")
    for label, (ok, blocked) in placar.items():
        print(f"  {label:<20} {ok:3d} OK / {blocked:3d} bloqueadas")
