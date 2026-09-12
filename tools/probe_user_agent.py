import time

import requests

URL = "https://bdtd.ibict.br/vufind/api/v1/search"
INTERVAL = 0.5
N = 25

AGENTS = {
    "com 'python-requests'":
        "PLN-Trabalho2-Crawler/1.0 (pesquisa academica; coleta de metadados BDTD) "
        "python-requests",
    "sem 'python-requests'":
        "PLN-Trabalho2-Crawler/1.0 (pesquisa academica; coleta de metadados BDTD)",
    "navegador":
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
}


def run(label: str, ua: str) -> tuple[int, int, int | None]:
    s = requests.Session()
    s.headers.update({"User-Agent": ua, "Accept": "application/json"})
    ok = blocked = 0
    first_429 = None
    for i in range(N):
        if i:
            time.sleep(INTERVAL)
        try:
            r = s.get(URL, params={"lookfor": "economia", "type": "AllFields", "limit": 0,
                                   "filter[]": f"publishDate:[{1996 + i} TO 2026]"}, timeout=45)
        except Exception:
            continue
        if r.status_code == 429:
            blocked += 1
            first_429 = first_429 or i + 1
        elif r.status_code == 200:
            ok += 1
    return ok, blocked, first_429


if __name__ == "__main__":
    print(f"{N} requisicoes por UA, {1/INTERVAL:.0f} req/s, duas rodadas alternadas\n")
    placar = {k: [0, 0] for k in AGENTS}
    for rodada in (1, 2):
        for label, ua in AGENTS.items():
            ok, blocked, first = run(label, ua)
            placar[label][0] += ok
            placar[label][1] += blocked
            marca = f"1o 429 na #{first}" if first else "nenhum 429"
            print(f"  rodada {rodada} | {label:<22} | {ok:2d} OK, {blocked:2d} bloqueadas | {marca}",
                  flush=True)
            time.sleep(20)
    print("\n=== TOTAL ===")
    for label, (ok, blocked) in placar.items():
        print(f"  {label:<22} {ok:3d} OK / {blocked:3d} bloqueadas")
