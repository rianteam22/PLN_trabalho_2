import time

import requests

URL = "https://bdtd.ibict.br/vufind/api/v1/search"
INTERVALO = 60
MAX_MIN = 45


def sonda() -> int:
    s = requests.Session()
    s.headers.update({"User-Agent": "PLN-Trabalho2-Crawler/1.0 (pesquisa academica)",
                      "Accept": "application/json"})
    try:
        return s.get(URL, params={"lookfor": "economia", "type": "AllFields", "limit": 0},
                     timeout=45).status_code
    except Exception:
        return -1


if __name__ == "__main__":
    t0 = time.time()
    print("sondando 1 req/min ate destravar...", flush=True)
    for minuto in range(MAX_MIN):
        code = sonda()
        el = (time.time() - t0) / 60
        print(f"  t+{el:5.1f} min -> HTTP {code}", flush=True)
        if code == 200:
            print(f"\nDESBLOQUEADO apos {el:.1f} minutos", flush=True)
            time.sleep(5)
            seguidas = sum(1 for _ in range(5) if (time.sleep(2) or sonda()) == 200)
            print(f"confirmacao: {seguidas}/5 requisicoes seguidas OK", flush=True)
            break
        time.sleep(INTERVALO)
    else:
        print(f"\nainda bloqueado apos {MAX_MIN} minutos", flush=True)
