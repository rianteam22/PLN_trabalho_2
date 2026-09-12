import time

import requests

URL = "https://bdtd.ibict.br/vufind/api/v1/search"
BASE = {"lookfor": "economia", "type": "AllFields", "limit": 0}
TOP = ["USP", "UNB", "UFSC", "FGV", "UFRGS", "UNICAMP"]


def pedir(label: str, params: dict, pausa: float = 8) -> int | None:
    s = requests.Session()
    s.headers.update({"User-Agent": "PLN-Trabalho2-Crawler/1.0 (pesquisa academica)",
                      "Accept": "application/json"})
    try:
        r = s.get(URL, params=params, timeout=60)
    except Exception as exc:
        print(f"  {label:<46} EXCECAO {type(exc).__name__}", flush=True)
        return None
    n = None
    if r.status_code == 200:
        try:
            n = r.json().get("resultCount")
        except Exception:
            pass
    print(f"  {label:<46} HTTP {r.status_code}" + (f"  -> {n}" if n is not None else ""),
          flush=True)
    time.sleep(pausa)
    return n


if __name__ == "__main__":
    print("=== 1. onde esta o corte de negacoes? ===", flush=True)
    for k in (1, 2, 3, 4, 5):
        pedir(f"{k} negacao(oes)",
              {**BASE, "filter[]": [f'-institution:"{v}"' for v in TOP[:k]]})

    print("\n=== 2. sintaxes alternativas para a mesma ideia ===", flush=True)
    pedir('OR positivo: institution:("USP" OR "UNB")',
          {**BASE, "filter[]": 'institution:("USP" OR "UNB")'})
    pedir('OR positivo com 6 valores',
          {**BASE, "filter[]": 'institution:(' + " OR ".join(f'"{v}"' for v in TOP) + ')'})
    pedir('NOT dentro do campo: institution:(NOT "USP")',
          {**BASE, "filter[]": 'institution:(NOT "USP")'})
    pedir('negacao sem aspas: -institution:USP',
          {**BASE, "filter[]": "-institution:USP"})
    pedir('duas negacoes sem aspas',
          {**BASE, "filter[]": ["-institution:USP", "-institution:UNB"]})
    pedir('negacao agrupada: -institution:("USP" OR "UNB")',
          {**BASE, "filter[]": '-institution:("USP" OR "UNB")'})
    pedir('negacao agrupada com 6 valores',
          {**BASE, "filter[]": '-institution:(' + " OR ".join(f'"{v}"' for v in TOP) + ')'})

    print("\n=== 3. da para listar TODAS as instituicoes por outra via? ===", flush=True)
    s = requests.Session()
    s.headers.update({"User-Agent": "PLN-Trabalho2-Crawler/1.0 (pesquisa academica)"})
    for nome, url, params in [
        ("OAI-PMH ListSets", "https://bdtd.ibict.br/vufind/OAI/Server",
         {"verb": "ListSets"}),
        ("pagina de busca avancada", "https://bdtd.ibict.br/vufind/Search/Advanced", {}),
    ]:
        try:
            r = s.get(url, params=params, timeout=60)
            corpo = r.text
            print(f"  {nome:<30} HTTP {r.status_code}  {len(corpo)} bytes", flush=True)
            if r.status_code == 200:
                import re
                if "ListSets" in nome:
                    specs = re.findall(r"<setSpec>([^<]+)</setSpec>", corpo)
                    print(f"     {len(specs)} sets; exemplos: {specs[:8]}", flush=True)
                else:
                    opts = re.findall(r'name="filter\[\]"[^>]*value="institution:([^"]+)"', corpo)
                    opts = opts or re.findall(r'value="institution:&quot;([^&]+)&quot;"', corpo)
                    print(f"     {len(opts)} instituicoes no formulario; "
                          f"exemplos: {opts[:8]}", flush=True)
        except Exception as exc:
            print(f"  {nome:<30} EXCECAO {type(exc).__name__}", flush=True)
        time.sleep(5)
