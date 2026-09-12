import time

import requests

URL = "https://bdtd.ibict.br/vufind/api/v1/search"
BASE = {"lookfor": "economia", "type": "AllFields", "limit": 0}

TOP30 = ["USP", "UNB", "UFSC", "FGV", "UFRGS", "UNICAMP", "UNESP", "UFC", "UFPE",
         "UFPR", "UFMG", "UFRJ", "UFBA", "UFPB", "UFG", "UFV", "UFU", "UFF",
         "PUC_SP", "PUC_RIO", "UFS", "UFPA", "UFAM", "UNISINOS", "UFSM",
         "UFRN", "UEL", "UFLA", "UFMS", "UFPEL"]


def uma(label: str, params: dict) -> int:
    s = requests.Session()
    s.headers.update({"User-Agent": "PLN-Trabalho2-Crawler/1.0 (pesquisa academica)",
                      "Accept": "application/json"})
    try:
        r = s.get(URL, params=params, timeout=60)
    except Exception as exc:
        print(f"  {label:<42} EXCECAO {type(exc).__name__}", flush=True)
        return -1
    extra = ""
    if r.status_code == 200:
        try:
            extra = f"resultCount={r.json().get('resultCount')}"
        except Exception:
            extra = "(corpo nao-JSON)"
    print(f"  {label:<42} HTTP {r.status_code}  {extra}", flush=True)
    return r.status_code


if __name__ == "__main__":
    negacoes = [f'-institution:"{v}"' for v in TOP30]
    casos = [
        ("1 filtro simples",
         {**BASE, "filter[]": 'format:"masterThesis"'}),
        ("2 filtros + intervalo",
         {**BASE, "filter[]": ['format:"masterThesis"', "publishDate:[2020 TO 2020]"]}),
        ("faceta simples",
         {**BASE, "facet[]": "institution"}),
        ("5 negacoes",
         {**BASE, "filter[]": negacoes[:5]}),
        ("15 negacoes",
         {**BASE, "filter[]": negacoes[:15]}),
        ("30 negacoes",
         {**BASE, "filter[]": negacoes}),
        ("30 negacoes + faceta  <-- o do planejador",
         {**BASE, "filter[]": negacoes, "facet[]": "institution"}),
        ("30 negacoes + faceta + ano + formato",
         {**BASE, "facet[]": "institution",
          "filter[]": ['format:"masterThesis"', "publishDate:[2020 TO 2020]", *negacoes]}),
    ]

    print("uma requisicao por formato, 20s de folga entre elas\n", flush=True)
    time.sleep(30)
    for label, params in casos:
        uma(label, params)
        time.sleep(20)
