import time

import requests

URL = "https://bdtd.ibict.br/vufind/api/v1/search"
CELULA = ['format:"masterThesis"', "publishDate:[2024 TO 2024]"]


def buscar(sort: str, page: int = 1, limit: int = 20):
    s = requests.Session()
    s.headers.update({"User-Agent": "PLN-Trabalho2-Crawler/1.0 (pesquisa academica)",
                      "Accept": "application/json"})
    r = s.get(URL, params={"lookfor": "economia", "type": "AllFields", "limit": limit,
                           "page": page, "sort": sort, "filter[]": CELULA,
                           "field[]": "id"}, timeout=60)
    if r.status_code != 200:
        return r.status_code, None, []
    d = r.json()
    return 200, d.get("resultCount"), [x["id"] for x in d.get("records", [])]


if __name__ == "__main__":
    print("celula de teste: masterThesis + 2024\n")
    print("=== quais valores de sort a API aceita? ===")
    aceitos = {}
    for sort in ["relevance", "year", "year asc", "yearasc", "title", "author",
                 "callnumber", "publishDateSort asc", "publishDateSort desc", "id asc"]:
        code, n, ids = buscar(sort)
        marca = f"{n} resultados, 1o id {ids[0][:32]}" if ids else f"HTTP {code}"
        print(f"  sort={sort!r:<24} {marca}")
        if ids:
            aceitos[sort] = ids
        time.sleep(6)

    print("\n=== quais pares dao ordens realmente OPOSTAS? ===")
    base = aceitos.get("year")
    if not base:
        print("  'year' nao retornou nada; abortando")
        raise SystemExit(1)
    for sort, ids in aceitos.items():
        if sort == "year":
            continue
        comum = len(set(ids) & set(base))
        print(f"  year x {sort!r:<24} {comum}/20 ids em comum no topo"
              f"{'   <-- ordem oposta' if comum == 0 else ''}")

    print("\n=== teste decisivo: a ordem invertida alcanca o FIM da particao? ===")
    for sort in aceitos:
        code, n, ids = buscar(sort, page=50, limit=20)
        print(f"  sort={sort!r:<24} pagina 50 -> 1o id {ids[0][:32] if ids else code}")
        time.sleep(6)
