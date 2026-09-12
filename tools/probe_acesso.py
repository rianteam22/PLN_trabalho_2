from __future__ import annotations

import argparse
import socket
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ALVO = "bdtd.ibict.br"
CONTROLES = ["www.ibict.br", "example.com"]

UA = {"User-Agent": "PLN-trabalho2/1.0 (pesquisa academica; preparacao de dados)"}

DESAFIO = "Verificando conex"

CAMINHOS = [
    ("API busca", "https://bdtd.ibict.br/vufind/api/v1/search?lookfor=economia&limit=1",
     lambda c: '"resultCount"' in c),
    ("API record",
     "https://bdtd.ibict.br/vufind/api/v1/record?id=UNITAU_394906e0a1d795b2a8f48b59788489b6",
     lambda c: '"records"' in c),
    ("HTML busca", "https://bdtd.ibict.br/vufind/Search/Results?lookfor=economia",
     lambda c: "<html" in c.lower() and DESAFIO not in c),
    ("OAI-PMH", "https://bdtd.ibict.br/vufind/OAI/Server?verb=Identify",
     lambda c: "OAI-PMH" in c),
]


def tcp(host: str, porta: int = 443, timeout: float = 8.0) -> tuple[bool, float, str]:
    t0 = time.time()
    try:
        with socket.create_connection((host, porta), timeout=timeout):
            return True, time.time() - t0, "ok"
    except Exception as e:
        return False, time.time() - t0, type(e).__name__


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rodadas", type=int, default=6)
    ap.add_argument("--espera", type=float, default=20.0)
    args = ap.parse_args()

    print(f"fase 1 - {args.rodadas} conexoes TCP a {ALVO}, {args.espera:.0f}s entre elas\n")
    ok = 0
    for i in range(1, args.rodadas + 1):
        vivo, dt, motivo = tcp(ALVO)
        ok += vivo
        print(f"  [{i}/{args.rodadas}] {ALVO:16} {'CONECTOU' if vivo else 'FALHOU  '} "
              f"{dt:5.2f}s  {motivo}")
        if i < args.rodadas:
            time.sleep(args.espera)

    print(f"\n  -> {ok}/{args.rodadas} conexoes bem-sucedidas")

    print("\ncontroles (a nossa rede esta boa?)")
    for h in CONTROLES:
        vivo, dt, motivo = tcp(h)
        print(f"  {h:16} {'CONECTOU' if vivo else 'FALHOU  '} {dt:5.2f}s  {motivo}")

    if ok < args.rodadas:
        print(f"\nVEREDITO: ainda bloqueado ({args.rodadas - ok} de {args.rodadas} falharam).")
        print("Nao subir coleta. O criterio e 100% das rodadas passando.")
        return 2

    print("\nfase 2 - TCP passou em todas. Testando quais caminhos respondem HTTP.\n")
    import requests
    abertos = []
    for nome, url, valida in CAMINHOS:
        t0 = time.time()
        try:
            r = requests.get(url, timeout=25, headers=UA)
            corpo = r.text
            if DESAFIO in corpo:
                estado = "DESAFIO ANTI-BOT"
            elif valida(corpo):
                estado = "OK (recurso real)"
                abertos.append(nome)
            else:
                estado = "200, conteudo inesperado"
            print(f"  {nome:12} HTTP {r.status_code}  {time.time()-t0:5.2f}s  "
                  f"{len(r.content):>7,} bytes  {estado}")
        except Exception as e:
            print(f"  {nome:12} FALHOU    {time.time()-t0:5.2f}s  {type(e).__name__}")
        time.sleep(args.espera)

    if not abertos:
        print()
        print("VEREDITO: host acessivel, mas nenhum caminho entrega o recurso.")
        return 2

    print()
    print(f"VEREDITO: caminhos abertos -> {', '.join(abertos)}")
    print("Retomar com --rps 0.25 e orcamento curto, observando o primeiro lote.")
    print()
    print("Os caminhos marcados DESAFIO ANTI-BOT ficam de fora por decisao, nao")
    print("por impossibilidade: o cookie e trivial de replicar e se chama")
    print("'verified_human'. Seta-lo num script e mentir para passar por um")
    print("controle de um servico publico. Ver docs/PLANO.md.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
