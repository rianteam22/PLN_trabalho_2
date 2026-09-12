from __future__ import annotations

import argparse
import json
import logging
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import stats

log = logging.getLogger(__name__)

INDEX = Path(__file__).parent / "index.html"
INTERVALO_SSE = 2.0


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, formato: str, *args) -> None:
        log.debug(formato, *args)

    def _envia(self, corpo: bytes, tipo: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", tipo)
        self.send_header("Content-Length", str(len(corpo)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(corpo)

    def do_GET(self) -> None:
        rota = self.path.split("?")[0]
        if rota in ("/", "/index.html"):
            self._envia(INDEX.read_bytes(), "text/html; charset=utf-8")
        elif rota == "/api/status":
            corpo = json.dumps(stats.snapshot(), ensure_ascii=False).encode()
            self._envia(corpo, "application/json; charset=utf-8")
        elif rota == "/api/eventos":
            self._sse()
        else:
            self._envia(b"nao encontrado", "text/plain; charset=utf-8", 404)

    def _sse(self) -> None:
        """Server-sent events: empurra o retrato periodicamente."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        try:
            while True:
                dados = json.dumps(stats.snapshot(), ensure_ascii=False)
                self.wfile.write(f"data: {dados}\n\n".encode())
                self.wfile.flush()
                time.sleep(INTERVALO_SSE)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Painel ao vivo do pipeline BDTD.")
    ap.add_argument("--porta", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--sem-navegador", action="store_true")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    servidor = ThreadingHTTPServer((args.host, args.porta), Handler)
    servidor.daemon_threads = True

    url = f"http://{args.host}:{args.porta}"
    print(f"painel em {url}   (Ctrl+C para sair)")
    if not args.sem_navegador:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        print("\nencerrando")
    finally:
        servidor.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
