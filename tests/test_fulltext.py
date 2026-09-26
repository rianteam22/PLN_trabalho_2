from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.crawler import resolvers
from src.crawler.fetch_fulltext import intercala


DSPACE = """
<html><head>
  <meta name="citation_title" content="Uma tese">
  <meta name="citation_pdf_url" content="https://ri.exemplo.br/bitstream/1/2/tese.pdf">
</head><body>
  <a href="/bitstream/1/3/ficha_catalografica.pdf">Ficha</a>
  <a href="/bitstream/1/2/tese.pdf">Texto completo</a>
</body></html>
"""

SEM_META = """
<html><body>
  <a href="/bitstream/123/1/termo_de_autorizacao.pdf">Autorizacao</a>
  <a href="/bitstream/123/2/dissertacao.pdf">Dissertacao</a>
</body></html>
"""

SO_HREF = """
<html><body>
  <a href="arquivos/trabalho_final.pdf">Baixar</a>
  <a href="/sobre">Sobre</a>
</body></html>
"""

SPA = '<html><head><title>DSpace</title></head><body><ds-app></ds-app></body></html>'

NADA = '<html><body><p>Registro sem arquivo depositado.</p></body></html>'


def test_meta_do_scholar_vence():
    """``citation_pdf_url`` é o repositório declarando o arquivo principal."""
    c = resolvers.melhor(DSPACE, "https://ri.exemplo.br/handle/1/2")
    assert c is not None
    assert c.origem == "citation_pdf_url"
    assert c.url.endswith("/tese.pdf")
    print("  meta do scholar vence:", c.origem)


def test_ficha_catalografica_nao_e_escolhida():
    """Sem a meta tag, dois bitstreams competem; o ruído tem de perder."""
    c = resolvers.melhor(SEM_META, "https://ri.exemplo.br/handle/123")
    assert c is not None, "deveria achar algum bitstream"
    assert "dissertacao" in c.url, f"escolheu o arquivo errado: {c.url}"
    assert c.origem == "bitstream"
    print("  ruido rebaixado, escolhido:", c.url.rsplit("/", 1)[-1])


def test_href_relativo_resolve_contra_url_final():
    """``hdl.handle.net`` redireciona; caminho relativo tem de seguir o destino."""
    c = resolvers.melhor(SO_HREF, "https://repositorio.ufx.br/itens/55")
    assert c is not None
    assert c.url == "https://repositorio.ufx.br/itens/arquivos/trabalho_final.pdf", c.url
    assert c.origem == "href_pdf"
    print("  relativo resolvido:", c.url)


def test_spa_e_reconhecida_como_spa():
    """Casca de Angular não é 'sem PDF'; é 'HTML não serve aqui'."""
    assert resolvers.melhor(SPA, "https://ri.exemplo.br/entities/1") is None
    assert resolvers.parece_spa(SPA)
    assert not resolvers.parece_spa(NADA)
    print("  spa distinguida de pagina sem arquivo")


def test_pagina_sem_arquivo():
    assert resolvers.melhor(NADA, "https://ri.exemplo.br/handle/9") is None
    print("  pagina sem arquivo devolve None")


def test_fila_alterna_entre_hosts():
    """A fila não pode esgotar um repositório antes de tocar no próximo."""
    docs = ([{"id": f"a{i}", "urls": ["https://ufsc.br/x"]} for i in range(10)]
            + [{"id": f"b{i}", "urls": ["https://unb.br/x"]} for i in range(10)]
            + [{"id": f"c{i}", "urls": ["https://ufpe.br/x"]} for i in range(10)])
    fila = intercala(docs, por_host=3)

    assert len(fila) == 9, f"teto por host nao aplicado: {len(fila)}"
    hosts = [d["id"][0] for d in fila]
    assert hosts[:3] == ["a", "b", "c"], f"nao alternou: {hosts}"
    for letra in "abc":
        assert hosts.count(letra) == 3
    print("  fila alternada:", "".join(hosts))


def test_documento_sem_url_fica_de_fora():
    docs = [{"id": "x", "urls": []}, {"id": "y", "urls": ["https://ufv.br/a"]}]
    fila = intercala(docs, por_host=5)
    assert [d["id"] for d in fila] == ["y"]
    print("  documento sem url nao entra na fila")


SPA_SEM_DS_APP = ("<html><head><script src=a.js></script><script src=b.js></script>"
                  "<script>var x=1</script></head><body><div id=root></div>"
                  "<p>Carregando</p></body></html>")


def test_spa_sem_marca_de_dspace_e_reconhecida():
    """A FGV devolve 200 com scripts e zero menção a arquivo. É casca."""
    assert resolvers.parece_spa(SPA_SEM_DS_APP)
    assert not resolvers.parece_spa(SEM_META), "pagina com bitstream nao e casca"
    print("  casca sem <ds-app> reconhecida")


class _RespostaFalsa:
    def __init__(self, texto="", status=200, url="https://r.br/i/1"):
        self.text, self.status_code, self.url = texto, status, url

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests
            exc = requests.HTTPError(f"HTTP {self.status_code}")
            exc.response = self
            raise exc


class _SessaoFalsa:
    def __init__(self, resposta):
        self._r = resposta

    def get(self, url, **kw):
        if callable(self._r):
            return self._r(url)
        return self._r


class _CortesiaFalsa:
    def espera_vez(self, url):
        pass

    def marca(self, url):
        pass

    def permitido(self, url):
        return True


def test_repositorio_fora_do_ar_nao_vira_sem_link():
    """Um ``522`` é servidor caído, não documento sem PDF."""
    from src.crawler.fetch_fulltext import DEFINITIVOS, processa

    doc = {"id": "z", "urls": ["https://caiu.br/handle/1"]}
    res = processa(doc, _SessaoFalsa(_RespostaFalsa(status=522)), _CortesiaFalsa(),
                   tamanho_max=10_000_000)

    assert res.estado == "pagina_falhou", res.estado
    assert res.detalhe.get("http") == 522, res.detalhe
    assert res.estado not in DEFINITIVOS, "tem de voltar para a fila"
    print("  522 ->", res.estado, "(volta para a fila)")


def test_pagina_que_abriu_e_nao_tem_arquivo_e_definitiva():
    """Se a página respondeu e não cita arquivo, aí sim é ``sem_link``."""
    from src.crawler.fetch_fulltext import DEFINITIVOS, processa

    doc = {"id": "w", "urls": ["https://r.br/handle/9"]}
    res = processa(doc, _SessaoFalsa(_RespostaFalsa(NADA)), _CortesiaFalsa(),
                   tamanho_max=10_000_000)

    assert res.estado == "sem_link", res.estado
    assert res.estado in DEFINITIVOS
    print("  pagina sem arquivo ->", res.estado, "(definitivo)")


def test_robots_bloqueado_nao_baixa():
    from src.crawler.fetch_fulltext import processa

    class Nega(_CortesiaFalsa):
        def permitido(self, url):
            return False

    res = processa({"id": "r", "urls": ["https://x.br/i/1"]},
                   _SessaoFalsa(_RespostaFalsa(DSPACE)), Nega(), tamanho_max=1)
    assert res.estado == "robots"
    print("  robots respeitado antes de qualquer download")


def test_handle_separado_por_prefixo():
    from src.crawler.fetch_fulltext import _faixa
    fgv = {"urls": ["http://hdl.handle.net/10438/123"]}
    ufmg = {"urls": ["https://hdl.handle.net/1843/BUBD-9"]}
    usp = {"urls": ["https://www.teses.usp.br/teses/x"]}
    assert _faixa(fgv) == "hdl.handle.net/10438"
    assert _faixa(ufmg) == "hdl.handle.net/1843"
    assert _faixa(usp) == "www.teses.usp.br"
    print("  handle dividido por prefixo: fgv e ufmg em filas distintas")
