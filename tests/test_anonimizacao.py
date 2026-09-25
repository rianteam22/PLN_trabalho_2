from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.processed.anonimizacao import Anonimizador, auditoria_nomes


def _anon(dir_pii=None):
    return Anonimizador(Path(dir_pii or tempfile.mkdtemp()), chave=b"teste")


def test_nome_com_acento_diferente_do_metadado():
    capa = "MESTRADO EM CIÊNCIAS CONTÁBEIS \n \n \nJOSÉ LUIZ PEREIRA \n \n \nA IMPORTÂNCIA"
    saida, _ = _anon().limpa_texto(capa, {"PEREIRA, Jose Luiz": "AUTOR"})
    assert "PEREIRA" not in saida and "[AUTOR_" in saida, saida
    assert "A IMPORTÂNCIA" in saida


def test_nome_quebrado_em_linhas_e_forma_abreviada():
    a = _anon()
    saida, _ = a.limpa_texto("Tamira Alessandra\nBarbosa Fernandes Leal",
                             {"Leal, Tamira Alessandra Barbosa Fernandes": "AUTOR"})
    assert "Tamira" not in saida, saida
    saida, _ = a.limpa_texto("Autora: Wanessa Nascimento. Orientador",
                             {"Nascimento, Wanessa da Costa": "AUTOR"})
    assert "Wanessa" not in saida and "Orientador" in saida, saida


def test_referencia_com_iniciais():
    saida, _ = _anon().limpa_texto("Ver PEREIRA, J. L. (2010) e PEREIRA, José (2012).",
                                   {"PEREIRA, Jose Luiz": "AUTOR"})
    assert "PEREIRA" not in saida, saida
    assert "(2010)" in saida and "(2012)" in saida


def test_banca_com_titulo_sem_metadado():
    folha = ("PROF. DR. FARNKLIN MARTINS PEREIRA PAMPLONA \nExaminador Externo\n"
             "Agradeço a Farnklin Pamplona pelas sugestões.")
    saida, _ = _anon().limpa_texto(folha, {}, titulados=True)
    assert "FARNKLIN" not in saida and "Farnklin" not in saida, saida
    assert "Examinador Externo" in saida and "[PESSOA_" in saida


def test_cargo_depois_do_nome_nao_e_engolido():
    saida, _ = _anon().limpa_texto("Profa. Dra. Maria Clara Souza Orientadora", {},
                                   titulados=True)
    assert saida.endswith("Orientadora") and "Maria" not in saida, saida


def test_palavra_comum_minuscula_nao_e_nome():
    saida, _ = _anon().limpa_texto("um servidor leal ao governo e a tamira rural",
                                   {"Leal, Tamira": "AUTOR"})
    assert saida == "um servidor leal ao governo e a tamira rural", saida


def test_telefone_real_e_numeros_de_tabela():
    texto = ("Contato: (31) 9965 3280, Tel.: 55 3221-8963, celular 99947-1404. "
             "PIB 21.74044618 no periodo 31 1970-1991 e 36 1970 1975.")
    saida, achados = _anon().limpa_texto(texto, {})
    assert achados["telefone"] == 3, (achados, saida)
    assert "Tel.: [TELEFONE_" in saida
    for dado in ("21.74044618", "31 1970-1991", "36 1970 1975"):
        assert dado in saida, saida


def test_rotulo_longo_evita_colisao():
    a = _anon()
    rotulos = {a.rotulo("autor", f"Pessoa Numero {i}") for i in range(20000)}
    assert len(rotulos) == 20000


def test_vault_acumula_entre_etapas():
    pasta = tempfile.mkdtemp()
    a = _anon(pasta)
    a.rotulo("autor", "Fulano de Tal")
    a.salva_vault(recomeca=True)
    b = _anon(pasta)
    b.rotulo("PESSOA", "Beltrano da Silva")
    b.salva_vault()
    mapa = json.loads((Path(pasta) / "vault.json").read_text(encoding="utf-8"))["mapa"]
    assert {e["valor"] for e in mapa.values()} == {"fulano de tal", "beltrano da silva"}


def test_auditoria_encontra_nome_residual():
    assert auditoria_nomes("capa JOSÉ LUIZ PEREIRA", ["PEREIRA, Jose Luiz"])
    assert not auditoria_nomes("capa [AUTOR_abc]", ["PEREIRA, Jose Luiz"])


def test_nome_exato_com_minuscula_no_meio():
    saida, _ = _anon().limpa_texto("Nome do Autor: Diego carvalho do Nascimento \n",
                                   {"NASCIMENTO, Diego Carvalho do": "AUTOR"})
    assert "Diego" not in saida, saida


def test_duas_pessoas_ligadas_por_e():
    texto = "em especial à professora Verônica Angélica e Janaína Siegler Moraes, contribuindo"
    saida, _ = _anon().limpa_texto(texto, {"Moraes, Janaína Siegler": "ORIENTADOR"},
                                   titulados=True)
    assert "Verônica" not in saida and "Janaína" not in saida, saida
    assert "[PESSOA_" in saida and "[ORIENTADOR_" in saida
