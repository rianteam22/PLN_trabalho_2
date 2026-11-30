"""Funções comuns aos seis notebooks do Trabalho Final (PLN, UFPI, 2026.2).

As assinaturas seguem tra_final/planejamento/README.md, seção 4. No topo só entram biblioteca padrão,
numpy e torch. transformers, peft e bitsandbytes são importados dentro das funções que os usam, pois
Q5 e Q6 não instalam peft.
"""
import gzip
import itertools
import json
import math
import re
import sqlite3
import time
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

INSTRUCAO = 'Responda em português com base apenas na entrada.'
MOLDE_Q2 = '### Instrução:\n{}\n{}\n\n### Entrada:\n{}\n\n### Resposta:\n'
PROJECOES = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']
REGRAS_RAG = ('Use só os trechos numerados da entrada e cite cada trecho usado como [n]. '
              'Se a resposta não estiver nos trechos, responda apenas: Não encontrei a resposta no acervo.')
REGRAS_SEM_RAG = 'Responda em português. Se não souber a resposta, responda apenas: Não sei.'
# Lista curta de src/curated/bm25.py, já sem acentos.
STOPWORDS = frozenset("""
a o as os um uma de do da dos das em no na nos nas por para com sem sob sobre e ou que se ao aos
mais menos como quando onde qual quais este esta estes estas esse essa isso aquilo seu sua seus suas
foi ser sao entre apos ate the of and to in that for with this was were are is be by on at as from it its
""".split())


def _disp(modelo):
    return next(modelo.parameters()).device


def _ids(tok, texto):
    return tok(texto, add_special_tokens=False).input_ids


def _sem_acento(texto):
    return ''.join(c for c in unicodedata.normalize('NFKD', texto) if not unicodedata.combining(c))


# Modelos

def carregar(nome, dtype=torch.float16, nf4=False):
    """Devolve (modelo, tok) de um repositório do Hugging Face ou de uma pasta gravada por treinar.

    Pasta com adapter_config.json: carrega a base registrada no adaptador e aplica o adaptador sem
    mesclar. nf4: NF4 com quantização dupla e cálculo em dtype (bitsandbytes, só Q3 e Q4).
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer
    adaptador = Path(nome) / 'adapter_config.json'
    if adaptador.exists():
        from peft import PeftModel
        base = json.loads(adaptador.read_text(encoding='utf-8'))['base_model_name_or_path']
        modelo, tok = carregar(base, dtype, nf4)
        return PeftModel.from_pretrained(modelo, str(nome)), tok
    extra = {}
    if nf4:
        from transformers import BitsAndBytesConfig
        extra['quantization_config'] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype)
    disp = 'cuda' if torch.cuda.is_available() else 'cpu'
    modelo = AutoModelForCausalLM.from_pretrained(nome, dtype=dtype, device_map=disp, **extra)
    tok = AutoTokenizer.from_pretrained(nome)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    print(f'{nome}: {dtype}{" em NF4" if nf4 else ""}, {modelo.get_memory_footprint() / 2**30:.2f} GiB em {disp}')
    return modelo, tok


def _mensagem(pergunta, entrada):
    """Conteúdo do usuário no molde 'chat'. Sem entrada (Q5 sem RAG), só a pergunta."""
    return f'{INSTRUCAO}\n{pergunta}\n\nEntrada:\n{entrada}' if entrada else pergunta


def formatar(tok, molde, pergunta, entrada, resposta=None, exemplos=()):
    """Devolve (ids_prompt, ids_resposta) no molde 'q2' (SFT da Q2) ou 'chat' (chat template).

    A resposta é tokenizada sozinha, com o EOS do tokenizador no fim, e por isso tem os mesmos ids de
    texto nos dois moldes. exemplos: tuplas (pergunta, entrada, resposta) antes do prompt (3-shot).
    """
    if molde == 'q2':
        blocos = [MOLDE_Q2.format(INSTRUCAO, p, e) + r + '\n\n' for p, e, r in exemplos]
        prompt = ''.join(blocos) + MOLDE_Q2.format(INSTRUCAO, pergunta, entrada)
    elif molde == 'chat':
        msgs = []
        for p, e, r in exemplos:
            msgs += [{'role': 'user', 'content': _mensagem(p, e)}, {'role': 'assistant', 'content': r}]
        msgs.append({'role': 'user', 'content': _mensagem(pergunta, entrada)})
        # Com tokenize=False o transformers 5 devolve str (com tokenize=True viria um BatchEncoding).
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)
    else:
        raise ValueError(f'molde desconhecido: {molde}')
    ids_resposta = [] if resposta is None else _ids(tok, resposta) + [tok.eos_token_id]
    return _ids(tok, prompt), ids_resposta


@torch.no_grad()
def nll_acertos(modelo, ids, mascara):
    """Devolve (soma_nll, n_tokens, acertos) das posições t com mascara[t], previstas pelos logits de t-1."""
    modelo.eval()
    ids = torch.as_tensor(ids).to(_disp(modelo), torch.long).view(1, -1)
    m = torch.as_tensor(mascara).to(ids.device, torch.bool)[1:]
    logits = modelo(input_ids=ids, use_cache=False).logits[0, :-1][m].float()
    alvo = ids[0, 1:][m]
    soma = F.cross_entropy(logits, alvo, reduction='sum').item()
    return soma, int(m.sum()), int((logits.argmax(-1) == alvo).sum())


# Treino

def _lote(exemplos, disp):
    """Preenche à direita. Labels -100 fora da resposta. Extras 2D [len(ids_resposta), k] vão para
    [B, T, k], alinhados como os labels (posição do token previsto), com -1 fora da resposta."""
    T = max(len(e['ids_prompt']) + len(e['ids_resposta']) for e in exemplos)
    B = len(exemplos)
    # O valor do pad é indiferente: atenção 0, label -100 e preenchimento à direita.
    lote = {'input_ids': torch.zeros(B, T, dtype=torch.long),
            'attention_mask': torch.zeros(B, T, dtype=torch.long),
            'labels': torch.full((B, T), -100, dtype=torch.long)}
    extras = [k for k, v in exemplos[0].items() if k not in ('ids_prompt', 'ids_resposta') and np.ndim(v) == 2]
    for k in extras:
        v = torch.as_tensor(np.asarray(exemplos[0][k]))
        lote[k] = torch.full((B, T, v.shape[1]), -1, dtype=torch.float32 if v.is_floating_point() else torch.long)
    for i, e in enumerate(exemplos):
        p, r = len(e['ids_prompt']), len(e['ids_resposta'])
        lote['input_ids'][i, :p + r] = torch.as_tensor(list(e['ids_prompt']) + list(e['ids_resposta']))
        lote['attention_mask'][i, :p + r] = 1
        lote['labels'][i, p:p + r] = lote['input_ids'][i, p:p + r]
        for k in extras:
            lote[k][i, p:p + r] = torch.as_tensor(np.asarray(e[k])).to(lote[k].dtype)
    return {k: v.to(disp) for k, v in lote.items()}


def _ce(logits, labels, reducao='mean'):
    """Entropia cruzada em float32: os logits de t preveem o label de t + 1. Só as posições com label
    diferente de -100 passam para float32 (o prompt fica de fora, o que poupa memória)."""
    m = labels[:, 1:] != -100
    return F.cross_entropy(logits[:, :-1][m].float(), labels[:, 1:][m], reduction=reducao)


def _meia(cfg):
    """dtype do autocast: bf16 em 'bf16' e fp16 em 'fp16' (em 'fp32' o autocast fica desligado)."""
    return torch.bfloat16 if cfg['precisao'] == 'bf16' else torch.float16


@torch.no_grad()
def _valida(modelo, exemplos, cfg, misto):
    """Entropia cruzada por token (média ponderada) no conjunto de validação."""
    modelo.eval()
    soma = n = 0
    for i in range(0, len(exemplos), cfg['lote']):
        lote = _lote(exemplos[i:i + cfg['lote']], _disp(modelo))
        with torch.autocast('cuda', dtype=_meia(cfg), enabled=misto):
            logits = modelo(input_ids=lote['input_ids'], attention_mask=lote['attention_mask'], use_cache=False).logits
        soma += _ce(logits, lote['labels'], 'sum').item()
        del logits  # libera os logits antes do forward seguinte
        n += int((lote['labels'][:, 1:] != -100).sum())
    modelo.train()
    return soma / n


def _prepara(modelo, metodo, cfg):
    """Gradient checkpointing e, no LoRA e no QLoRA, adaptador em fp32 nas 7 projeções."""
    modelo.gradient_checkpointing_enable()
    if metodo == 'completo':
        return modelo
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    if metodo == 'qlora':
        # Mesmo checkpointing do LoRA (padrão do transformers 5), sem o use_reentrant implícito do torch.
        modelo = prepare_model_for_kbit_training(modelo, gradient_checkpointing_kwargs={'use_reentrant': False})
    modelo.enable_input_require_grads()
    # autocast_adapter_dtype passa o adaptador de fp16 ou bf16 para fp32 (a base fica como está).
    return get_peft_model(modelo, LoraConfig(r=cfg['r'], lora_alpha=cfg['alfa'], lora_dropout=cfg['dropout'],
                                             target_modules=PROJECOES, task_type='CAUSAL_LM'),
                          autocast_adapter_dtype=True)


def treinar(modelo, dados, metodo, cfg, perda=None):
    """Treina com AdamW, cosseno com aquecimento e acúmulo até cfg['lote_efetivo'].

    Devolve o modelo (PeftModel no LoRA) com os melhores pesos pela perda de validação, grava-o em
    cfg['saida'] (adaptador, ou modelo inteiro em fp16 com o tokenizador) e grava custo.json.
    perda(saida, lote) devolve a média por token do micro-lote (padrão: entropia cruzada fora das posições
    -100). No acúmulo cada micro-lote pesa pelos seus tokens com label, e o passo usa a média por token
    do lote efetivo, qualquer que seja o micro-lote. Completo ou 'fp32' exigem pesos em fp32. No LoRA o
    adaptador entra no próprio objeto recebido, que deixa de ser a base. No QLoRA, o modelo devolvido
    fica com as partes fora do NF4 em fp32 (prepare_model_for_kbit_training), e a recarga da pasta as
    traz no dtype pedido. cfg['clip'] (1,0) e cfg['decaimento'] (0,01) são opcionais. cfg['precisao']: 'fp16'
    (autocast em fp16 com escala de perda), 'bf16' (autocast em bf16, sem escala, para GPU com bf16 nativo)
    ou 'fp32'.
    """
    from transformers import AutoTokenizer, get_cosine_schedule_with_warmup
    assert metodo in ('completo', 'lora', 'qlora') and cfg['precisao'] in ('fp16', 'bf16', 'fp32'), (metodo, cfg['precisao'])
    assert cfg['lote_efetivo'] % cfg['lote'] == 0, 'lote_efetivo precisa ser múltiplo de lote'
    # Um segundo LoRA no mesmo objeto reiniciaria o adaptador 'default' em silêncio.
    assert not any('lora_' in n for n, _ in modelo.named_parameters()), 'o modelo já tem adaptador: carregue a base de novo'
    misto = cfg['precisao'] != 'fp32'
    if metodo == 'completo' or not misto:  # no NF4 os pesos quantizados são inteiros e ficam de fora
        assert all(p.dtype == torch.float32 for p in modelo.parameters() if p.is_floating_point()), (
            f'{metodo} em {cfg["precisao"]} exige pesos em fp32: carregar(..., dtype=torch.float32)')
    cfg = {'clip': 1.0, 'decaimento': 0.01, **cfg}
    treino, validacao = dados['treino'], dados['validacao']
    maior = max(len(e['ids_prompt']) + len(e['ids_resposta']) for e in treino + validacao)
    assert maior <= cfg['max_length'], f'exemplo com {maior} tokens acima de max_length={cfg["max_length"]}'
    saida = Path(cfg['saida'])
    saida.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg['semente'])
    base = modelo.name_or_path
    modelo = _prepara(modelo, metodo, cfg)
    modelo.train()
    params = [p for p in modelo.parameters() if p.requires_grad]
    acum = cfg['lote_efetivo'] // cfg['lote']
    total = math.ceil(len(treino) / cfg['lote_efetivo']) * cfg['epocas']
    otim = torch.optim.AdamW(params, lr=cfg['lr'], weight_decay=cfg['decaimento'])
    agenda = get_cosine_schedule_with_warmup(otim, round(cfg['aquecimento'] * total), total)
    escala = torch.amp.GradScaler('cuda', enabled=cfg['precisao'] == 'fp16')  # o bf16 dispensa a escala de perda
    perda = perda or (lambda s, lote: _ce(s.logits, lote['labels']))
    ordem = torch.Generator().manual_seed(cfg['semente'])
    gpu = _disp(modelo).type == 'cuda'
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    inicio, historico, passo, melhor = time.time(), [], 0, [math.inf, None]

    def grava_custo(fim=None, **extra):
        custo = {'segundos': round((fim or time.time()) - inicio, 1),
                 'pico_memoria_gib': round(torch.cuda.max_memory_allocated() / 2**30, 3) if gpu else None,
                 'gpu': torch.cuda.get_device_name(0) if gpu else 'cpu', 'precisao': cfg['precisao'],
                 'metodo': metodo, 'base': base, 'parametros_treinaveis': sum(p.numel() for p in params),
                 'passos': passo, 'melhor_validacao': melhor[0], 'historico': historico, 'cfg': cfg, **extra}
        (saida / 'custo.json').write_text(json.dumps(custo, ensure_ascii=False, indent=1, default=str), encoding='utf-8')

    def registra(perda_treino, validar):
        val = _valida(modelo, validacao, cfg, misto) if validar else None
        historico.append({'passo': passo, 'perda_treino': perda_treino, 'perda_validacao': val})
        if val is None:
            return
        if not math.isfinite(val):
            grava_custo(nan=True)
            raise FloatingPointError(f'perda de validação não finita no passo {passo}')
        print(f'passo {passo}/{total}: treino {perda_treino}, validação {val:.4f}, {time.time() - inicio:.0f} s')
        if val < melhor[0]:
            melhor[:] = [val, {n: p.detach().to('cpu', copy=True) for n, p in modelo.named_parameters() if p.requires_grad}]

    def rotulos(lote):
        return int((lote['labels'][:, 1:] != -100).sum())

    registra(None, True)
    for epoca in range(cfg['epocas']):
        indices = torch.randperm(len(treino), generator=ordem).tolist()
        micros = [indices[i:i + cfg['lote']] for i in range(0, len(indices), cfg['lote'])]
        for g in range(0, len(micros), acum):
            lotes = [_lote([treino[k] for k in m], _disp(modelo)) for m in micros[g:g + acum]]
            n_passo, media = sum(map(rotulos, lotes)), 0.0
            for lote in lotes:
                peso = rotulos(lote) / n_passo
                with torch.autocast('cuda', dtype=_meia(cfg), enabled=misto):
                    s = modelo(input_ids=lote['input_ids'], attention_mask=lote['attention_mask'], use_cache=False)
                    valor = perda(s, lote)
                del s  # o backward não precisa dos logits inteiros: só das posições com label, já copiadas
                if not torch.isfinite(valor):
                    grava_custo(nan=True)
                    raise FloatingPointError(f'perda não finita no passo {passo}, época {epoca}')
                escala.scale(valor * peso).backward()
                media += valor.item() * peso
            escala.unscale_(otim)
            torch.nn.utils.clip_grad_norm_(params, cfg['clip'])
            escala.step(otim)
            escala.update()
            otim.zero_grad(set_to_none=True)
            agenda.step()
            passo += 1
            validar = (passo == total or (cfg.get('avaliar_a_cada') and passo % cfg['avaliar_a_cada'] == 0)
                       or (cfg.get('avaliar_fim_epoca') and g + acum >= len(micros)))
            registra(round(media, 4), validar)
    with torch.no_grad():
        for n, p in modelo.named_parameters():
            if n in melhor[1]:
                p.copy_(melhor[1][n])
    modelo.eval()
    fim = time.time()  # a gravação fica fora de 'segundos' e entra em 'segundos_gravacao'
    if metodo == 'completo':
        estado = {}  # por data_ptr, para não gravar duas vezes os pesos amarrados (embedding e lm_head)
        for k, v in modelo.state_dict().items():
            estado.setdefault(v.data_ptr(), (k, v.to('cpu', torch.float16)))
        modelo.save_pretrained(saida, state_dict=dict(estado.values()))
        AutoTokenizer.from_pretrained(base).save_pretrained(saida)
    else:
        modelo.save_pretrained(saida)
    grava_custo(fim, nan=False, segundos_gravacao=round(time.time() - fim, 1))
    return modelo


# Avaliação e geração

def _fins(modelo, tok):
    """Ids de parada: eos do tokenizador e eos do generation_config."""
    fins = modelo.generation_config.eos_token_id
    fins = [] if fins is None else [fins] if isinstance(fins, int) else list(fins)
    return sorted({tok.eos_token_id, *fins})


@torch.no_grad()
def _gera_lote(modelo, tok, prompts, max_novos, corte, lote, amostragem=None):
    """Geração gulosa com preenchimento à esquerda, ou amostrada com amostragem (argumentos do generate,
    como do_sample, temperature, top_p e top_k). Devolve (texto, eos) por prompt: texto cortado no
    primeiro corte e sem espaços nas pontas, eos verdadeiro se a geração parou num id de fim."""
    modelo.eval()
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    fins = _fins(modelo, tok)
    saidas = []
    for i in range(0, len(prompts), lote):
        grupo = [list(p) for p in prompts[i:i + lote]]
        T = max(map(len, grupo))
        ids = torch.tensor([[pad] * (T - len(p)) + p for p in grupo], device=_disp(modelo))
        atencao = torch.tensor([[0] * (T - len(p)) + [1] * len(p) for p in grupo], device=ids.device)
        decodificacao = amostragem or dict(do_sample=False, temperature=None, top_p=None, top_k=None)
        saida = modelo.generate(input_ids=ids, attention_mask=atencao, max_new_tokens=max_novos,
                                eos_token_id=fins, pad_token_id=pad, **decodificacao)
        for linha in saida[:, T:].tolist():
            texto = tok.decode(linha, skip_special_tokens=True)
            saidas.append(((texto.split(corte)[0] if corte else texto).strip(), any(t in fins for t in linha)))
    return saidas


def avaliar(modelo, tok, itens, molde, sistema, exemplos=(), max_novos=160, corte='### ', lote=8, arquivo=None):
    """Devolve {id, sistema, resposta, eos, nll, n_tokens, acertos} por item (pares da Q2) e grava JSONL se arquivo.

    eos: a geração parou num id de fim (e não em max_novos). O corte só vale no molde 'q2', onde o modelo
    base continua com outro bloco '### '. No 'chat' o fim vem do <|im_end|> e '### ' é markdown legítimo.
    """
    pares = [formatar(tok, molde, it['instruction'], it.get('input') or '', it['output'], exemplos) for it in itens]
    respostas = _gera_lote(modelo, tok, [p for p, _ in pares], max_novos, corte if molde == 'q2' else None, lote)
    linhas = []
    for it, (p, r), (resposta, eos) in zip(itens, pares, respostas):
        nll, n, acertos = nll_acertos(modelo, p + r, [0] * len(p) + [1] * len(r))
        linhas.append({'id': it['meta']['id'], 'sistema': sistema, 'resposta': resposta, 'eos': eos,
                       'nll': nll, 'n_tokens': n, 'acertos': acertos})
    if arquivo:
        grava_jsonl(arquivo, linhas)
    return linhas


def _prompt_gera(pergunta, trechos, tok, molde):
    if molde == 'chat':
        entrada = '\n\n'.join(f'[{n}] {t["titulo"]} ({t["ano"]})\n{t["texto"]}' for n, t in enumerate(trechos, 1))
        regras = REGRAS_RAG if trechos else REGRAS_SEM_RAG
        return formatar(tok, 'chat', f'{regras}\nPergunta: {pergunta}', entrada)[0]
    return formatar(tok, molde, pergunta, '\n\n'.join(t['texto'] for t in trechos))[0]


def gera(pergunta, trechos, modelo, tok, molde, max_novos=256, corte=None):
    """Resposta gulosa a uma pergunta. Lista vazia de trechos é a condição sem RAG."""
    return _gera_lote(modelo, tok, [_prompt_gera(pergunta, trechos, tok, molde)], max_novos, corte, 1)[0][0]


# Recuperação (SQLite FTS5)

_conexao = None


def monta_indice(chunks_gz, caminho, limite=None):
    """Cria (se não existir) e abre o índice FTS5 dos trechos. limite: só os primeiros trechos (testes)."""
    global _conexao
    caminho = Path(caminho)
    if not caminho.exists():
        parcial = caminho.with_name(caminho.name + '.parcial')
        parcial.unlink(missing_ok=True)
        con = sqlite3.connect(parcial)
        con.execute("CREATE VIRTUAL TABLE trechos USING fts5(texto, chunk_id UNINDEXED, doc_id UNINDEXED, "
                    "titulo UNINDEXED, ano UNINDEXED, tokenize='unicode61 remove_diacritics 2')")
        inicio = time.time()
        with gzip.open(chunks_gz, 'rt', encoding='utf-8') as f:
            linhas = (json.loads(linha) for linha in itertools.islice(f, limite))
            while lote := [(d['texto'], d['chunk_id'], d['doc_id'], d['titulo'], d['ano'])
                           for d in itertools.islice(linhas, 10000)]:
                con.executemany('INSERT INTO trechos VALUES (?, ?, ?, ?, ?)', lote)
        con.commit()
        con.close()
        parcial.rename(caminho)
        print(f'índice criado em {time.time() - inicio:.0f} s')
    _conexao = sqlite3.connect(caminho, check_same_thread=False)
    print(f'{caminho}: {_conexao.execute("SELECT count(*) FROM trechos").fetchone()[0]} trechos')
    return _conexao


def recupera(pergunta, k=5):
    """Até k trechos {chunk_id, doc_id, titulo, ano, texto, nota} por BM25, nota = -bm25."""
    assert _conexao is not None, 'chame monta_indice antes'
    termos = [t for t in re.findall(r'\w+', _sem_acento(pergunta.lower())) if t not in STOPWORDS]
    if not termos:
        return []
    consulta = ' OR '.join(f'"{t}"' for t in dict.fromkeys(termos))
    sql = ('SELECT chunk_id, doc_id, titulo, ano, texto, -bm25(trechos) FROM trechos '
           'WHERE trechos MATCH ? ORDER BY bm25(trechos) LIMIT ?')
    campos = ('chunk_id', 'doc_id', 'titulo', 'ano', 'texto', 'nota')
    return [dict(zip(campos, linha)) for linha in _conexao.execute(sql, (consulta, k))]


# Métricas e utilidades

def normaliza(texto):
    """Minúsculas, sem acentos e sem pontuação, tokens por espaço."""
    return re.sub(r'[^\w\s]|_', ' ', _sem_acento(texto.lower())).split()


def _f1(comuns, n_pred, n_ref):
    return 0.0 if comuns == 0 else 2 * comuns / (n_pred + n_ref)


def f1_tokens(pred, ref):
    p, r = normaliza(pred), normaliza(ref)
    if not p or not r:
        return float(p == r)
    return _f1(sum((Counter(p) & Counter(r)).values()), len(p), len(r))


def rouge_l(pred, ref):
    """F da maior subsequência comum (LCS) sobre normaliza."""
    p, r = normaliza(pred), normaliza(ref)
    if not p or not r:
        return float(p == r)
    anterior = [0] * (len(r) + 1)
    for a in p:
        atual = [0]
        for j, b in enumerate(r):
            atual.append(anterior[j] + 1 if a == b else max(anterior[j + 1], atual[j]))
        anterior = atual
    return _f1(anterior[-1], len(p), len(r))


def bootstrap_pareado(a, b, estat=None, n=1000, semente=13):
    """Diferença estat(b) menos estat(a) com IC de 95% por reamostragem pareada dos itens."""
    assert len(a) == len(b) > 0
    estat = estat or (lambda xs: float(np.mean(xs)))
    rng = np.random.default_rng(semente)
    difs = [estat([b[i] for i in idx]) - estat([a[i] for i in idx]) for idx in rng.integers(0, len(a), (n, len(a)))]
    inf, sup = np.percentile(difs, [2.5, 97.5])
    return {'dif': estat(b) - estat(a), 'ic_inf': float(inf), 'ic_sup': float(sup)}


def wilson(k, n, z=1.96):
    """Proporção k/n com intervalo de Wilson: (p, inf, sup)."""
    p = k / n
    centro = (p + z * z / (2 * n)) / (1 + z * z / n)
    meia = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return p, max(0.0, centro - meia), min(1.0, centro + meia)


def mcnemar_exato(b, c):
    """p bilateral do teste binomial exato nos pares discordantes b e c."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


_NOME = r"[A-ZÀ-Ý][\w'’-]+"
_ANO = r'(?:19|20)\d{2}'
_CITA_TEXTO = re.compile(rf'(?<![\[\w]){_NOME}(?:(?:,?\s+(?:e|and|&|de|da|do|dos|das)\s+|,\s+|\s+){_NOME})*'
                         rf'(?:\s+et\s+al\.?)?(?=,?\s*\({_ANO}|,\s+{_ANO}[a-z]?\b)')
_CITA_PARENTESES = re.compile(rf'\([^()]*{_ANO}[^()]*\)')


def sem_citacao(texto):
    """Troca por [CITADO] os nomes das citações com ano: "Sobrenome (1959)", "(SOBRENOME, 1959)" e "Sobrenome, 1959".

    Só para o texto que os notebooks imprimem (dados, prompts e arquivos ficam como estão), e antes de
    qualquer corte do texto. Nome sem ano ao lado escapa e pede revisão manual antes da entrega.
    """
    texto = _CITA_TEXTO.sub('[CITADO]', texto)
    return _CITA_PARENTESES.sub(lambda m: re.sub(rf'(?<![\[\w]){_NOME}', '[CITADO]', m.group()), texto)


def le_jsonl(caminho):
    with open(caminho, encoding='utf-8') as f:
        return [json.loads(linha) for linha in f if linha.strip()]


def grava_jsonl(caminho, linhas):
    Path(caminho).parent.mkdir(parents=True, exist_ok=True)
    with open(caminho, 'w', encoding='utf-8') as f:
        for linha in linhas:
            f.write(json.dumps(linha, ensure_ascii=False) + '\n')
