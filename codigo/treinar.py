"""Treina o GPT. Se o pod cair, continua do último checkpoint."""

import math
import os
import time
from pathlib import Path

import torch
from prometheus_client import Counter, Gauge, start_http_server

from dados import carregar, sortear_lote
from modelo import GPT, Config

PASTA = Path(os.environ.get("PASTA", "/projeto"))
RODADA = os.environ.get("RODADA", "machado-1")
PASSOS = int(os.environ.get("PASSOS", "5000"))
LOTE = int(os.environ.get("LOTE", "32"))
LR = float(os.environ.get("LR", "1e-3"))
AVALIAR_A_CADA = 250
torch.set_num_threads(int(os.environ.get("THREADS", "4")))

m_loss = Gauge("treino_loss", "Loss média", ["rodada", "conjunto"])
m_passo = Gauge("treino_passo", "Passo atual", ["rodada"])
m_total = Gauge("treino_passos_alvo", "Passos planejados", ["rodada"])
m_tokens = Counter("treino_tokens", "Tokens processados", ["rodada"])


def taxa_de_aprendizado(passo):
    """Sobe por 100 passos (aquecimento) e depois desce em curva até 10%."""
    if passo < 100:
        return LR * (passo + 1) / 100
    andamento = (passo - 100) / max(1, PASSOS - 100)
    return LR * (0.1 + 0.45 * (1 + math.cos(math.pi * andamento)))


@torch.no_grad()
def avaliar(modelo, ids, lotes=40):
    modelo.eval()
    perdas = [modelo(*sortear_lote(ids, LOTE, modelo.cfg.contexto))[1].item() for _ in range(lotes)]
    modelo.train()
    return sum(perdas) / lotes


def salvar(caminho, **conteudo):
    """Grava ao lado e renomeia: uma queda no meio não corrompe o arquivo."""
    temporario = caminho.with_suffix(".tmp")
    torch.save(conteudo, temporario)
    temporario.replace(caminho)


def main():
    start_http_server(8000)
    torch.manual_seed(42)
    destino = PASTA / "rodadas" / RODADA
    destino.mkdir(parents=True, exist_ok=True)

    tok, treino, validacao = carregar(PASTA / "livros")
    cfg = Config(vocab=len(tok))
    modelo = GPT(cfg)
    otimizador = torch.optim.AdamW(modelo.parameters(), lr=LR, weight_decay=0.1)
    print(f"dados: {len(treino):,} treino, {len(validacao):,} validação, vocabulário {len(tok)}")
    print(f"modelo: {sum(p.numel() for p in modelo.parameters()):,} parâmetros", flush=True)

    passo, melhor = 0, float("inf")
    ultimo = destino / "ultimo.pt"
    if ultimo.exists():
        c = torch.load(ultimo)
        modelo.load_state_dict(c["modelo"])
        otimizador.load_state_dict(c["otimizador"])
        passo, melhor = c["passo"], c["melhor"]
        print(f"retomando do passo {passo}", flush=True)

    m_total.labels(RODADA).set(PASSOS)
    relogio, passo_relogio = time.perf_counter(), passo
    while True:
        if passo % AVALIAR_A_CADA == 0 or passo >= PASSOS:
            ritmo = (passo - passo_relogio) / (time.perf_counter() - relogio)
            lt, lv = avaliar(modelo, treino), avaliar(modelo, validacao)
            m_loss.labels(RODADA, "treino").set(lt)
            m_loss.labels(RODADA, "validacao").set(lv)
            print(f"\npasso {passo}/{PASSOS}  treino {lt:.3f}  validação {lv:.3f}  {ritmo:.1f} passos/s")
            comum = dict(modelo=modelo.state_dict(), config=vars(cfg), caracteres=tok.caracteres, passo=passo)
            if lv < melhor:
                melhor = lv
                salvar(destino / "melhor.pt", loss=lv, **comum)
            salvar(ultimo, otimizador=otimizador.state_dict(), melhor=melhor, **comum)
            modelo.eval()
            print(tok.decode(modelo.gerar(torch.tensor([tok.encode("\n")]), 200)[0].tolist()), flush=True)
            modelo.train()
            relogio, passo_relogio = time.perf_counter(), passo
        if passo >= PASSOS:
            break

        for grupo in otimizador.param_groups:
            grupo["lr"] = taxa_de_aprendizado(passo)
        _, loss = modelo(*sortear_lote(treino, LOTE, cfg.contexto))   # 1. prever e medir o erro
        otimizador.zero_grad()
        loss.backward()                                               # 2. culpa de cada peso
        torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
        otimizador.step()                                             # 3. corrigir os pesos
        passo += 1
        m_passo.labels(RODADA).set(passo)
        m_tokens.labels(RODADA).inc(LOTE * cfg.contexto)

    print(f"\nfim. melhor loss de validação: {melhor:.3f}")
    time.sleep(20)   # dá tempo de o Prometheus fazer a última coleta


if __name__ == "__main__":
    main()
