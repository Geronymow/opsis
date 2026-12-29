"""Ensina o GPTeco a transformar pedidos em inglês em comandos.

O modelo é o mesmo de modelo.py. Mudam os dados e o que conta como erro: só a
resposta. O pedido entra como contexto, mas ele não é cobrado por prevê-lo.
"""

import os
import random
import time

import torch
from prometheus_client import Gauge, start_http_server

from comandos import normalizar, sortear
from dados import Tokenizer
from modelo import GPT, Config
from treinar import AVALIAR_A_CADA, LOTE, PASSOS, PASTA, RODADA, m_loss, m_passo, m_tokens, m_total, salvar, taxa_de_aprendizado

CARACTERES = "\n" + "".join(chr(i) for i in range(32, 127))
IGNORAR = -100   # o cross_entropy do PyTorch pula posições com este alvo
CONTEXTO = 192
m_acerto = Gauge("treino_acerto", "Fração de comandos idênticos ao esperado", ["rodada", "conjunto"])


def montar_lote(pares, tok):
    """Cada linha é "pedido\\ncomando\\n", completada até o tamanho da maior."""
    linhas = [(tok.encode(p + "\n"), tok.encode(c + "\n")) for p, c in pares]
    maior = max(len(p) + len(c) for p, c in linhas) - 1
    x = torch.zeros(len(linhas), maior, dtype=torch.long)
    y = torch.full((len(linhas), maior), IGNORAR)
    for i, (p, c) in enumerate(linhas):
        ids = torch.tensor(p + c)
        x[i, : len(ids) - 1] = ids[:-1]
        y[i, len(p) - 1 : len(ids) - 1] = ids[len(p) :]
    return x, y


@torch.no_grad()
def avaliar(modelo, pares, tok):
    """Devolve (loss, acerto, pares errados). Um caractere errado = comando errado."""
    modelo.eval()
    perdas, errados = [], []
    for i in range(0, len(pares), 64):
        bloco = pares[i : i + 64]
        x, y = montar_lote(bloco, tok)
        logits, loss = modelo(x, y)
        certo = ((logits.argmax(-1) == y) | (y == IGNORAR)).all(dim=1).tolist()
        perdas.append(loss.item())
        errados += [par for par, ok in zip(bloco, certo) if not ok]
    modelo.train()
    return sum(perdas) / len(perdas), 1 - len(errados) / len(pares), errados


def responder(modelo, tok, pedido):
    ids = torch.tensor([tok.encode(normalizar(pedido) + "\n")])
    inicio = ids.size(1)
    with torch.no_grad():
        while ids.size(1) < modelo.cfg.contexto:
            proximo = modelo(ids)[0][:, -1].argmax(-1, keepdim=True)   # sempre o mais provável
            if proximo.item() == 0:   # "\n" encerra o comando
                break
            ids = torch.cat([ids, proximo], dim=1)
    return tok.decode(ids[0, inicio:].tolist())


def main():
    start_http_server(8000)
    torch.manual_seed(42)
    destino = PASTA / "rodadas" / RODADA
    destino.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer(CARACTERES)
    cfg = Config(vocab=len(tok), contexto=CONTEXTO, camadas=int(os.environ.get("CAMADAS", "4")),
                 cabecas=4, dim=int(os.environ.get("DIM", "128")))
    modelo = GPT(cfg)
    otimizador = torch.optim.AdamW(modelo.parameters(), lr=1e-3, weight_decay=0.1)
    print(f"modelo: {sum(p.numel() for p in modelo.parameters()):,} parâmetros", flush=True)

    sorteio = random.Random(7)
    vistos = [sortear(sorteio) for _ in range(512)]
    # Sem repetição: cada pedido inédito vale o mesmo na nota.
    prova = sorted({sortear(sorteio, prova=True) for _ in range(6000)})
    prova = sorteio.sample(prova, min(512, len(prova)))

    passo, melhor = 0, -1.0
    ultimo = destino / "ultimo.pt"
    if ultimo.exists():
        c = torch.load(ultimo)
        modelo.load_state_dict(c["modelo"])
        otimizador.load_state_dict(c["otimizador"])
        passo, melhor = c["passo"], c["melhor"]
        print(f"retomando do passo {passo}", flush=True)

    sorteio = random.Random(1000 + passo)
    m_total.labels(RODADA).set(PASSOS)
    while True:
        if passo % AVALIAR_A_CADA == 0 or passo >= PASSOS:
            lt, at, _ = avaliar(modelo, vistos, tok)
            lv, av, errados = avaliar(modelo, prova, tok)
            for nome, loss, acerto in (("treino", lt, at), ("validacao", lv, av)):
                m_loss.labels(RODADA, nome).set(loss)
                m_acerto.labels(RODADA, nome).set(acerto)
            print(f"\npasso {passo}/{PASSOS}  loss {lt:.3f}/{lv:.3f}  acerto: treino {at:.0%}, frases inéditas {av:.0%}")
            comum = dict(modelo=modelo.state_dict(), config=vars(cfg), caracteres=tok.caracteres, passo=passo)
            if av > melhor:
                melhor = av
                salvar(destino / "melhor.pt", acerto=av, **comum)
            salvar(ultimo, otimizador=otimizador.state_dict(), melhor=melhor, **comum)
            modelo.eval()
            for pedido, certo in errados[:3]:
                print(f"  errou: {pedido}\n    disse:    {responder(modelo, tok, pedido)}\n    esperado: {certo}")
            print(end="", flush=True)
            modelo.train()
        if passo >= PASSOS:
            break
        for grupo in otimizador.param_groups:
            grupo["lr"] = taxa_de_aprendizado(passo)
        x, y = montar_lote([sortear(sorteio) for _ in range(LOTE)], tok)
        _, loss = modelo(x, y)
        otimizador.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
        otimizador.step()
        passo += 1
        m_passo.labels(RODADA).set(passo)
        m_tokens.labels(RODADA).inc(x.numel())

    print(f"\nfim. melhor acerto em frases inéditas: {melhor:.0%}")
    time.sleep(20)   # última coleta do Prometheus


if __name__ == "__main__":
    main()
