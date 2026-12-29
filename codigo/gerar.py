"""Usa o modelo treinado: python gerar.py "Capitú" """

import os
import sys
from pathlib import Path

import torch

from dados import Tokenizer
from modelo import GPT, Config

arquivo = Path(os.environ.get("PASTA", "/projeto")) / "rodadas" / os.environ.get("RODADA", "machado-1") / "melhor.pt"
c = torch.load(arquivo)
tok = Tokenizer(c["caracteres"])
modelo = GPT(Config(**c["config"]))
modelo.load_state_dict(c["modelo"])
modelo.eval()
inicio = tok.encode(sys.argv[1] if len(sys.argv) > 1 else "\n") or tok.encode("\n")
saida = modelo.gerar(torch.tensor([inicio]), 500, float(os.environ.get("TEMPERATURA", "0.8")))
print(f"[passo {c['passo']}, loss {c['loss']:.3f}]\n{tok.decode(saida[0].tolist())}")
