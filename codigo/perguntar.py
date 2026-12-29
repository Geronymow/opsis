"""Pergunta ao operador: python perguntar.py "is grafana up?"   Ele só sugere, não executa."""

import os
import sys
from pathlib import Path

import torch

from dados import Tokenizer
from modelo import GPT, Config
from treinar_operador import responder

c = torch.load(Path(os.environ.get("PASTA", "/projeto")) / "rodadas" / os.environ.get("RODADA", "operador-1") / "melhor.pt")
modelo = GPT(Config(**c["config"]))
modelo.load_state_dict(c["modelo"])
modelo.eval()
print(f"[passo {c['passo']}, acerto {c['acerto']:.0%}]", file=sys.stderr)
print(responder(modelo, Tokenizer(c["caracteres"]), " ".join(sys.argv[1:])))
