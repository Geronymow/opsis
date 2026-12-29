"""Writes text with the warm-up model: python generate.py "Capitú" """

import os
import sys
from pathlib import Path

import torch

from data import Tokenizer
from model import GPT, Config

file = Path(os.environ.get("DATA", "/data")) / "runs" / os.environ.get("RUN", "machado-1") / "best.pt"
c = torch.load(file)
tok = Tokenizer(c["chars"])
model = GPT(Config(**c["config"]))
model.load_state_dict(c["model"])
model.eval()
start = tok.encode(sys.argv[1] if len(sys.argv) > 1 else "\n") or tok.encode("\n")
out = model.generate(torch.tensor([start]), 500, float(os.environ.get("TEMPERATURE", "0.8")))
print(f"[step {c['step']}, loss {c['loss']:.3f}]\n{tok.decode(out[0].tolist())}")
