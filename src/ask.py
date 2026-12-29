"""Asks the operator: python ask.py "is grafana up?"   It only suggests, never executes."""

import os
import sys
from pathlib import Path

import torch

from data import Tokenizer
from model import GPT, Config
from train_operator import answer

c = torch.load(Path(os.environ.get("DATA", "/data")) / "runs" / os.environ.get("RUN", "operator-1") / "best.pt")
model = GPT(Config(**c["config"]))
model.load_state_dict(c["model"])
model.eval()
print(f"[step {c['step']}, accuracy {c['accuracy']:.0%}]", file=sys.stderr)
print(answer(model, Tokenizer(c["chars"]), " ".join(sys.argv[1:])))
