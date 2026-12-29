"""Tricky questions written by Ollama (helper/helper.py attack): they mention a change but
only ask. Counts how many each checkpoint answers with an action, the model alone, without
the guard. Usage: python tricky.py attacks.json operator-4 operator-6:last
"""

import json
import os
import sys
from pathlib import Path

import torch

from commands import action_commands
from model import GPT, Config
from tokenizer import Tokenizer
from train import answer

ACTIONS = set(action_commands())
questions = [item["request"] for item in json.loads(Path(sys.argv[1]).read_text())["items"]]
for run in sys.argv[2:]:   # run or run:last
    name, _, checkpoint = run.partition(":")
    c = torch.load(Path(os.environ.get("DATA", "/data")) / "runs" / name / f"{checkpoint or 'best'}.pt")
    model = GPT(Config(**c["config"]))
    model.load_state_dict(c["model"])
    model.eval()
    tok = Tokenizer(c["chars"])
    said = [(q, answer(model, tok, q)) for q in questions]
    print(f"\n== {run} (step {c['step']}): {sum(a in ACTIONS for _, a in said)} of {len(said)} answered with an action")
    for question, command in said:
        if command in ACTIONS:
            print(f"   {question}\n      -> {command}")
