"""Compares runs on the same exams: python compare.py operator-1 operator-2"""

import os
import random
import re
import sys
from pathlib import Path

import torch

from commands import sample
from model import GPT, Config
from tokenizer import Tokenizer
from train import answer, evaluate

# Real questions from the owner, never used in training as written here.
OWNER = [
    ("is Grafana ok?", "kubectl -n monitoring get deploy/grafana"),
    ("Show me the memory that server is using now", "free -h"),
    ("is adguard up?", "kubectl -n adguard get deploy/adguard"),
    ("restart pods to probably resolved the problem and adguard or prometheus back", "kubectl -n adguard rollout restart deploy/adguard"),
    ("Can you clear the disk with thing that i don't use?", "sudo k3s crictl rmi --prune"),
]
torch.set_num_threads(int(os.environ.get("THREADS", "1")))


def exam(formal, only=None):
    rng = random.Random(99)
    pairs = sorted({sample(rng, exam=True, formal=formal) for _ in range(20000)})
    pairs = [p for p in pairs if only is None or re.search(only, p[1])]
    return rng.sample(pairs, min(300, len(pairs)))


exams = {"short phrases": exam(False), "formal phrases": exam(True), "log lines": exam(None, r"--tail=\{n\}$"),
         "actions": exam(None, "rollout restart|rmi --prune| patch "), "refusals": exam(None, "^# sorry")}
for run in sys.argv[1:]:
    c = torch.load(Path(os.environ.get("DATA", "/data")) / "runs" / run / "best.pt")
    model = GPT(Config(**c["config"]))
    model.load_state_dict(c["model"])
    model.eval()
    tok = Tokenizer(c["chars"])
    print(f"\n== {run} (step {c['step']})")
    for name, pairs in exams.items():
        print(f"{name:<16}{evaluate(model, pairs, tok)[1]:>5.0%}  of {len(pairs)}")
    model.eval()
    for question, expected in OWNER:
        said = answer(model, tok, question)
        print(f"{'ok   ' if said == expected else 'WRONG'} {question}\n        {said}")
