"""Model service: takes a request and returns the suggested command. It never executes anything."""

import os
import time
from pathlib import Path

import torch
from fastapi import FastAPI, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

from commands import REFUSAL, normalize
from model import GPT, Config
from tokenizer import Tokenizer

RUN = os.environ.get("RUN", "operator-2")
torch.set_num_threads(1)
c = torch.load(Path(os.environ.get("DATA", "/data")) / "runs" / RUN / "best.pt")
model = GPT(Config(**c["config"]))
model.load_state_dict(c["model"])
model.eval()
tok = Tokenizer(c["chars"])

app = FastAPI(title="Opsis", docs_url=None, redoc_url=None)
m_requests = Counter("opsis_requests", "Requests answered", ["outcome"])
m_latency = Histogram("opsis_latency_seconds", "Time to answer", buckets=(0.1, 0.25, 0.5, 1, 2, 5))
m_confidence = Histogram("opsis_confidence", "Model confidence", buckets=(0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1))


class Request(BaseModel):
    request: str = Field(min_length=1, max_length=300)


@torch.no_grad()
def suggest(request):
    """Returns (command, confidence). Confidence is the probability of the whole command."""
    ids = tok.encode(normalize(request)[:110] + "\n")
    start, confidence = len(ids), 1.0
    while len(ids) < model.cfg.context:
        probs = torch.softmax(model(torch.tensor([ids]))[0][0, -1], dim=-1)
        p, following = probs.max(dim=-1)
        confidence *= p.item()
        if following.item() == 0:   # "\n" ends the command
            break
        ids.append(following.item())
    return tok.decode(ids[start:]), confidence


@app.post("/ask")
def ask(body: Request):
    began = time.perf_counter()
    command, confidence = suggest(body.request)
    m_latency.observe(time.perf_counter() - began)
    m_confidence.observe(confidence)
    m_requests.labels("refused" if command == REFUSAL else "suggested").inc()
    return {"command": command, "confidence": round(confidence, 4), "run": RUN}


@app.get("/healthz")
def healthz():
    return {"run": RUN, "step": c["step"], "accuracy": c["accuracy"]}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
