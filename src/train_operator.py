"""Teaches Opsis to turn requests in English into commands.

The model is the same one from model.py. What changes is the data and what counts
as an error: only the answer. The request is context; it is not graded.
"""

import os
import random
import time

import torch
from prometheus_client import Gauge, start_http_server

from commands import normalize, sample
from data import Tokenizer
from model import GPT, Config
from train import BATCH, DATA, EVAL_EVERY, RUN, STEPS, learning_rate, m_loss, m_step, m_target, m_tokens, save

CHARS = "\n" + "".join(chr(i) for i in range(32, 127))
IGNORE = -100   # PyTorch's cross_entropy skips positions with this target
CONTEXT = 192
m_accuracy = Gauge("training_accuracy", "Fraction of commands identical to the expected one", ["run", "split"])


def build_batch(pairs, tok):
    """Each row is "request\\ncommand\\n", padded to the size of the longest one."""
    rows = [(tok.encode(r + "\n"), tok.encode(c + "\n")) for r, c in pairs]
    longest = max(len(r) + len(c) for r, c in rows) - 1
    x = torch.zeros(len(rows), longest, dtype=torch.long)
    y = torch.full((len(rows), longest), IGNORE)
    for i, (r, c) in enumerate(rows):
        ids = torch.tensor(r + c)
        x[i, : len(ids) - 1] = ids[:-1]
        y[i, len(r) - 1 : len(ids) - 1] = ids[len(r) :]
    return x, y


@torch.no_grad()
def evaluate(model, pairs, tok):
    """Returns (loss, accuracy, wrong pairs). One wrong character = wrong command."""
    model.eval()
    losses, wrong = [], []
    for i in range(0, len(pairs), 64):
        chunk = pairs[i : i + 64]
        x, y = build_batch(chunk, tok)
        logits, loss = model(x, y)
        right = ((logits.argmax(-1) == y) | (y == IGNORE)).all(dim=1).tolist()
        losses.append(loss.item())
        wrong += [pair for pair, ok in zip(chunk, right) if not ok]
    model.train()
    return sum(losses) / len(losses), 1 - len(wrong) / len(pairs), wrong


def answer(model, tok, request):
    ids = torch.tensor([tok.encode(normalize(request) + "\n")])
    start = ids.size(1)
    with torch.no_grad():
        while ids.size(1) < model.cfg.context:
            following = model(ids)[0][:, -1].argmax(-1, keepdim=True)   # always the most likely
            if following.item() == 0:   # "\n" ends the command
                break
            ids = torch.cat([ids, following], dim=1)
    return tok.decode(ids[0, start:].tolist())


def main():
    start_http_server(8000)
    torch.manual_seed(42)
    folder = DATA / "runs" / RUN
    folder.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer(CHARS)
    cfg = Config(vocab=len(tok), context=CONTEXT, layers=int(os.environ.get("LAYERS", "4")),
                 heads=4, dim=int(os.environ.get("DIM", "128")))
    model = GPT(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.1)
    print(f"model: {sum(p.numel() for p in model.parameters()):,} parameters", flush=True)

    rng = random.Random(7)
    seen = [sample(rng) for _ in range(512)]
    # No duplicates: every unseen request weighs the same in the score.
    exam = sorted({sample(rng, exam=True) for _ in range(6000)})
    exam = rng.sample(exam, min(512, len(exam)))

    step, best = 0, -1.0
    last = folder / "last.pt"
    if last.exists():
        c = torch.load(last)
        model.load_state_dict(c["model"])
        optimizer.load_state_dict(c["optimizer"])
        step, best = c["step"], c["best"]
        print(f"resuming from step {step}", flush=True)

    rng = random.Random(1000 + step)
    m_target.labels(RUN).set(STEPS)
    while True:
        if step % EVAL_EVERY == 0 or step >= STEPS:
            lt, at, _ = evaluate(model, seen, tok)
            lv, av, wrong = evaluate(model, exam, tok)
            for name, loss, accuracy in (("train", lt, at), ("validation", lv, av)):
                m_loss.labels(RUN, name).set(loss)
                m_accuracy.labels(RUN, name).set(accuracy)
            print(f"\nstep {step}/{STEPS}  loss {lt:.3f}/{lv:.3f}  accuracy: train {at:.0%}, unseen phrases {av:.0%}")
            common = dict(model=model.state_dict(), config=vars(cfg), chars=tok.chars, step=step)
            if av > best:
                best = av
                save(folder / "best.pt", accuracy=av, **common)
            save(last, optimizer=optimizer.state_dict(), best=best, **common)
            model.eval()
            for request, expected in wrong[:3]:
                print(f"  wrong: {request}\n    said:     {answer(model, tok, request)}\n    expected: {expected}")
            print(end="", flush=True)
            model.train()
        if step >= STEPS:
            break
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(step)
        x, y = build_batch([sample(rng) for _ in range(BATCH)], tok)
        _, loss = model(x, y)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        step += 1
        m_step.labels(RUN).set(step)
        m_tokens.labels(RUN).inc(x.numel())

    print(f"\ndone. best accuracy on unseen phrases: {best:.0%}")
    time.sleep(20)   # last Prometheus scrape


if __name__ == "__main__":
    main()
