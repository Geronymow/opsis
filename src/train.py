"""Warm-up run: trains the GPT on books. If the pod dies, it resumes from the last checkpoint."""

import math
import os
import time
from pathlib import Path

import torch
from prometheus_client import Counter, Gauge, start_http_server

from data import load, sample_batch
from model import GPT, Config

DATA = Path(os.environ.get("DATA", "/data"))
RUN = os.environ.get("RUN", "machado-1")
STEPS = int(os.environ.get("STEPS", "5000"))
BATCH = int(os.environ.get("BATCH", "32"))
LR = float(os.environ.get("LR", "1e-3"))
EVAL_EVERY = 250
torch.set_num_threads(int(os.environ.get("THREADS", "4")))

m_loss = Gauge("training_loss", "Average loss", ["run", "split"])
m_step = Gauge("training_step", "Current step", ["run"])
m_target = Gauge("training_target_steps", "Planned steps", ["run"])
m_tokens = Counter("training_tokens", "Tokens processed", ["run"])


def learning_rate(step):
    """Ramps up for 100 steps (warm-up), then follows a curve down to 10%."""
    if step < 100:
        return LR * (step + 1) / 100
    progress = (step - 100) / max(1, STEPS - 100)
    return LR * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))


@torch.no_grad()
def evaluate(model, ids, batches=40):
    model.eval()
    losses = [model(*sample_batch(ids, BATCH, model.cfg.context))[1].item() for _ in range(batches)]
    model.train()
    return sum(losses) / batches


def save(path, **content):
    """Writes next to the target and renames: a crash midway cannot corrupt the file."""
    temporary = path.with_suffix(".tmp")
    torch.save(content, temporary)
    temporary.replace(path)


def main():
    start_http_server(8000)
    torch.manual_seed(42)
    folder = DATA / "runs" / RUN
    folder.mkdir(parents=True, exist_ok=True)

    tok, train, validation = load(DATA / "books")
    cfg = Config(vocab=len(tok))
    model = GPT(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.1)
    print(f"data: {len(train):,} train, {len(validation):,} validation, vocabulary {len(tok)}")
    print(f"model: {sum(p.numel() for p in model.parameters()):,} parameters", flush=True)

    step, best = 0, float("inf")
    last = folder / "last.pt"
    if last.exists():
        c = torch.load(last)
        model.load_state_dict(c["model"])
        optimizer.load_state_dict(c["optimizer"])
        step, best = c["step"], c["best"]
        print(f"resuming from step {step}", flush=True)

    m_target.labels(RUN).set(STEPS)
    clock, clock_step = time.perf_counter(), step
    while True:
        if step % EVAL_EVERY == 0 or step >= STEPS:
            speed = (step - clock_step) / (time.perf_counter() - clock)
            lt, lv = evaluate(model, train), evaluate(model, validation)
            m_loss.labels(RUN, "train").set(lt)
            m_loss.labels(RUN, "validation").set(lv)
            print(f"\nstep {step}/{STEPS}  train {lt:.3f}  validation {lv:.3f}  {speed:.1f} steps/s")
            common = dict(model=model.state_dict(), config=vars(cfg), chars=tok.chars, step=step)
            if lv < best:
                best = lv
                save(folder / "best.pt", loss=lv, **common)
            save(last, optimizer=optimizer.state_dict(), best=best, **common)
            model.eval()
            print(tok.decode(model.generate(torch.tensor([tok.encode("\n")]), 200)[0].tolist()), flush=True)
            model.train()
            clock, clock_step = time.perf_counter(), step
        if step >= STEPS:
            break

        for group in optimizer.param_groups:
            group["lr"] = learning_rate(step)
        _, loss = model(*sample_batch(train, BATCH, cfg.context))   # 1. predict and measure the error
        optimizer.zero_grad()
        loss.backward()                                             # 2. how much each weight is to blame
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()                                            # 3. adjust the weights
        step += 1
        m_step.labels(RUN).set(step)
        m_tokens.labels(RUN).inc(BATCH * cfg.context)

    print(f"\ndone. best validation loss: {best:.3f}")
    time.sleep(20)   # gives Prometheus time for a last scrape


if __name__ == "__main__":
    main()
