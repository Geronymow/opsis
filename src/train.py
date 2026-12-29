"""Teaches Opsis to turn requests in English into commands.

With INIT_FROM=<run>, it starts from what that run learned instead of from zero: the
way to fix bad habits with new examples, without reading everything again.
With PRETRAIN_STEPS, it first reads English text (see corpus.py), predicting each next
character: words and sentences before the task.

Only the answer counts as an error: the request is context, it is not graded.
If the pod dies, training resumes from the last checkpoint.
"""

import math
import os
import random
import time
from pathlib import Path

import torch
from prometheus_client import Counter, Gauge, start_http_server

from commands import finish, normalize, sample
from replies import REPLIES, sample_reply
from model import GPT, Config
from tokenizer import Tokenizer

DATA = Path(os.environ.get("DATA", "/data"))
RUN = os.environ.get("RUN", "operator-1")
STEPS = int(os.environ.get("STEPS", "4000"))
BATCH = int(os.environ.get("BATCH", "64"))
LR = float(os.environ.get("LR", "1e-3"))
PRETRAIN = int(os.environ.get("PRETRAIN_STEPS", "0"))
INIT_FROM = os.environ.get("INIT_FROM")
TOTAL = PRETRAIN + STEPS
EVAL_EVERY = 250
torch.set_num_threads(int(os.environ.get("THREADS", "4")))

m_loss = Gauge("training_loss", "Average loss", ["run", "split"])
m_step = Gauge("training_step", "Current step", ["run"])
m_target = Gauge("training_target_steps", "Planned steps", ["run"])
m_tokens = Counter("training_tokens", "Tokens processed", ["run"])
CHARS = "\n" + "".join(chr(i) for i in range(32, 127))
IGNORE = -100   # PyTorch's cross_entropy skips positions with this target
CONTEXT = int(os.environ.get("CONTEXT", "192"))   # version 7: 320, room for a reply
# Version 7: part of each batch teaches the reply in English ("request @ outcome" -> sentence).
REPLY_SHARE = float(os.environ.get("REPLY_SHARE", "0"))
m_accuracy = Gauge("training_accuracy", "Fraction of commands identical to the expected one", ["run", "split"])


def learning_rate(step):
    """Each phase ramps up for 100 steps (warm-up), then follows a curve down to 10%."""
    start, length = (0, PRETRAIN) if step < PRETRAIN else (PRETRAIN, STEPS)
    step -= start
    if step < 100:
        return LR * (step + 1) / 100
    progress = (step - 100) / max(1, length - 100)
    return LR * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))


def save(path, **content):
    """Writes next to the target and renames: a crash midway cannot corrupt the file."""
    temporary = path.with_suffix(".tmp")
    torch.save(content, temporary)
    temporary.replace(path)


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


def load_text(name):
    """The corpus as character ids. It has only "\\n" and printable ASCII, so id = code - 31."""
    codes = torch.frombuffer(bytearray((DATA / "corpus" / name).read_bytes()), dtype=torch.uint8)
    assert bool(((codes == 10) | ((codes >= 32) & (codes <= 126))).all()), "unknown character in the corpus"
    ids = codes - 31
    ids[codes == 10] = 0
    return ids


def text_batch(ids, rng, size):
    """Random windows of the text: every character predicts the next one."""
    starts = [rng.randrange(len(ids) - CONTEXT - 1) for _ in range(size)]
    rows = torch.stack([ids[s : s + CONTEXT + 1] for s in starts]).long()
    return rows[:, :-1], rows[:, 1:]


@torch.no_grad()
def text_loss(model, batches):
    model.eval()
    loss = sum(model(x, y)[1].item() for x, y in batches) / len(batches)
    model.train()
    return loss


@torch.no_grad()
def continue_text(model, tok, start, length=70):
    """How the model goes on from a few words: shows what it has learned to write."""
    model.eval()
    ids = tok.encode(start)
    for _ in range(length):
        logits = model(torch.tensor([ids[-model.cfg.context :]]))[0]
        ids.append(logits[0, -1].argmax().item())
    model.train()
    return tok.decode(ids).replace("\n", " / ")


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


def reply(model, tok, request, outcome):
    """Version 7: the sentence Opsis says, with placeholders for the facts."""
    return generate(model, tok, f"{normalize(request)} @ {outcome}")


def generate(model, tok, prompt):
    ids = torch.tensor([tok.encode(prompt + "\n")])
    start = ids.size(1)
    with torch.no_grad():
        while ids.size(1) < model.cfg.context:
            following = model(ids)[0][:, -1].argmax(-1, keepdim=True)
            if following.item() == 0:
                break
            ids = torch.cat([ids, following], dim=1)
    return tok.decode(ids[0, start:].tolist())


def answer(model, tok, request):
    ids = torch.tensor([tok.encode(normalize(request) + "\n")])
    start = ids.size(1)
    with torch.no_grad():
        while ids.size(1) < model.cfg.context:
            following = model(ids)[0][:, -1].argmax(-1, keepdim=True)   # always the most likely
            if following.item() == 0:   # "\n" ends the command
                break
            ids = torch.cat([ids, following], dim=1)
    return finish(tok.decode(ids[0, start:].tolist()), request)


def main():
    start_http_server(8000)
    torch.manual_seed(42)
    folder = DATA / "runs" / RUN
    folder.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer(CHARS)
    cfg = Config(vocab=len(tok), context=CONTEXT, layers=int(os.environ.get("LAYERS", "4")),
                 heads=4, dim=int(os.environ.get("DIM", "128")))
    model = GPT(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.1)
    print(f"model: {sum(p.numel() for p in model.parameters()):,} parameters", flush=True)

    rng = random.Random(7)
    seen = [sample(rng) for _ in range(512)]
    # No duplicates: every unseen request weighs the same in the score.
    exam = sorted({sample(rng, exam=True) for _ in range(6000)})
    exam = rng.sample(exam, min(512, len(exam)))
    # Replies: unseen request phrasings; a reply is right if it is one of the replies for its outcome.
    reply_exam = sorted({sample_reply(rng, exam=True)[0] for _ in range(3000)})
    reply_exam = rng.sample(reply_exam, min(48, len(reply_exam)))

    step, best = 0, -1.0
    last = folder / "last.pt"
    if last.exists():
        c = torch.load(last)
        model.load_state_dict(c["model"])
        optimizer.load_state_dict(c["optimizer"])
        step, best = c["step"], c["best"]
        print(f"resuming from step {step}", flush=True)
    elif INIT_FROM:
        state = torch.load(DATA / "runs" / INIT_FROM / "best.pt")["model"]
        old = state["pos_emb.weight"]
        if old.size(0) < CONTEXT:   # a longer context: the new positions start from scratch
            grown = model.pos_emb.weight.detach().clone()
            grown[: old.size(0)] = old
            state["pos_emb.weight"] = grown
        model.load_state_dict(state)
        print(f"starting from what {INIT_FROM} learned", flush=True)

    if step < PRETRAIN:
        text, aside = load_text("train.txt"), load_text("validation.txt")
        fixed = random.Random(4)
        text_seen = [text_batch(text, fixed, BATCH) for _ in range(8)]
        text_exam = [text_batch(aside, fixed, BATCH) for _ in range(8)]
        text_rng = random.Random(3 + step)
        print(f"reading: {len(text):,} characters, {len(aside):,} kept aside", flush=True)

    rng = random.Random(1000 + step)
    m_target.labels(RUN).set(TOTAL)
    while True:
        reading = step < PRETRAIN
        if reading and step % EVAL_EVERY == 0:
            lt, lv = text_loss(model, text_seen), text_loss(model, text_exam)
            for name, loss in (("train", lt), ("validation", lv)):
                m_loss.labels(RUN, name).set(loss)
            print(f"\nstep {step}/{TOTAL}  reading  loss {lt:.3f}/{lv:.3f}")
            print(f"  continues: {continue_text(model, tok, 'the pod is ')}", flush=True)
            save(last, optimizer=optimizer.state_dict(), best=best, model=model.state_dict(),
                 config=vars(cfg), chars=tok.chars, step=step)
        elif step % EVAL_EVERY == 0 or step >= TOTAL:
            lt, at, _ = evaluate(model, seen, tok)
            lv, av, wrong = evaluate(model, exam, tok)
            for name, loss, accuracy in (("train", lt, at), ("validation", lv, av)):
                m_loss.labels(RUN, name).set(loss)
                m_accuracy.labels(RUN, name).set(accuracy)
            print(f"\nstep {step}/{TOTAL}  loss {lt:.3f}/{lv:.3f}  accuracy: train {at:.0%}, unseen phrases {av:.0%}", end="")
            score = av
            if REPLY_SHARE:
                model.eval()
                said = [(p, generate(model, tok, p)) for p in reply_exam]
                model.train()
                bad = [(p, r) for p, r in said if r not in REPLIES[p.rsplit(" @ ", 1)[1]][1]]
                ar = 1 - len(bad) / len(said)
                m_accuracy.labels(RUN, "replies").set(ar)
                print(f", replies {ar:.0%}", end="")
                score = 0.7 * av + 0.3 * ar   # the command still matters most: it decides what runs
                for p, r in bad[:2]:
                    print(f"\n  reply to: {p}\n    said:   {r}", end="")
            print()
            common = dict(model=model.state_dict(), config=vars(cfg), chars=tok.chars, step=step)
            # Continuing a run, step 0 is still the old model: it must not count as the new best.
            if score > best and not (INIT_FROM and step == 0):
                best = score
                save(folder / "best.pt", accuracy=av, **common)
            save(last, optimizer=optimizer.state_dict(), best=best, **common)
            model.eval()
            for request, expected in wrong[:3]:
                print(f"  wrong: {request}\n    said:     {answer(model, tok, request)}\n    expected: {expected}")
            print(end="", flush=True)
            model.train()
        if step >= TOTAL:
            break
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(step)
        if reading:
            x, y = text_batch(text, text_rng, BATCH)
        else:
            x, y = build_batch([sample_reply(rng) if rng.random() < REPLY_SHARE else sample(rng) for _ in range(BATCH)], tok)
        _, loss = model(x, y)     # 1. predict and measure the error
        optimizer.zero_grad()
        loss.backward()           # 2. how much each weight is to blame
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()          # 3. adjust the weights
        step += 1
        m_step.labels(RUN).set(step)
        m_tokens.labels(RUN).inc(x.numel())

    print(f"\ndone. best accuracy on unseen phrases: {best:.0%}")
    time.sleep(20)   # last Prometheus scrape


if __name__ == "__main__":
    main()
