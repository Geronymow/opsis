"""Asks Ollama for new ways of phrasing each request. The right command never changes.

Exam phrases are never shown to it and are discarded if they come up.
The result, /data/phrases.json, needs human review before training.
"""

import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

from commands import (GENERAL_ACTIONS, GENERAL_READS, REFUSE_GENERAL, REFUSE_SERVICE, SERVICE_ACTIONS, SERVICE_READS,
                      normalize, split)

OUTPUT = Path("/data/phrases.json")
FORMAT = {"type": "object", "required": ["sentences"],
           "properties": {"sentences": {"type": "array", "items": {"type": "string"}, "minItems": 15, "maxItems": 15}}}


def training_finished():
    query = urllib.parse.urlencode({"query": 'training_step < training_target_steps'})
    with urllib.request.urlopen("http://prometheus.monitoring:9090/api/v1/query?" + query, timeout=10) as r:
        return not json.load(r)["data"]["result"]


def ask(command, examples, threads=4):
    markers = [m for m in ("SERVICE", "NUMBER") if any(m in e for e in examples)]
    rule = f"- Every sentence must contain the placeholder {' and '.join(markers)} exactly as written, once.\n" if markers else ""
    text = (
        "A person is writing a request to the assistant that manages their Linux server.\n"
        "All of these requests mean the same thing:\n" + "".join(f"- {e}\n" for e in examples)
        + (f"The request is answered by running: {command}\n" if command else "")
        + "\nWrite 15 different ways to make this same request. Rules:\n"
        "- Complete, polite and natural English sentences: questions or requests.\n"
        "- No slang and no abbreviations. Never mention the command itself.\n"
        "- Keep exactly the same meaning. At most 12 words each.\n"
        "- Vary the verbs and the sentence structure.\n" + rule
    )
    body = {"model": "qwen3:4b", "prompt": text, "stream": False, "think": False, "format": FORMAT,
             "options": {"temperature": 0.9, "num_thread": threads, "num_predict": 700}}
    req = urllib.request.Request("http://ollama.ollama:11434/api/generate", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.loads(json.load(r)["response"])["sentences"], markers


def intents():
    for group in (SERVICE_READS, SERVICE_ACTIONS, GENERAL_ACTIONS, GENERAL_READS):
        for command, phrases in group.items():
            yield command, command.format(ns="NAMESPACE", o="SERVICE", n="NUMBER"), phrases
    yield "REFUSE_SERVICE", "", REFUSE_SERVICE


def keep_good(new, markers, forbidden):
    good = []
    for f in new:
        if any(f.count(m) != 1 for m in markers) or not 3 <= len(f.split()) <= 16 or "kubectl" in f.lower():
            continue
        key = normalize(f)
        if key not in forbidden:
            forbidden.add(key)
            f = re.sub(r"\b[Tt]he SERVICE\b", "SERVICE", f)   # nobody says "the Grafana"
            good.append(f.replace("SERVICE", "{s}").replace("NUMBER", "{n}"))
    return good


def pull_model():
    """Waits for Ollama to start and pulls the model; repeating does not pull again."""
    for _ in range(120):
        try:
            req = urllib.request.Request("http://ollama.ollama:11434/api/pull",
                                         json.dumps({"model": "qwen3:4b", "stream": False}).encode())
            with urllib.request.urlopen(req, timeout=3600) as r:
                print("model:", json.load(r).get("status"))
                return
        except OSError as error:
            print("waiting for Ollama:", error)
            time.sleep(15)
    raise SystemExit("Ollama did not respond")


def main():
    pull_model()
    mark = lambda f: f.format(s="SERVICE", n="NUMBER")
    forbidden = {normalize(mark(f)) for _, _, fs in intents() for f in fs}   # includes the exam
    forbidden |= {normalize(f) for f in REFUSE_GENERAL}
    done = json.loads(OUTPUT.read_text()) if OUTPUT.exists() else {}
    for key, command, phrases in intents():
        if key in done:
            continue
        # The first intent is a sample, with little CPU; the rest waits for the training.
        is_sample = not done
        if not is_sample and not training_finished():
            print("waiting for the training to finish")
            while not training_finished():
                time.sleep(30)
        start = time.time()
        examples = [mark(f) for f in split(phrases, False)]
        for attempt in range(5):
            try:
                new, markers = ask(command, examples, threads=1 if is_sample else 4)
                break
            except (OSError, ValueError) as error:   # Ollama died or returned truncated JSON
                print("trying again:", error)
                time.sleep(20)
        else:
            raise SystemExit("Ollama failed 5 times in a row")
        done[key] = keep_good(new, markers, forbidden)
        OUTPUT.write_text(json.dumps(done, indent=1))
        print(f"{len(done[key]):2d}/15 accepted in {time.time() - start:.0f}s  {key}")
    print("total:", sum(map(len, done.values())))


if __name__ == "__main__":
    main()
