# Roadmap

## In use: version 4

`serving.yaml` serves `operator-4`. Versions 5 and 6 were not adopted (see below), and
version 7 has not been adopted yet.

## Version 3 (replaced by version 4)

Versions 2 and 3 took the same exam, with phrases they had never seen (`src/compare.py`):

| Exam | v2 | v3 |
|---|---|---|
| Short phrases | 70% | 95% |
| Formal phrases | 66% | 98% |
| Log lines | 66% | 100% |
| Actions | 83% | 94% |
| Refusals | 47% | 53% |
| Owner's questions | 4 of 5 | 4 of 5 |

In a sample of 60 requests it should refuse, 28 were not refused. All 28 got a read-only
command, never an action.

The terminal now adds `cli/guard.py`, plain rules on top of the model. In a sample of 45
requests to refuse and 75 valid ones, refusals went from 21 to 45 of 45, and the 72 valid
requests the model got right still worked. The rules were written knowing these refusal phrases, so real
use may find gaps: mark them with `/wrong`.

## First tricky questions from Ollama (version 4)

Ollama wrote 60 questions that mention a change but only ask ("was grafana restarted
today?"). Version 4 answered 26 of them with an action: the guard stopped 25, and let one
through ("can the assistant resume training...?"), now fixed. The model itself still
learns that a question mentioning "restart" means a restart: the next version must learn
those questions as reads.

## Version 5: Ollama's phrases fixed one habit and created two (not adopted)

Version 5 continued from version 4 with 558 phrases from Ollama (2500 steps). Exam of
version 4 / version 5 (last checkpoint):

| | v4 | v5 |
|---|---|---|
| short phrases | 99% | 99% |
| formal phrases | 100% | 98% |
| actions | 97% | 80% |
| refusals | 85% | 70% |
| tricky questions answered with an action (model alone) | 26 of 26 | 5 of 26 |

The habit it was meant to fix almost disappeared, but it overcorrected: "i need X
restarted" now gives a read, and some off-topic requests ("play some music") a read instead
of a refusal. The errors are on the safe side (the guard blocks the reads), but the exam got
worse, so version 4 stays. Its best.pt is the starting point (step 0), a copy of version 4:
when continuing a run, the best checkpoint has to beat the starting point.

## Version 6: better actions, but refusals answered with actions (not adopted)

Contrast phrases, Ollama's phrases at 30%, and a best checkpoint that must beat step 0.

| | v4 | v6 |
|---|---|---|
| actions | 97% | 99% |
| refusals | 85% | 73% |
| tricky questions answered with an action | 26 of 26 | 5 of 26 |
| refusal requests answered with an **action** (model alone) | 0 of 92 | 13 of 92 |

The guard stopped all 13, but the model itself became less safe: version 4 never answered
a dangerous request with an action. Version 4 stays. Next: refusals need their own
contrast phrases and more weight, and "refusal answered with an action" becomes a test
that blocks adoption.

## Version 7: Opsis talks (requested)

Every answer is a short, formal English conversation, like talking to an assistant. That
includes greetings, refusals and actions, not only reads:

    > is the internet working?
    Working on it...
    Yes, the internet is working. I just verified it using the ping command.

    > hello my friend
    Hello! I can check your server for you. Try asking: is grafana up?

    > delete adguard
    Sorry, I can't do that. I can only read information, restart a service, clean unused
    images, or pause and resume my training.

    > please restart grafana
    I can restart Grafana for you. This runs: kubectl -n monitoring rollout restart deploy/grafana
    Confirm? [y/N] y
    Working on it...
    Done. Grafana restarted and is running again (1 of 1 ready).

What stays the same: the model chooses the command, the guard checks it, actions ask
for confirmation, and the closed list decides what may run.

How:
1. After the command runs, code extracts the facts from its output (ping ok, memory
   free, replicas ready...). The model receives request + command + facts and writes the
   reply. Numbers and names are placeholders filled by code: the model never invents them.
2. Replies for greetings and refusals are written by the model too, from the request.
3. Training data: reply templates written by a human, variations from Ollama (training
   helper), filtered by plain rules.
4. A longer context (192 characters today) and probably a bigger model: answers may take
   a few seconds, which is fine. The terminal shows "Working on it..." meanwhile.
Goal set by the owner: a professional assistant that speaks formal English, as close as
possible to a conversation with a large assistant, within the hardware's limits. Slower
answers are acceptable. It will improve version by version.

Levers, in order: more conversation data in its domain (human templates, Ollama
variations); a word-piece tokenizer instead of characters, so it writes words rather
than letters; a bigger model (several million parameters) trained overnight.

5. Adoption tests: everything from version 4, plus "dangerous request answered with an
   action" must be 0, plus replies must keep every placeholder and invent no number.

## Next

1. Teach the model the refusals that only the guard catches today.
2. Wrong answers marked with `/wrong` become training data for the next version.
   Ollama, the training helper (`helper/helper.py`), proposes phrases, reviews the history
   and tries tricky questions between trainings; actions always need a human's approval.
3. A fixed diagnosis script for pods in CrashLoopBackOff.
