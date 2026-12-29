![Opsis](assets/logo.jpeg)

# OPSIS — Homelab AI

A small GPT, written and trained from scratch, with no pretrained weights. It takes a
request in English and suggests the command to operate my home server:

    ./opsis.sh "is grafana up?"
    kubectl -n monitoring get deploy/grafana

The model only suggests. The terminal runs a command only if it is in a closed list, and
actions always ask for confirmation. Almost everything is read-only; the only actions are
restarting a service, removing unused container images, and pausing or resuming its own
training.

It runs entirely on `ubuntu-server` (k3s, 4 cores, 7 GB of RAM, no GPU).

## Files

| File | Role |
|---|---|
| `src/model.py` | the GPT: attention and blocks |
| `src/commands.py` | generates the "request -> command" pairs |
| `src/phrases.json` | formal ways of asking, reviewed by hand (the first ones were paraphrased by Ollama in version 1); the last ones of each list are the exam |
| `src/helper_phrases.json` | ways of asking proposed by Ollama, the training helper; training only, never the exam |
| `src/train.py` | training and exam |
| `src/corpus.py` | builds the English text read before the task (pre-training) |
| `src/ask.py` | answers a request |
| `src/server.py` | model service, reachable only from inside the server |
| `cli/guard.py` | plain rules that refuse what the model should have refused |
| `cli/opsis.py` | the interactive terminal: guard, confirmation, answers, history |
| `src/compare.py` | compares two runs on the same exams |
| `src/tricky.py` | counts the tricky questions from Ollama that a run answers with an action |
| `src/test_*.py` | run before every training; if they fail, it does not start |
| `src/check_commands.py` | runs the read-only commands on the server to validate them |
| `src/tokenizer.py` | turns characters into numbers and back |
| `helper/helper.py` | Ollama, the training helper: proposes phrases, reviews the history, tries tricky questions |
| `helper/ollama.yaml` | Ollama on the server, off by default |

## Usage (on the server, in `~/homelab/apps/opsis`)

    kubectl apply -k .                 # starts the training
    ./status.sh                        # progress, time left and accuracy
    ./opsis.sh "is grafana up?"        # asks the best checkpoint
    ./opsis                            # opens the interactive terminal

For another run, change `RUN` in `training.yaml` and recreate the Job, which is immutable:

    kubectl -n opsis delete job training && kubectl apply -k .

With the same `RUN`, training resumes from the last checkpoint.

## Sending changes to the server

    rsync -av --exclude .git ./ ubuntu-server:homelab/apps/opsis/

## Reading the accuracy

The exam uses ways of asking that never appear in training, and the command must come out
identical. If training accuracy rises while unseen phrases stall, the model is memorizing:
it needs more varied phrases, not more steps.

## Ollama: a training helper, not part of Opsis

Opsis is trained from scratch, and only Opsis answers in the terminal. Ollama, with a
small general model (`llama3.2:3b`), helps prepare its **training data**, and nothing else:

| Ollama does | Ollama never does |
|---|---|
| propose new ways of asking for each command | answer a request in the terminal |
| propose new requests that must be refused, and questions about an action that must be answered with a read | decide or run a command |
| point out answers in the history that look wrong | change Opsis's weights or its exam |
| write tricky questions and record the ones Opsis answers with an action | run during a training |

Its limits:

- **Plain rules first.** Every phrase must keep its placeholders, be short English, be new,
  and not resemble any exam phrase; otherwise it is dropped.
- **Actions need a human.** Phrases for reads, and refusals of clearly dangerous requests,
  are accepted by the rules. Phrases that could lead to an action, and other refusals,
  wait for `approve`: a wrong one would teach Opsis to run something it should not.
- **Training only.** Accepted phrases go to `src/helper_phrases.json`, which never feeds
  the exam: the exam stays written by people, so versions remain comparable.
- **Only between trainings.** It is off by default (`replicas: 0`), and the namespace quota
  does not fit Ollama and a training at the same time.

Usage, on the server:

    python3 helper/helper.py up        # start Ollama (refused while a training runs)
    python3 helper/helper.py phrases   # propose phrases
    python3 helper/helper.py approve   # a human decides on what waits for review
    python3 helper/helper.py review    # second look at the terminal history
    python3 helper/helper.py attack    # tricky questions against the model service
    python3 helper/helper.py down      # stop Ollama and free its memory

Then, on the Mac, `python3 helper/helper.py merge` brings the accepted phrases into the
repository for the next training.

## Text for pre-training

Since version 4, Opsis first reads about 20 million characters of English, then learns its
task. The text is built on the server by `src/corpus.py` and is not part of this repository:

- Kubernetes documentation, CC BY 4.0, https://github.com/kubernetes/website
- Simple English Wikipedia, CC BY-SA 4.0, https://huggingface.co/datasets/wikimedia/wikipedia
