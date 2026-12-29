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
| `src/phrases.json` | formal ways of asking; the first ones were paraphrased by a local model (Ollama, since removed), all were reviewed by hand |
| `src/train.py` | training and exam |
| `src/corpus.py` | builds the English text read before the task (pre-training) |
| `src/ask.py` | answers a request |
| `src/server.py` | model service, reachable only from inside the server |
| `cli/guard.py` | plain rules that refuse what the model should have refused |
| `cli/opsis.py` | the interactive terminal: guard, confirmation, answers, history |
| `src/compare.py` | compares two runs on the same exams |
| `src/test_*.py` | run before every training; if they fail, it does not start |
| `src/check_commands.py` | runs the read-only commands on the server to validate them |
| `src/tokenizer.py` | turns characters into numbers and back |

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

## Text for pre-training

Since version 4, Opsis first reads about 20 million characters of English, then learns its
task. The text is built on the server by `src/corpus.py` and is not part of this repository:

- Kubernetes documentation, CC BY 4.0, https://github.com/kubernetes/website
- Simple English Wikipedia, CC BY-SA 4.0, https://huggingface.co/datasets/wikimedia/wikipedia
