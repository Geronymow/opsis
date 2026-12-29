"""The Opsis terminal. Runs on the server, as the logged-in user.

The model only suggests. This program decides: a command runs only if it is in the closed
list from commands.py, and actions always ask for confirmation.
"""

import json
import os
import re
import readline  # noqa: F401  (arrow keys and history in input())
import sqlite3
import subprocess
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from commands import REFUSAL, action_commands, read_commands
from guard import allowed

os.environ.setdefault("KUBECONFIG", str(Path.home() / ".kube/config"))
MIN_CONFIDENCE = 0.5
SORRY = "Sorry, I can't do that."
TAIL = re.compile(r"(logs (?:deploy|ds)/\S+ --tail=)(?:\d+|\{n\})$")
READS = {TAIL.sub(r"\g<1>N", c) for c in read_commands()}
ACTIONS = set(action_commands())
COLOR = sys.stdout.isatty()
LOGO = """\
 ██████╗ ██████╗ ███████╗██╗███████╗
██╔═══██╗██╔══██╗██╔════╝██║██╔════╝
██║   ██║██████╔╝███████╗██║███████╗
██║   ██║██╔═══╝ ╚════██║██║╚════██║
╚██████╔╝██║     ███████║██║███████║
 ╚═════╝ ╚═╝     ╚══════╝╚═╝╚══════╝"""
HELP = """Ask in English, one thing at a time. Examples:
  Is Grafana ok?
  How much memory is available?
  Show me the last 20 lines of AdGuard
  Please restart Prometheus
Commands: /wrong marks the last answer as wrong, /help, /exit"""


def paint(text, code):
    return f"\033[{code}m{text}\033[0m" if COLOR else text


def dim(text):
    return paint(text, "2")


def fix_number(command, request):
    """Numbers come from the request, never from the model, which may shuffle digits."""
    number = re.search(r"\b\d{1,4}\b", request)
    return TAIL.sub(lambda m: m[1] + (number.group() if number else "50"), command)


def classify(command):
    if command == REFUSAL:
        return "refused"
    if command in ACTIONS:
        return "action"
    return "read" if TAIL.sub(r"\g<1>N", command) in READS else "unknown"


def run(command):
    try:
        r = subprocess.run(["bash", "-c", command], capture_output=True, text=True, timeout=30)
    except subprocess.TimeoutExpired:
        return False, "It took too long to answer."
    if r.returncode and not ("| grep" in command and not r.stderr.strip()):
        return False, (r.stderr or r.stdout).strip()
    return True, r.stdout.rstrip()


def name_of(target):
    return {"adguard": "AdGuard", "coredns": "CoreDNS"}.get(n := target.split("/")[1], n if "-" in n else n.capitalize())


def workload(command):
    """'Grafana is up: 1/1 pods ready.' from the real state of the cluster."""
    ns, target = re.search(r"-n (\S+) .*?((?:deploy|ds)/\S+)", command).groups()
    ok, out = run(f"kubectl -n {ns} get {target} -o json")
    if not ok:
        return out
    d = json.loads(out)
    s = d["status"]
    if target.startswith("ds/"):
        ready, wanted = s.get("numberReady", 0), s.get("desiredNumberScheduled", 0)
    else:
        ready, wanted = s.get("readyReplicas", 0), d["spec"]["replicas"]
    state = "is turned off" if wanted == 0 else "is up" if ready == wanted else "has a problem"
    return f"{name_of(target)} {state}: {ready}/{wanted} pods ready."


def explain(command, out):
    """Turns the raw output into a sentence when there is a simple one."""
    if re.fullmatch(r"kubectl -n \S+ get (deploy|ds)/\S+", command):
        return workload(command)
    if command == "free -h":
        m = out.splitlines()[1].split()
        return f"{m[6]} of memory available, out of {m[1]} ({m[2]} in use)."
    if command == "df -h /":
        d = out.splitlines()[1].split()
        return f"{d[3]} of disk available, out of {d[1]} ({d[4]} in use)."
    if command == "uptime":
        up = re.search(r"up\s+(.*?),\s+\d+ user", out)
        return f"Up for {up[1]}. Load average: {out.split('average:')[1].strip()}." if up else out.strip()
    if "thermal_zone" in command:
        return f"The hottest sensor reads {max(int(x) for x in out.split()) / 1000:.0f} °C."
    if "| grep -i error" in command and not out:
        return "No errors in the last 500 lines."
    lines = out.splitlines()
    return "\n".join(lines[:60] + ([dim(f"... {len(lines) - 60} more lines")] if len(lines) > 60 else [])) or "Nothing to show."


def confirmed(question):
    try:
        return input(question).strip().lower() in ("y", "yes")
    except (EOFError, KeyboardInterrupt):
        print()
        return False


def act(command):
    print(f"This will run: {paint(command, '33')}")
    if not confirmed("Confirm? [y/N] "):
        print("Cancelled.")
        return "cancelled"
    if subprocess.run(["bash", "-c", command], stdout=subprocess.DEVNULL).returncode:
        print(SORRY)
        return "failed"
    if "rollout restart" in command:
        print(dim("Restarting..."))
        subprocess.run(["bash", "-c", command.replace("rollout restart", "rollout status") + " --timeout=90s"],
                       stdout=subprocess.DEVNULL)
        print(workload(command))
    else:
        print("Done.")
    return "executed"


class History:
    """Every question is kept: the wrong ones become training data for the next version."""

    def __init__(self):
        folder = Path.home() / ".local/share/opsis"
        folder.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(folder / "history.db")
        self.db.execute("CREATE TABLE IF NOT EXISTS history (id INTEGER PRIMARY KEY, at TEXT DEFAULT CURRENT_TIMESTAMP, "
                        "run TEXT, request TEXT, command TEXT, confidence REAL, outcome TEXT, wrong INTEGER DEFAULT 0)")
        self.last = None

    def add(self, *row):
        self.last = self.db.execute("INSERT INTO history (run, request, command, confidence, outcome) VALUES (?,?,?,?,?)", row).lastrowid
        self.db.commit()

    def mark_wrong(self):
        if self.last is None:
            return "There is no answer to mark yet."
        self.db.execute("UPDATE history SET wrong = 1 WHERE id = ?", (self.last,))
        self.db.commit()
        return "Marked as wrong. It will help the next version."


def decide(request, command, confidence):
    """What to do with a suggestion. Anything but "read" and "action" is answered with SORRY."""
    kind = classify(command)
    if kind in ("refused", "unknown"):
        return kind
    if not allowed(request, command):
        return "blocked"
    return kind if confidence >= MIN_CONFIDENCE else "unsure"


def handle(url, request, history):
    body = json.dumps({"request": request[:300]}).encode()
    try:
        with urllib.request.urlopen(urllib.request.Request(url + "/ask", body, {"Content-Type": "application/json"}), timeout=30) as r:
            reply = json.load(r)
    except (OSError, ValueError) as error:
        print(f"{SORRY} {dim(f'The model is not answering: {error}')}")
        return
    command, confidence = fix_number(reply["command"], request), reply["confidence"]
    outcome = decide(request, command, confidence)
    if outcome == "action":
        outcome = act(command)
    elif outcome == "read":
        print(dim(f"$ {command}"))
        ok, out = run(command)
        print(explain(command, out) if ok else f"{SORRY}\n{dim(out)}")
        outcome = "executed" if ok else "failed"
    else:
        print(SORRY)
    history.add(reply["run"], request, command, confidence, outcome)


def main():
    ok, ip = run("kubectl -n opsis get svc opsis -o jsonpath='{.spec.clusterIP}'")
    url = f"http://{ip}:8000"
    try:
        with urllib.request.urlopen(url + "/healthz", timeout=10) as r:
            info = json.load(r)
    except (OSError, ValueError):
        sys.exit("The Opsis model is not running. Check it with: kubectl -n opsis get pods")
    history = History()
    print()
    for line in LOGO.splitlines():
        print("  " + paint(line, "1;97"))   # white, like the logo
    print("  Homelab AI")
    print(dim(f"  model {info['run']} · ask in English · /help · /exit") + "\n")
    while True:
        try:
            request = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if request in ("/exit", "/quit", "exit", "quit"):
            break
        if request == "/wrong":
            print(history.mark_wrong() + "\n")
        elif request.startswith("/"):
            print(HELP + "\n")
        elif request:
            handle(url, request, history)
            print()


if __name__ == "__main__":
    main()
