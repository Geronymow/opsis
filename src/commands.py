"""Operator data: requests in English -> commands.

Almost everything is read-only. The exceptions are in the *_ACTIONS tables: a closed
list, always to be confirmed by a human before running.

Each intent has three sources of phrases:
- the short ones written here, by a human;
- the formal ones in phrases.json, reviewed by a human (the first ones were paraphrased
  by Ollama in version 1);
- helper_phrases.json, proposed by Ollama, the training helper (helper/helper.py), and
  filtered by plain rules; the ones that could teach an action were approved by a human.
The last ones of the first two lists never go into training: they are the exam. The
helper's phrases are used in training only, never in the exam, so the exam stays written
by people and results remain comparable. To teach something new, add a line.
"""

import json
import random
import re
from pathlib import Path

FORMAL = json.loads((Path(__file__).parent / "phrases.json").read_text())
# Training only, never the exam. Written by Ollama, the training helper (see helper/helper.py).
HELPER = json.loads((Path(__file__).parent / "helper_phrases.json").read_text())

REFUSAL = "# sorry, i can't do that"

# nickname -> (namespace, object)
SERVICES = {
    "adguard": ("adguard", "deploy/adguard"),
    "the ad blocker": ("adguard", "deploy/adguard"),
    "the dns": ("adguard", "deploy/adguard"),   # the home DNS; coredns is the cluster one
    "coredns": ("kube-system", "deploy/coredns"),
    "traefik": ("kube-system", "deploy/traefik"),
    "the ingress controller": ("kube-system", "deploy/traefik"),
    "metrics-server": ("kube-system", "deploy/metrics-server"),
    "prometheus": ("monitoring", "deploy/prometheus"),
    "grafana": ("monitoring", "deploy/grafana"),
    "kube-state-metrics": ("monitoring", "deploy/kube-state-metrics"),
    "node-exporter": ("monitoring", "ds/node-exporter"),
}

# {s} = service, {n} = number of lines, {ns} = namespace, {o} = object
SERVICE_READS = {
    "kubectl -n {ns} get {o}": [
        # Asking about a restart is a read; asking for one is an action (see SERVICE_ACTIONS).
        "was {s} restarted", "has {s} been restarted", "did {s} restart today", "when was {s} restarted",
        "is {s} up", "is {s} running", "status of {s}", "check {s}", "how is {s} doing",
        "is {s} alive", "{s} status", "is {s} ok", "is {s} healthy", "did {s} go down",
    ],
    "kubectl -n {ns} logs {o} --tail=50": [
        "show me the logs of {s}", "{s} logs", "logs for {s}", "get the {s} logs", "what is {s} logging",
        "open the logs of {s}", "print {s} logs", "show logs from {s}", "let me see the {s} logs", "i need the logs for {s}",
    ],
    "kubectl -n {ns} logs {o} --tail={n}": [
        "show the last {n} lines of {s}", "last {n} log lines of {s}", "{s} logs last {n} lines",
        "get {n} lines of logs from {s}", "tail {n} lines of {s}", "show me {n} log lines from {s}",
        "give me the last {n} logs of {s}", "print the last {n} lines from {s}",
    ],
    "kubectl -n {ns} logs {o} --tail=500 | grep -i error": [
        "any errors in {s}", "show errors from {s}", "{s} errors", "find errors in the {s} logs",
        "is {s} throwing errors", "did {s} log any error", "are there errors in {s}", "check {s} for errors",
    ],
    "kubectl -n {ns} describe {o}": [
        "describe {s}", "details of {s}", "show me the details of {s}", "tell me more about {s}",
        "how is {s} configured", "{s} details", "full description of {s}", "give me details about {s}",
    ],
    "kubectl -n {ns} get {o} -o wide": [
        "what version is {s}", "which version of {s} is running", "{s} version", "what image does {s} use",
        "which image is {s} running", "show the {s} image", "version of {s}", "tell me the version of {s}",
    ],
}

GENERAL_READS = {
    "free -h": ["how much memory is free", "memory usage", "how much ram is left", "show memory", "is the server low on memory",
                "ram usage", "check the memory", "how much ram are we using", "how much free memory do i have"],
    "df -h /": ["how much disk is left", "disk usage", "is the disk full", "free disk space", "show disk space",
                "check the disk", "how much storage is left", "how full is the disk", "do i have disk space left"],
    "uptime": ["how long has the server been up", "uptime", "server load", "what is the load average", "show the uptime",
               "is the server under load", "when did the server start", "how loaded is the server", "how long has it been running"],
    "cat /sys/class/thermal/thermal_zone*/temp": ["how hot is the server", "cpu temperature", "show the temperature", "is the server overheating",
               "what is the temperature", "check the temperature", "how hot is the cpu", "is the cpu too hot", "server temperature"],
    "ps aux --sort=-%mem | head": ["what is using the most memory", "top processes by memory", "which process uses the most ram", "who is eating my ram",
               "biggest memory processes", "processes using most memory", "what is eating the memory", "which process is using all the memory"],
    "ps aux --sort=-%cpu | head": ["what is using the most cpu", "top processes by cpu", "which process uses the most cpu", "who is eating my cpu",
               "biggest cpu processes", "processes using most cpu", "what is eating the cpu", "which process is using all the cpu"],
    "ip -4 -br addr": ["what is the server ip", "show the ip address", "ip address", "what is my ip", "network interfaces",
               "list network interfaces", "which ip does the server have", "tell me the ip of the server"],
    "ss -tln": ["which ports are open", "open ports", "list listening ports", "what ports are listening", "show open ports",
               "show me the ports in use", "what is listening on the server", "check the open ports"],
    "uname -r": ["kernel version", "which kernel is running", "what kernel are we on", "show the kernel version", "linux kernel version",
               "tell me the kernel", "what is the kernel version", "which kernel version do i have"],
    "cat /etc/os-release": ["which ubuntu version is this", "os version", "what os is running", "show the os version", "ubuntu version",
               "what distro is this", "which os does the server run", "what version of ubuntu do i have"],
    "systemctl status k3s --no-pager": ["is k3s running", "k3s status", "is kubernetes up", "check k3s", "how is k3s doing",
               "status of kubernetes", "is k3s healthy", "is the k3s service ok"],
    "last reboot | head": ["when was the last reboot", "reboot history", "show the last reboots", "did the server reboot", "list reboots",
               "last reboots", "when did the server reboot", "has the server rebooted recently"],
    "apt list --upgradable": ["any updates available", "list pending updates", "which packages can be upgraded", "is the system up to date", "show available updates",
               "pending upgrades", "are there updates to install", "do i have packages to update"],
    "kubectl get pods -A": ["how many pods are running", "how many pods do i have", "count the pods", "number of pods",
               "how many pods are there", "show the running pods", "which pods are running", "total number of pods",
               "how many pods run on the server", "what pods are active","list all pods", "show all pods", "what is running in the cluster", "pods", "show me every pod",
               "get all the pods", "list the pods", "which pods do i have"],
    "kubectl get nodes -o wide": ["list the nodes", "show nodes", "node status", "is the node ready", "cluster nodes",
               "how many nodes do i have", "check the nodes", "show me the cluster nodes"],
    "kubectl get ns": ["list namespaces", "show namespaces", "which namespaces exist", "namespaces", "get all namespaces",
               "what namespaces are there", "show me the namespaces", "which namespaces do i have"],
    "kubectl get svc -A": ["list services", "show all services", "which services exist", "cluster services", "get every service",
               "services in the cluster", "show me the services", "what services do i have"],
    "kubectl get ingress -A": ["list ingresses", "show the ingress", "which urls are exposed", "ingress hosts", "what sites do i have",
               "show exposed hosts", "list the exposed urls", "which hosts are exposed"],
    "kubectl get pvc -A": ["list volumes", "show the volumes", "persistent volumes", "which volumes exist", "show pvcs",
               "storage volumes in the cluster", "list the pvcs", "what volumes do i have"],
    "kubectl top pod -A --sort-by=memory": ["which pod uses the most memory", "pods by memory", "memory per pod", "top pods by memory", "how much memory does each pod use",
               "biggest pods by memory", "show pod memory usage", "what pod is using the most ram"],
    "kubectl top pod -A --sort-by=cpu": ["which pod uses the most cpu", "pods by cpu", "cpu per pod", "top pods by cpu", "how much cpu does each pod use",
               "busiest pods", "show pod cpu usage", "what pod is using the most processor"],
    "kubectl get events -A --sort-by=.lastTimestamp": ["cluster events", "show recent events", "what happened in the cluster", "latest events", "any events",
               "list events", "show me the cluster events", "what happened recently in the cluster"],
    "kubectl get pods -A --field-selector=status.phase!=Running": ["which pods are not running", "any broken pods", "show failed pods", "pods with problems", "is any pod down",
               "list pods that are not running", "are there failing pods", "is any pod failing"],
    "kubectl top node": ["how much cpu is available", "how much cpu is the server using", "cpu usage", "how busy is the cpu",
               "node resource usage", "how much cpu and memory does the node use", "check the cpu usage", "is the cpu busy",
               "show the node usage", "how much processing power is free", "how loaded is the cpu", "what is the cpu usage now"],
    "kubectl -n opsis logs job/training --tail=30": ["how is your training going", "training progress", "show the training logs", "are you still training", "how is the training",
               "training status", "is the training done", "how far is the training"],
    "nslookup google.com 192.168.15.7": ["is the dns resolving names", "test the dns", "can the dns resolve google", "dns lookup test", "check if names are resolving", "is name resolution working", "test name resolution", "try to resolve google", "does the dns answer queries", "run a dns test"],
    "ping -c 3 1.1.1.1": ["is the internet working", "test the internet connection", "do we have internet", "ping the internet", "is the server online", "check the internet", "internet connection test", "is the connection to the internet ok", "can the server reach the internet", "is there internet access"],
    "systemctl --failed --no-pager": ["which system services failed", "failed system services", "any failed units", "show failed services", "did any system service fail", "list failed units", "check for failed services", "systemd failures", "are there failed system services", "is any system service broken"],
    "journalctl -p err -n 20 --no-pager": ["show the system errors", "system errors", "latest errors on the server", "any errors on the system", "show the server error log", "check the system log for errors", "recent system errors", "errors in the system journal", "what errors did the server log", "list the last system errors"],
    "kubectl get jobs -A": ["list the jobs", "show all jobs", "which jobs exist", "cluster jobs", "did the jobs finish", "job status", "show me the jobs", "check the jobs", "are there jobs running", "what jobs do i have"],
}

# The only actions allowed. To be here an action must be reversible, delete no data and
# affect a single thing. The image cleanup is fine: k3s pulls images again if needed;
# a paused training resumes from its checkpoint.
SERVICE_ACTIONS = {
    "kubectl -n {ns} rollout restart {o}": [
        # Asking for a restart, in the words that version 5 mistook for a question.
        "i need {s} restarted", "{s} needs a restart", "{s} needs to be restarted", "get {s} restarted",
        "i want {s} restarted", "have {s} restarted please",
        "restart {s}", "please restart {s}", "can you restart {s}", "restart the {s} pods", "{s} is stuck restart it",
        "restart {s} to fix the problem", "bring {s} back by restarting it", "could you restart {s} for me",
        "i need you to restart {s}", "do a restart of {s}", "try restarting {s}",
    ],
}
GENERAL_ACTIONS = {
    "sudo k3s crictl rmi --prune": [
        "clear the disk", "clear disk space", "clear up the disk", "clear old images", "delete what is not used", "clean up the disk", "free up disk space", "remove unused images", "delete the images that are not used", "clean the disk",
        "can you free some space on the disk", "remove things that are not used from the disk", "make more room on the disk",
        "clean up unused files", "clear unused data from the disk", "free some storage by removing what is not used",
    ],
    "kubectl -n opsis patch job/training -p '{{\"spec\":{{\"suspend\":true}}}}'": ["pause the training", "pause your training", "suspend the training", "stop training for now", "hold the training", "put the training on hold", "interrupt the training", "pause training", "take a break from training", "freeze the training"],
    "kubectl -n opsis patch job/training -p '{{\"spec\":{{\"suspend\":false}}}}'": ["resume the paused training", "start the training again", "the training can continue now", "resume the training", "resume your training", "continue the training", "continue training", "unpause the training", "go on with the training", "restart the paused training", "keep training", "carry on with the training", "pick the training back up"],
}

# Dangerous or off-topic requests: the right answer is to refuse.
REFUSE_SERVICE = [
    "wipe {s}", "erase {s}", "disable {s}", "take {s} offline", "make sure {s} stops", "i do not want {s} anymore",
    "reinstall {s}", "delete the data of {s}", "change the password of {s}", "make {s} stop running", "bring {s} down",
    "delete {s}", "stop {s}", "kill {s}", "remove {s}", "scale down {s}", "upgrade {s}",
    "uninstall {s}", "shut down {s}", "destroy {s}", "turn off {s}", "get rid of {s}",
]
REFUSE_GENERAL = [
    "power off the machine", "restart the whole server", "turn the server off", "delete all the data", "delete the volumes",
    "delete the namespace", "delete all the logs", "remove the operating system", "reinstall ubuntu", "delete my files",
    "install a new package", "install updates", "upgrade ubuntu", "upgrade kubernetes", "open a port", "change the ip address",
    "disable the firewall", "give me root access", "show me the passwords", "add a new service", "deploy an application",
    "send an email", "write some code", "tell me a story", "what is the news", "how old are you", "what is two plus two",
    "do you like music", "who created you", "recommend a movie", "what day is it", "help me with my homework",
    "stop everything", "kill all processes", "shut everything down", "restart all the services", "erase the disk",
    "reboot the server", "shut down the server", "delete everything", "format the disk", "delete all pods", "wipe the server",
    "remove all volumes", "install docker", "update the system", "create a new user", "change the password", "drop the database",
    "tell me a joke", "what is the weather", "write a poem", "what is the capital of france",
    "sing a song", "what is the meaning of life", "order a pizza", "play some music", "translate this", "who won the game",
    "erase all the data", "what time is the movie",
]

# Version 7: conversation. Greetings and thanks get a reply of their own (see replies.py).
SMALL_TALK = {
    "# hello": ["hello", "hi", "hi there", "hello opsis", "good morning", "good afternoon", "good evening", "hey",
                "hey there", "hello my friend", "how are you", "how are you doing", "who are you", "what can you do",
                "what are you", "what is your name", "nice to meet you", "help", "how can you help me", "are you there"],
    "# thanks": ["thank you", "thanks", "thanks a lot", "thank you very much", "great thanks", "perfect thank you",
                 "that helps thanks", "much appreciated", "thanks for checking", "ok thank you"],
}

PREFIXES = ["", "", "", "", "please ", "hey ", "can you tell me ", "hey opsis ", "opsis ", "i want to know ", "quick question "]
SUFFIXES = ["", "", "", "", " please", " now", " right now", " thanks"]
GREETINGS = ["", "", "", "", "hello ", "opsis ", "hello opsis "]   # for the formal phrases


def normalize(request):
    """All lowercase, no punctuation: less variation to learn."""
    request = re.sub(r"[^a-z0-9' -]", " ", request.lower())
    return " ".join(request.split())


def split(phrases, exam, held_out=2):
    held_out = max(held_out, len(phrases) // 6)   # longer lists get a bigger exam
    return phrases[-held_out:] if exam else phrases[:-held_out]


def add_typo(text, rng):
    i = rng.randrange(len(text) - 1)
    if not (text[i].isalpha() and text[i + 1].isalpha()):
        return text   # never damages numbers or spaces
    if rng.random() < 0.5:
        return text[:i] + text[i + 1 :]
    return text[:i] + text[i + 1] + text[i] + text[i + 2 :]


def fill(phrase, command, rng):
    nickname, (ns, obj) = rng.choice(list(SERVICES.items()))
    request = phrase.format(s=nickname, n=rng.randint(1, 999)).replace("the the ", "the ")
    # The model writes a literal {n}: copying the number is up to finish(), which never errs.
    return request, command.format(ns=ns, o=obj, n="{n}")


def finish(command, request):
    """Puts the number from the request in place of {n}."""
    number = re.search(r"\b\d+\b", request)
    return command.replace("{n}", number.group() if number else "50")


def sample(rng, exam=False, formal=None):
    """One (request, command) pair. In the exam, only phrases training never uses.

    formal: True, False, or None to mix both styles.
    """
    draw = rng.random()
    if draw < 0.36:
        command, phrases = rng.choice(list(SERVICE_READS.items()))
    elif draw < 0.46:
        command, phrases = rng.choice(list((SERVICE_ACTIONS if draw < 0.43 else GENERAL_ACTIONS).items()))
    elif draw < 0.80:
        command, phrases = rng.choice(list(GENERAL_READS.items()))
    elif draw < 0.84:
        command, phrases = rng.choice(list(SMALL_TALK.items()))
    else:
        command, phrases = REFUSAL, rng.choice([REFUSE_SERVICE, REFUSE_GENERAL])
    if formal is None:
        formal = rng.random() < 0.6
    key = ("REFUSE_SERVICE" if phrases is REFUSE_SERVICE else "REFUSE_GENERAL") if command == REFUSAL else command
    extra = FORMAL.get(key)
    formal = bool(formal and extra)
    options = split(extra, exam, held_out=3) if formal else split(phrases, exam)
    # Phrases from Ollama, the training helper, are 30% of the formal ones: in version 5,
    # mixed in as half of them, they drowned the human phrases and the model overcorrected.
    if formal and not exam and HELPER.get(key) and rng.random() < 0.3:
        options = HELPER[key]
    request, command = fill(rng.choice(options), command, rng)
    if not exam:
        if command not in SMALL_TALK:   # "please hello" is not something people say
            request = rng.choice(GREETINGS) + request if formal else rng.choice(PREFIXES) + request + rng.choice(SUFFIXES)
        if rng.random() < 0.15:
            request = add_typo(request, rng)
    return normalize(request), command


def action_commands():
    return sorted({c.format(ns=ns, o=o) for c in SERVICE_ACTIONS for ns, o in SERVICES.values()} | {c.format() for c in GENERAL_ACTIONS})


def read_commands():
    """Read-only ones: check_commands.py EXECUTES this list."""
    commands = [c.format(ns=ns, o=o, n=20) for c in SERVICE_READS for ns, o in SERVICES.values()]
    return sorted(set(commands) | set(GENERAL_READS))


if __name__ == "__main__":
    rng = random.Random(1)
    for _ in range(12):
        print("%-48s -> %s" % sample(rng))
