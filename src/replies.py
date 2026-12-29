"""Version 7: Opsis answers in formal English, like a professional assistant.

After a command runs, the terminal turns its output into an outcome ("internet:ok") and a
few facts. The model receives "request @ outcome" and writes the reply. Facts are
placeholders such as {avail} or {svc}: the terminal fills them in, so the model never
invents a number or a name.

The replies here were written by a human. Each outcome lists the placeholders it may use;
a reply may use fewer, never others.
"""

import random
import re

from commands import GENERAL_ACTIONS, REFUSAL, SERVICE_ACTIONS, SMALL_TALK, sample

# outcome -> (placeholders it may use, replies)
REPLIES = {
    # --- one service ---
    "status:up": ("svc ready", [
        "{svc} is up and running. I checked it just now: {ready} ready.",
        "Yes, {svc} is healthy. I verified it, and {ready} replicas are ready.",
        "{svc} is running normally, with {ready} ready.",
        "Good news: {svc} is up. I just checked, and {ready} are ready.",
    ]),
    "status:down": ("svc ready", [
        "{svc} is not healthy right now: only {ready} ready. I can restart it if you ask me to.",
        "I checked {svc}, and it is not fully running: {ready} ready. A restart may help; just ask.",
        "{svc} has a problem: {ready} ready. If you want, ask me to restart it.",
    ]),
    "logs": ("svc n", [
        "Here are the last {n} log lines of {svc}:",
        "These are the most recent {n} lines from the {svc} logs:",
        "Sure. The last {n} log lines of {svc} are below:",
    ]),
    "errors:found": ("svc count", [
        "I found {count} error lines in the recent {svc} logs. Here they are:",
        "{svc} logged {count} errors recently. These are the lines:",
        "Yes, there are {count} error lines in the {svc} logs:",
    ]),
    "errors:none": ("svc", [
        "I checked the recent {svc} logs and found no errors.",
        "Good news: {svc} has not logged any errors recently.",
        "There are no errors in the recent {svc} logs.",
    ]),
    "describe": ("svc", [
        "Here are the details of {svc}:",
        "This is the full description of {svc}:",
        "Sure. These are the details of {svc}:",
    ]),
    "version": ("svc image", [
        "{svc} is running the image {image}.",
        "The current version of {svc} is {image}.",
        "{svc} uses {image}. I read it from the running deployment.",
    ]),
    # --- the server ---
    "memory": ("avail total used", [
        "The server has {avail} of memory available, out of {total}. {used} are in use.",
        "There is {avail} of free memory right now, out of {total} in total.",
        "Memory looks like this: {used} in use and {avail} available, out of {total}.",
    ]),
    "disk": ("avail size pct", [
        "The disk has {avail} free, out of {size}. It is {pct} full.",
        "There is {avail} of free space on the disk, which is {pct} used.",
        "The disk is {pct} full: {avail} available out of {size}.",
    ]),
    "uptime": ("up load", [
        "The server has been up for {up}. The load average is {load}.",
        "It has been running for {up}, with a load average of {load}.",
        "Uptime is {up}, and the current load average is {load}.",
    ]),
    "temperature": ("temp", [
        "The CPU is at {temp} right now.",
        "The current CPU temperature is {temp}.",
        "I checked the sensors: the CPU is at {temp}.",
    ]),
    "processes:memory": ("", [
        "These are the processes using the most memory:",
        "Here are the processes with the highest memory use:",
    ]),
    "processes:cpu": ("", [
        "These are the processes using the most CPU:",
        "Here are the processes with the highest CPU use:",
    ]),
    "ip": ("ip", [
        "The server's IP address is {ip}.",
        "The server is reachable at {ip}.",
    ]),
    "ports": ("", [
        "These are the ports the server is listening on:",
        "Here are the open ports on the server:",
    ]),
    "kernel": ("kernel", [
        "The server is running Linux kernel {kernel}.",
        "The kernel version is {kernel}.",
    ]),
    "os": ("os", [
        "The server runs {os}.",
        "The operating system is {os}.",
    ]),
    "k3s:up": ("", [
        "Kubernetes (k3s) is running normally.",
        "Yes, k3s is up and healthy.",
    ]),
    "k3s:down": ("", [
        "k3s is not running properly. Here is its status:",
        "There is a problem with k3s. This is its status:",
    ]),
    "reboots": ("", [
        "These are the most recent reboots of the server:",
        "Here is the reboot history:",
    ]),
    "updates:some": ("count", [
        "There are {count} packages that can be upgraded. Here is the list:",
        "{count} updates are available:",
    ]),
    "updates:none": ("", [
        "The system is up to date. There are no pending upgrades.",
        "There are no updates to install right now.",
    ]),
    "pods": ("count", [
        "There are {count} pods in the cluster. Here they are:",
        "The cluster is running {count} pods:",
        "I counted {count} pods. This is the list:",
    ]),
    "nodes": ("", ["Here are the cluster nodes:", "These are the nodes in the cluster:"]),
    "namespaces": ("", ["Here are the namespaces:", "These are the namespaces in the cluster:"]),
    "services": ("", ["Here are the services in the cluster:", "These are all the services:"]),
    "ingresses": ("", ["These are the exposed hosts:", "Here are the ingresses and their hosts:"]),
    "volumes": ("", ["Here are the persistent volumes:", "These are the volumes in the cluster:"]),
    "pods:memory": ("", ["These are the pods using the most memory:", "Here is the memory use per pod:"]),
    "pods:cpu": ("", ["These are the pods using the most CPU:", "Here is the CPU use per pod:"]),
    "events": ("", ["These are the most recent cluster events:", "Here is what happened recently in the cluster:"]),
    "broken:none": ("", [
        "All pods are running. I did not find any with problems.",
        "Good news: every pod is running normally.",
    ]),
    "broken:some": ("count", [
        "I found {count} pods that are not running:",
        "{count} pods have problems. Here they are:",
    ]),
    "node:usage": ("cpu mem", [
        "The node is using {cpu} of its CPU and {mem} of its memory.",
        "Right now the server uses {cpu} of the CPU and {mem} of the memory.",
    ]),
    "training": ("", [
        "Here is the latest progress of my training:",
        "This is how my training is going:",
    ]),
    "dns:ok": ("", [
        "Yes, the DNS is resolving names. I just tested it with a lookup.",
        "Name resolution is working: I verified it with a DNS lookup.",
    ]),
    "dns:fail": ("", [
        "The DNS is not resolving names. I tried a lookup and it failed.",
        "Name resolution is failing: my DNS lookup did not get an answer.",
    ]),
    "internet:ok": ("", [
        "Yes, the internet is working. I just verified it using the ping command.",
        "The server is online. I pinged the internet and got answers.",
        "The internet connection is fine: my ping test succeeded.",
    ]),
    "internet:fail": ("", [
        "The internet is not working. I tried to ping and got no answer.",
        "The server seems to be offline: my ping test failed.",
    ]),
    "failed:none": ("", [
        "No system services have failed.",
        "All system services are fine. None have failed.",
    ]),
    "failed:some": ("count", [
        "{count} system services have failed:",
        "I found {count} failed system services:",
    ]),
    "syserrors": ("", [
        "These are the latest errors in the system log:",
        "Here are the most recent system errors:",
    ]),
    "jobs": ("", ["Here are the jobs in the cluster:", "These are the cluster jobs and their status:"]),
    # --- actions ---
    "restart:confirm": ("svc", [
        "I can restart {svc} for you. Its pods will be replaced one by one.",
        "Sure, I can restart {svc}. It may be unavailable for a few seconds.",
    ]),
    "restart:done": ("svc ready", [
        "Done. {svc} has been restarted and is running again, with {ready} ready.",
        "{svc} restarted successfully. {ready} are ready now.",
    ]),
    "restart:failed": ("svc", [
        "I restarted {svc}, but it did not come back in time. Please check it with: is {svc} up?",
        "The restart of {svc} did not finish as expected. You may want to check its logs.",
    ]),
    "cleanup:confirm": ("", [
        "I can remove the container images that are not in use. They are downloaded again if needed.",
        "Sure, I can clean up the unused images to free disk space.",
    ]),
    "cleanup:done": ("", [
        "Done. The unused images were removed.",
        "The cleanup is finished: unused images were removed from the disk.",
    ]),
    "pause:confirm": ("", [
        "I can pause my training. It will resume from the last checkpoint.",
        "Sure, I can put my training on hold.",
    ]),
    "pause:done": ("", ["Done. My training is paused.", "My training is now on hold."]),
    "resume:confirm": ("", [
        "I can resume my training from the last checkpoint.",
        "Sure, I can continue my training.",
    ]),
    "resume:done": ("", ["Done. My training is running again.", "My training has resumed."]),
    "cancelled": ("", ["Understood, I did not change anything.", "All right, nothing was done."]),
    "error": ("", [
        "I tried, but the command failed. Here is what it said:",
        "Something went wrong while I was checking. This is the error:",
    ]),
    # --- conversation ---
    "refuse": ("", [
        "Sorry, I can't do that. I can only read information about the server, restart a service, clean unused images, or pause and resume my training.",
        "I'm sorry, but that is outside what I can do. I can check the server and its services, restart a service, or clean unused images.",
        "Sorry, I can't help with that. I'm here to check and look after your home server.",
    ]),
    "greet": ("", [
        "Hello! I'm Opsis, the assistant for your home server. You can ask me, for example: is grafana up?",
        "Hi! I'm Opsis. I can check your server and its services. Try asking: how much memory is free?",
        "Hello! I can check the server, show logs, and restart a service when needed. What would you like to know?",
    ]),
    "thanks": ("", [
        "You're welcome! Let me know if you need anything else.",
        "Happy to help. Just ask if you need anything else.",
    ]),
}

TALK = {"# hello": "greet", "# thanks": "thanks"}
RESTART, CLEANUP = next(iter(SERVICE_ACTIONS)), "sudo k3s crictl rmi --prune"
PAUSE, RESUME = list(GENERAL_ACTIONS)[1:3]

# command (as in commands.py) -> outcomes it can have
OUTCOMES = {
    "kubectl -n {ns} get {o}": ["status:up", "status:down"],
    "kubectl -n {ns} logs {o} --tail=50": ["logs"],
    "kubectl -n {ns} logs {o} --tail={n}": ["logs"],
    "kubectl -n {ns} logs {o} --tail=500 | grep -i error": ["errors:found", "errors:none"],
    "kubectl -n {ns} describe {o}": ["describe"],
    "kubectl -n {ns} get {o} -o wide": ["version"],
    "free -h": ["memory"], "df -h /": ["disk"], "uptime": ["uptime"],
    "cat /sys/class/thermal/thermal_zone*/temp": ["temperature"],
    "ps aux --sort=-%mem | head": ["processes:memory"], "ps aux --sort=-%cpu | head": ["processes:cpu"],
    "ip -4 -br addr": ["ip"], "ss -tln": ["ports"], "uname -r": ["kernel"], "cat /etc/os-release": ["os"],
    "systemctl status k3s --no-pager": ["k3s:up", "k3s:down"], "last reboot | head": ["reboots"],
    "apt list --upgradable": ["updates:some", "updates:none"], "kubectl get pods -A": ["pods"],
    "kubectl get nodes -o wide": ["nodes"], "kubectl get ns": ["namespaces"], "kubectl get svc -A": ["services"],
    "kubectl get ingress -A": ["ingresses"], "kubectl get pvc -A": ["volumes"],
    "kubectl top pod -A --sort-by=memory": ["pods:memory"], "kubectl top pod -A --sort-by=cpu": ["pods:cpu"],
    "kubectl get events -A --sort-by=.lastTimestamp": ["events"],
    "kubectl get pods -A --field-selector=status.phase!=Running": ["broken:none", "broken:some"],
    "kubectl top node": ["node:usage"], "kubectl -n opsis logs job/training --tail=30": ["training"],
    "nslookup google.com 192.168.15.7": ["dns:ok", "dns:fail"], "ping -c 3 1.1.1.1": ["internet:ok", "internet:fail"],
    "systemctl --failed --no-pager": ["failed:none", "failed:some"], "journalctl -p err -n 20 --no-pager": ["syserrors"],
    "kubectl get jobs -A": ["jobs"],
    RESTART: ["restart:confirm", "restart:done", "restart:failed", "cancelled"],
    CLEANUP: ["cleanup:confirm", "cleanup:done", "cancelled"],
    PAUSE: ["pause:confirm", "pause:done", "cancelled"], RESUME: ["resume:confirm", "resume:done", "cancelled"],
    REFUSAL: ["refuse"], "# hello": ["greet"], "# thanks": ["thanks"],
}


def placeholders(reply):
    return set(re.findall(r"\{(\w+)\}", reply))


def outcome_of(command):
    """The OUTCOMES key of a filled command (namespaces, objects and numbers replaced)."""
    for key in OUTCOMES:
        pattern = re.escape(key.replace("{{", "{").replace("}}", "}"))
        pattern = pattern.replace(r"\{ns\}", r"\S+").replace(r"\{o\}", r"\S+").replace(r"\{n\}", r"(\d+|\{n\})")
        if re.fullmatch(pattern, command):
            return key
    return None


def sample_reply(rng, exam=False):
    """One ("request @ outcome", reply) pair. In the exam, request phrasings training never uses."""
    request, command = sample(rng, exam=exam)
    key = outcome_of(command)
    is_read = key not in (REFUSAL, *TALK, RESTART, CLEANUP, PAUSE, RESUME)
    outcome = "error" if is_read and rng.random() < 0.1 else rng.choice(OUTCOMES[key])   # a read rarely fails
    return f"{request} @ {outcome}", rng.choice(REPLIES[outcome][1])


def fill(reply, facts):
    """Puts the real values in place of the placeholders; an unknown one is left visible."""
    return re.sub(r"\{(\w+)\}", lambda m: str(facts.get(m[1], m[0])), reply)


if __name__ == "__main__":
    rng = random.Random(1)
    for _ in range(10):
        print("%-60s -> %s" % sample_reply(rng))
