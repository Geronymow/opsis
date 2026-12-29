"""Second opinion on the model's suggestion, with plain rules.

The model always suggests something, even for a request that makes no sense. A suggestion
only goes ahead if the request talks about the same thing and does not ask for something
forbidden. Otherwise the answer is "Sorry, I can't do that."
"""

import difflib
import re

from commands import FORMAL, GENERAL_ACTIONS, GENERAL_READS, HELPER, SERVICES, action_commands, normalize

# Words that say nothing about the topic of a request.
COMMON = set("""a about active all am an and any anything are as at available back be been by can check complete could current
currently did display do does each every exist find for from full get give go going has have hello help highest how i if in is
it its kindly know last latest let list many may me might moment more most much my need now of ok on one opsis or our out
please present provide request right running see server share show so some system tell than that the their there these thing things
this to too try up us use used uses using view want was we what when which who will with within working would you your""".split())

# Asked of a service or of the server, these are never allowed.
FORBIDDEN = re.compile(r"\b(delete|remove|erase|wipe|destroy|format|kill|terminate|eliminate|disable|stop|stops|uninstall|reinstall|"
                       r"install|upgrade|scale|password|offline|get rid|no longer|not want|turn(ing)? (\S+ ){0,3}(off|down)|"
                       r"(shut|bring|take|power)(ting|ing)? (\S+ ){0,3}(down|off))\b")
WHOLE_SERVER = re.compile(r"(^|\b(please|you|to|opsis) )(reboot|restart|shut|power) (\S+ ){0,2}(server|machine|system|everything|services)\b")
ALWAYS_FORBIDDEN = re.compile(r"\b(erase|wipe|destroy|format|kill|everything|all (the |my )?(data|files|volumes|pods|logs))\b")
QUESTION = re.compile(r"^(did|has|have|had|why|when|was|were|does)\b")   # "did grafana stop?" only asks
# A question never runs an action: "how is the training coming?" once paused the training.
# "Can you restart X?" asks for it; "can the assistant resume the training?" only asks about it
# (found by Ollama's tricky questions, helper/helper.py attack).
ASKS = re.compile(r"^(how|what|when|where|why|which|who|is|are|was|were|did|does|has|have|had|(can|could) (?!you\b|opsis\b))\b")
ACTIONS = set(action_commands())


def words(text):
    return set(re.findall(r"[a-z0-9]+", normalize(re.sub(r"\{\w+\}", " ", text))))


def topics(phrases):
    return set().union(*(words(p) for p in phrases)) - COMMON


def topic_table(pick=lambda phrases: phrases):
    """command -> words that show the request is about it."""
    table = {}
    for command, phrases in {**GENERAL_READS, **GENERAL_ACTIONS}.items():
        key = command.format() if command in GENERAL_ACTIONS else command
        # Phrases from Ollama, the training helper, widen the topics of reads only: what
        # may lead to an action is decided by human phrases alone.
        helper = HELPER.get(command, []) if command in GENERAL_READS else []
        table[key] = topics(pick(phrases) + pick(FORMAL.get(command, [])) + helper)
    return table


TOPICS = topic_table()
CLEANUP = "sudo k3s crictl rmi --prune"


def mentions(request, vocabulary):
    said = words(request) - COMMON
    return any(w in vocabulary or (len(w) > 3 and difflib.get_close_matches(w, vocabulary, 1, 0.8)) for w in said)


def service_words(command):
    """Names of the service a command touches, or None if it is a general command."""
    m = re.search(r"-n (\S+) .*?((?:deploy|ds)/[\w-]+)", command)
    if not m:
        return None
    return set().union(*(words(name) for name, target in SERVICES.items() if target == m.groups())) - COMMON


def allowed(request, command, table=TOPICS):
    request = normalize(request)
    if command in ACTIONS and ASKS.search(request):
        return False
    service = service_words(command)
    if not mentions(request, service if service is not None else table.get(command, set())):
        return False
    if QUESTION.search(request):
        return service is not None and "rollout" not in command or command in GENERAL_READS
    if WHOLE_SERVER.search(request) and "job/training" not in command:
        return False
    if command in GENERAL_READS or command in table:
        return not ALWAYS_FORBIDDEN.search(request) or command in GENERAL_READS and not FORBIDDEN.search(request)
    return not FORBIDDEN.search(request)
