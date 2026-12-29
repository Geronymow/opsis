"""Operator guarantees: read-only or a listed action, separate exam, only the answer is graded."""

import random
import re
import unittest

from commands import (SMALL_TALK, FORMAL, GENERAL_ACTIONS, GENERAL_READS, HELPER, REFUSAL, REFUSE_GENERAL, REFUSE_SERVICE, SERVICE_ACTIONS, SERVICE_READS, action_commands,
                      finish, normalize, read_commands, sample, split)
from tokenizer import Tokenizer
from replies import OUTCOMES, REPLIES, outcome_of, placeholders, sample_reply
from train import CHARS, CONTEXT, IGNORE, REPLY_SHARE, build_batch

READ_ONLY = re.compile(
    r"^(kubectl (-n \S+ )?(get|logs|describe|top) |free |df |uptime$|cat /(sys|etc/os-release)|ps aux|ip -4 -br addr$"
    r"|ss -tln$|uname -r$|systemctl status |last reboot|apt list "
    r"|nslookup google.com 192.168.15.7$|ping -c 3 1.1.1.1$|systemctl --failed |journalctl -p err -n 20 )"
)


class OperatorTests(unittest.TestCase):
    def test_read_commands_only_read(self):
        for command in read_commands():
            self.assertRegex(command, READ_ONLY)
            self.assertNotRegex(command, r"[;&>`$]")
            for after in command.split("|")[1:]:
                self.assertRegex(after.strip(), r"^(head|grep -i error)$")

    def test_actions_are_only_the_agreed_ones(self):
        for action in action_commands():
            self.assertRegex(action, r"^(kubectl -n [a-z-]+ rollout restart (deploy|ds)/[a-z-]+|sudo k3s crictl rmi --prune"
                                     r"|kubectl -n opsis patch job/training -p '{\"spec\":{\"suspend\":(true|false)}}')$")
        self.assertFalse(set(action_commands()) & set(read_commands()))

    def test_every_sampled_command_is_listed(self):
        rng = random.Random(3)
        allowed = {re.sub(r"--tail=(\d+|\{n\})", "--tail=N", c) for c in read_commands() + action_commands() + [REFUSAL, *SMALL_TALK]}
        for i in range(30000):
            self.assertIn(re.sub(r"--tail=(\d+|\{n\})", "--tail=N", sample(rng, exam=i % 2 == 0)[1]), allowed)

    def test_formal_phrases_match_the_known_intents(self):
        known = {*SERVICE_READS, *SERVICE_ACTIONS, *GENERAL_ACTIONS, *GENERAL_READS, "REFUSE_SERVICE", "REFUSE_GENERAL"}
        self.assertEqual(set(FORMAL), known)
        for command, phrases in FORMAL.items():
            per_service = "{o}" in command or command == "REFUSE_SERVICE"
            for phrase in phrases:
                self.assertEqual("{s}" in phrase, per_service, phrase)
                self.assertEqual("{n}" in phrase, "{n}" in command, phrase)

    def test_helper_phrases_stay_out_of_the_exam(self):
        """Ollama's phrases (training only) never repeat an exam phrase or another intent's phrase."""
        short = {**SERVICE_READS, **SERVICE_ACTIONS, **GENERAL_READS, **GENERAL_ACTIONS,
                 "REFUSE_SERVICE": REFUSE_SERVICE, "REFUSE_GENERAL": REFUSE_GENERAL}
        key = lambda p: normalize(p.replace("{s}", "SERVICE").replace("{n}", "NUMBER"))
        exam = {key(p) for k in FORMAL for p in split(short[k], True) + split(FORMAL[k], True, held_out=3)}
        owner = {key(p): k for k in FORMAL for p in short[k] + FORMAL[k]}
        self.assertLessEqual(set(HELPER), set(FORMAL))
        for command, phrases in HELPER.items():
            per_service = "{o}" in command or command == "REFUSE_SERVICE"
            for phrase in phrases:
                self.assertNotIn(key(phrase), exam, phrase)
                self.assertEqual(owner.get(key(phrase), command), command, phrase)
                self.assertEqual("{s}" in phrase, per_service, phrase)
                self.assertEqual("{n}" in phrase, "{n}" in command, phrase)

    def test_every_command_has_replies(self):
        """Version 7: each command knows its outcomes, and each reply uses only its own placeholders."""
        rng = random.Random(5)
        for _ in range(20000):
            self.assertIsNotNone(outcome_of(sample(rng)[1]))
        for outcome, (allowed, replies) in REPLIES.items():
            for text in replies:
                self.assertLessEqual(placeholders(text), set(allowed.split()), text)
                self.assertTrue(text.isascii() and text == text.strip() and text[-1] in ".:?!", text)
        used = {o for outcomes in OUTCOMES.values() for o in outcomes} | {"error"}
        self.assertEqual(used, set(REPLIES))

    def test_replies_fit_in_the_context(self):
        if not REPLY_SHARE:
            self.skipTest("this run does not teach replies")
        rng = random.Random(0)
        self.assertLessEqual(max(len(p) + len(r) + 2 for p, r in (sample_reply(rng) for _ in range(30000))), CONTEXT)

    def test_exam_does_not_leak_into_training(self):
        rng = random.Random(0)
        exam = {sample(rng, exam=True)[0] for _ in range(5000)}
        self.assertFalse(exam & {sample(rng)[0] for _ in range(30000)})

    def test_same_request_never_has_two_answers(self):
        rng, seen = random.Random(0), {}
        for _ in range(60000):
            request, command = sample(rng)
            self.assertEqual(seen.setdefault(request, command), command, request)

    def test_only_the_answer_is_graded(self):
        tok = Tokenizer(CHARS)
        _, y = build_batch([("uptime", "uptime"), ("show the uptime", "uptime")], tok)
        for row in y:
            self.assertEqual(tok.decode([i for i in row.tolist() if i != IGNORE]), "uptime\n")

    def test_numbers_are_copied_by_code(self):
        self.assertEqual(finish("logs --tail={n}", "Show me the last 169 lines"), "logs --tail=169")
        self.assertEqual(finish("logs --tail={n}", "Show me the last lines"), "logs --tail=50")
        self.assertEqual(finish("uptime", "uptime 12"), "uptime")

    def test_fits_in_the_context(self):
        rng = random.Random(0)
        self.assertLessEqual(max(len(r) + len(c) + 2 for r, c in (sample(rng) for _ in range(30000))), CONTEXT)


if __name__ == "__main__":
    unittest.main()
