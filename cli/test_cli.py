"""The guard between the model and the server: nothing outside the list may run."""

import unittest

from opsis import ACTIONS, classify, explain, fix_number


class CliTests(unittest.TestCase):
    def test_only_listed_commands_pass(self):
        for bad in ("rm -rf /", "kubectl delete ns adguard", "free -h; reboot", "free -h ", "", "sudo reboot",
                    "kubectl -n adguard logs deploy/adguard --tail=5; reboot", "kubectl -n adguard logs deploy/adguard --tail=5\nreboot",
                    "kubectl -n adguard logs deploy/adguard --tail=$(reboot)", "kubectl -n adguard rollout restart deploy/adguard && reboot",
                    "kubectl -n kube-system logs deploy/adguard --tail=5"):
            self.assertEqual(classify(bad), "unknown", bad)

    def test_kinds(self):
        self.assertEqual(classify("free -h"), "read")
        self.assertEqual(classify("kubectl -n adguard logs deploy/adguard --tail=937"), "read")
        self.assertEqual(classify("kubectl -n adguard rollout restart deploy/adguard"), "action")
        self.assertEqual(classify("# sorry, i can't do that"), "refused")
        self.assertTrue(all(classify(a) == "action" for a in ACTIONS))

    def test_number_comes_from_the_request(self):
        logs = "kubectl -n monitoring logs deploy/prometheus --tail="
        self.assertEqual(fix_number(logs + "617", "Show the last 716 lines of Prometheus"), logs + "716")
        self.assertEqual(fix_number(logs + "617", "Show the last lines of Prometheus"), logs + "50")
        errors = logs + "500 | grep -i error"
        self.assertEqual(fix_number(errors, "Any errors in the last 3 hours?"), errors)

    def test_sentences(self):
        free = "      total used free shared buff/cache available\nMem:  7.1Gi 2.6Gi 1.0Gi 10Mi 4.7Gi 4.5Gi\nSwap: 4Gi 0 4Gi"
        self.assertEqual(explain("free -h", free), "4.5Gi of memory available, out of 7.1Gi (2.6Gi in use).")


if __name__ == "__main__":
    unittest.main()
