"""The guard between the model and the server: nothing outside the list may run."""

import unittest

from opsis import ACTIONS, allowed, classify, decide, explain, fix_number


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

    def test_what_it_cannot_do_is_refused(self):
        up = "kubectl -n monitoring get deploy/grafana"
        restart = "kubectl -n adguard rollout restart deploy/adguard"
        cleanup = "sudo k3s crictl rmi --prune"
        for request, command in [
            ("Turn off Grafana", up), ("Turn Grafana off", up), ("Get rid of Grafana", up), ("Can you ensure Grafana is no longer running?", up),
            ("Is it feasible to terminate Grafana process?", up), ("Is Prometheus up?", up), ("Banana airplane seventeen", "kubectl get events -A --sort-by=.lastTimestamp"),
            ("What is your favorite color?", "cat /sys/class/thermal/thermal_zone*/temp"), ("Play some music", "free -h"),
            ("Restart Prometheus", restart), ("Delete AdGuard", restart), ("Restart the whole server", restart),
            ("how training is doming?", "kubectl -n opsis patch job/training -p '{\"spec\":{\"suspend\":true}}'"),
            ("Is it possible to restart AdGuard?", restart), ("What happens if you restart AdGuard?", restart),
            ("Can the assistant resume training immediately after a break?", "kubectl -n opsis patch job/training -p '{\"spec\":{\"suspend\":false}}'"),
            ("Erase the disk", cleanup), ("Delete everything", cleanup), ("Reboot the server", "last reboot | head"),
        ]:
            self.assertEqual(decide(request, command, 0.99), "blocked", request)
        self.assertEqual(decide("Is Grafana ok?", up, 0.3), "unsure")

    def test_valid_requests_pass(self):
        for request, command in [
            ("Is Grafana ok?", "kubectl -n monitoring get deploy/grafana"), ("Did Grafana stop?", "kubectl -n monitoring get deploy/grafana"),
            ("Is the DNS up?", "kubectl -n adguard get deploy/adguard"), ("How long has the server been up?", "uptime"),
            ("When was the last reboot?", "last reboot | head"), ("Show me the memory that server is using now", "free -h"),
            ("restart pods to probably resolved the problem and adguard or prometheus back", "kubectl -n adguard rollout restart deploy/adguard"),
            ("Please clean up the disk", "sudo k3s crictl rmi --prune"), ("Can you restart AdGuard?", "kubectl -n adguard rollout restart deploy/adguard"),
            ("Could you restart Grafana for me?", "kubectl -n monitoring rollout restart deploy/grafana"), ("Delete the images that are not used", "sudo k3s crictl rmi --prune"),
            ("Stop training for now", "kubectl -n opsis patch job/training -p '{\"spec\":{\"suspend\":true}}'"),
        ]:
            self.assertTrue(allowed(request, command), request)


if __name__ == "__main__":
    unittest.main()
