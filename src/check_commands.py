"""Runs on the server every read-only command Opsis may suggest, to validate them."""

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from commands import read_commands


def run(command):
    try:
        r = subprocess.run(["bash", "-c", command], capture_output=True, text=True, timeout=20)
    except subprocess.TimeoutExpired:
        return command, "timed out"
    # grep returns 1 when it finds nothing: "no errors" is a valid answer.
    ok = r.returncode == 0 or ("| grep" in command and r.returncode == 1 and not r.stderr.strip())
    return command, None if ok else (r.stderr.strip() or f"exit code {r.returncode}")[:200]


with ThreadPoolExecutor(4) as pool:
    results = list(pool.map(run, read_commands()))
failures = [(c, e) for c, e in results if e]
for c, e in failures:
    print(f"FAILED  {c}\n        {e}")
print(f"{len(results) - len(failures)} of {len(results)} commands work")
sys.exit(bool(failures))
