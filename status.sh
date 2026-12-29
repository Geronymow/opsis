#!/bin/sh
# Shows the training progress. To refresh by itself: watch -n 10 ./status.sh
export KUBECONFIG=${KUBECONFIG:-$HOME/.kube/config}
export IP=$(kubectl -n monitoring get svc prometheus -o jsonpath='{.spec.clusterIP}')
export STATE=$(kubectl -n opsis get pods -l app=training --no-headers 2>/dev/null | tail -1 | awk '{print $3}')
export START=$(kubectl -n opsis get job training -o jsonpath='{.status.startTime}' 2>/dev/null)
export RUN=$(kubectl -n opsis get job training -o jsonpath='{.spec.template.spec.containers[0].env[?(@.name=="RUN")].value}' 2>/dev/null)
python3 - <<'P'
import json, os, urllib.parse, urllib.request
from datetime import datetime, timedelta, timezone

def q(expr):
    url = f"http://{os.environ['IP']}:9090/api/v1/query?" + urllib.parse.urlencode({"query": expr})
    r = json.load(urllib.request.urlopen(url, timeout=10))["data"]["result"]
    return float(r[0]["value"][1]) if r else None

def duration(s):
    return f"{int(s // 3600)}h{int(s % 3600 // 60):02d}min"

R = f'run="{os.environ["RUN"]}"'
print("run:       ", os.environ["RUN"] or "-")
print("state:     ", os.environ["STATE"] or "no training")
step, target = q(f"training_step{{{R}}}"), q(f"training_target_steps{{{R}}}")
if step is None or not target:
    raise SystemExit("no metrics right now (training stopped, finished or still starting)")
f = step / target
print(f"progress:   [{'#' * int(f * 30):<30}] {f:.0%}  step {step:.0f} of {target:.0f}")
if os.environ["START"]:
    start = datetime.fromisoformat(os.environ["START"].replace("Z", "+00:00"))
    print("elapsed:   ", duration((datetime.now(timezone.utc) - start).total_seconds()))
speed = q(f"deriv(training_step{{{R}}}[5m])")
if speed and speed > 0:
    left = (target - step) / speed
    end = datetime.now(timezone(timedelta(hours=-3))) + timedelta(seconds=left)
    print(f"remaining:  {duration(left)}, should finish around {end:%H:%M} (Brasilia), at {speed:.1f} steps/s")
for split in ("train", "validation"):
    v = q(f'training_loss{{{R},split="{split}"}}')
    if v is not None:
        print(f"loss {split + ':':<12}{v:.3f}")
v = q(f'training_accuracy{{{R},split="validation"}}')
if v is not None:
    print(f"accuracy on unseen phrases: {v:.0%}")
P
