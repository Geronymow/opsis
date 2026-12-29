#!/bin/sh
export KUBECONFIG=${KUBECONFIG:-$HOME/.kube/config}
# Mostra o andamento do treino. Para atualizar sozinho: watch -n 10 ./status.sh
export IP=$(kubectl -n monitoring get svc prometheus -o jsonpath='{.spec.clusterIP}')
export ESTADO=$(kubectl -n gpteco get pods -l app=treino --no-headers 2>/dev/null | tail -1 | awk '{print $3}')
export INICIO=$(kubectl -n gpteco get job treino -o jsonpath='{.status.startTime}' 2>/dev/null)
export RODADA=$(kubectl -n gpteco get job treino -o jsonpath='{.spec.template.spec.containers[0].env[?(@.name=="RODADA")].value}' 2>/dev/null)
python3 - <<'P'
import json, os, urllib.parse, urllib.request
from datetime import datetime, timedelta, timezone

def q(expr):
    url = f"http://{os.environ['IP']}:9090/api/v1/query?" + urllib.parse.urlencode({"query": expr})
    r = json.load(urllib.request.urlopen(url, timeout=10))["data"]["result"]
    return float(r[0]["value"][1]) if r else None

def tempo(s):
    return f"{int(s // 3600)}h{int(s % 3600 // 60):02d}min"

R = f'rodada="{os.environ["RODADA"]}"'
print("rodada:    ", os.environ["RODADA"])
print("estado:    ", os.environ["ESTADO"] or "nenhum treino")
passo, alvo = q(f"treino_passo{{{R}}}"), q(f"treino_passos_alvo{{{R}}}")
if passo is None or not alvo:
    raise SystemExit("sem métricas agora (treino parado, terminado ou ainda preparando)")
f = passo / alvo
print(f"progresso:  [{'#' * int(f * 30):<30}] {f:.0%}  passo {passo:.0f} de {alvo:.0f}")
if os.environ["INICIO"]:
    inicio = datetime.fromisoformat(os.environ["INICIO"].replace("Z", "+00:00"))
    print("decorrido: ", tempo((datetime.now(timezone.utc) - inicio).total_seconds()))
ritmo = q(f"deriv(treino_passo{{{R}}}[5m])")
if ritmo and ritmo > 0:
    falta = (alvo - passo) / ritmo
    fim = datetime.now(timezone(timedelta(hours=-3))) + timedelta(seconds=falta)
    print(f"falta:      {tempo(falta)}, termina por volta das {fim:%H:%M} (Brasília), a {ritmo:.1f} passos/s")
for c in ("treino", "validacao"):
    v = q(f'treino_loss{{{R},conjunto="{c}"}}')
    if v is not None:
        print(f"loss {c + ':':<11}{v:.3f}")
v = q(f'treino_acerto{{{R},conjunto="validacao"}}')
if v is not None:
    print(f"acerto em frases inéditas: {v:.0%}")
P
