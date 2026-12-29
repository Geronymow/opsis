#!/bin/sh
export KUBECONFIG=${KUBECONFIG:-$HOME/.kube/config}
# Pergunta ao Opsis, em inglês. Uso: ./opsis.sh "is grafana up?"   Ele só sugere o comando.
POD=pergunta-$$
sed "s/name: gerar,/name: $POD,/; s/@TEMPERATURA@/0/" "$(dirname "$0")/gerar-pod.yaml" | kubectl apply -f - >/dev/null
kubectl -n opsis wait --for=condition=Ready pod/$POD --timeout=60s >/dev/null &&
  kubectl -n opsis exec $POD -- python -W ignore /codigo/perguntar.py "$*"
kubectl -n opsis delete pod $POD --now >/dev/null
