#!/bin/sh
export KUBECONFIG=${KUBECONFIG:-$HOME/.kube/config}
# Pergunta ao GPTeco, em inglês. Uso: ./gpteco.sh "is grafana up?"   Ele só sugere o comando.
POD=pergunta-$$
sed "s/name: gerar,/name: $POD,/; s/@TEMPERATURA@/0/" "$(dirname "$0")/gerar-pod.yaml" | kubectl apply -f - >/dev/null
kubectl -n gpteco wait --for=condition=Ready pod/$POD --timeout=60s >/dev/null &&
  kubectl -n gpteco exec $POD -- python -W ignore /codigo/perguntar.py "$*"
kubectl -n gpteco delete pod $POD --now >/dev/null
