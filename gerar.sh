#!/bin/sh
export KUBECONFIG=${KUBECONFIG:-$HOME/.kube/config}
# Escreve com o modelo treinado. Uso: ./gerar.sh "Capitú"   (TEMPERATURA=0.5 deixa mais contido)
kubectl -n gpteco delete pod gerar --ignore-not-found >/dev/null
sed "s/@TEMPERATURA@/${TEMPERATURA:-0.8}/" "$(dirname "$0")/gerar-pod.yaml" | kubectl apply -f - >/dev/null
kubectl -n gpteco wait --for=condition=Ready pod/gerar --timeout=60s >/dev/null &&
  kubectl -n gpteco exec gerar -- python -W ignore /codigo/gerar.py "${1:-}"
kubectl -n gpteco delete pod gerar --now >/dev/null
