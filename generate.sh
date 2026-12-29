#!/bin/sh
# Writes text with the warm-up model. Usage: ./generate.sh "Capitú"   (TEMPERATURE=0.5 is more restrained)
export KUBECONFIG=${KUBECONFIG:-$HOME/.kube/config}
POD=generate-$$
sed "s/name: helper,/name: $POD,/; s/@TEMPERATURE@/${TEMPERATURE:-0.8}/" "$(dirname "$0")/pod.yaml" | kubectl apply -f - >/dev/null
kubectl -n opsis wait --for=condition=Ready pod/$POD --timeout=60s >/dev/null &&
  kubectl -n opsis exec $POD -- python -W ignore /src/generate.py "${1:-}"
kubectl -n opsis delete pod $POD --now >/dev/null
