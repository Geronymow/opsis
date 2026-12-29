#!/bin/sh
# Asks Opsis, in English. Usage: ./opsis.sh "is grafana up?"   It only suggests the command.
export KUBECONFIG=${KUBECONFIG:-$HOME/.kube/config}
POD=ask-$$
sed "s/name: helper,/name: $POD,/; s/@TEMPERATURE@/0/" "$(dirname "$0")/pod.yaml" | kubectl apply -f - >/dev/null
kubectl -n opsis wait --for=condition=Ready pod/$POD --timeout=60s >/dev/null &&
  kubectl -n opsis exec $POD -- python -W ignore /src/ask.py "$*"
kubectl -n opsis delete pod $POD --now >/dev/null
