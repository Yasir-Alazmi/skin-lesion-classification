#!/usr/bin/env bash
# Deploy the service image to a throwaway kind cluster, wait for 2 ready pods, call /predict.
#   docker build -t skin-lesion .   # or any image tagged skin-lesion:latest
#   bash k8s/smoke.sh               # KEEP_CLUSTER=1 to leave the cluster running afterwards
# Needs docker, kind and kubectl. Research demo only: not a medical device.
set -euo pipefail
cd "$(dirname "$0")/.."
CLUSTER=skin-lesion
PORT=${PORT:-8081}

cleanup() {
  [ -n "${PF:-}" ] && kill "$PF" 2>/dev/null || true
  [ "${KEEP_CLUSTER:-0}" = 1 ] || kind delete cluster --name "$CLUSTER"
}
kind create cluster --name "$CLUSTER" --config k8s/kind-config.yaml --wait 300s
trap cleanup EXIT  # only after our create succeeded, so an existing cluster is never deleted
kind load docker-image skin-lesion:latest --name "$CLUSTER"
kubectl apply -f k8s/deployment.yaml -f k8s/service.yaml
if ! kubectl rollout status deployment/skin-lesion --timeout=300s; then
  kubectl describe pods -l app=skin-lesion; kubectl logs -l app=skin-lesion --tail=50; exit 1
fi
kubectl get pods -l app=skin-lesion -o wide

kubectl port-forward service/skin-lesion "$PORT":80 >/dev/null &
PF=$!
for _ in $(seq 30); do curl -sf "localhost:$PORT/health" >/dev/null && break; sleep 1; done
curl -sf -F file=@data/samples/sample_mel.jpg "localhost:$PORT/predict" | python -c "
import json, sys
d = json.load(sys.stdin)
print(json.dumps(d))
assert d['prediction'] in ['nv', 'mel', 'bkl', 'bcc', 'akiec', 'vasc', 'df'], d
print('OK', d['prediction'])"
