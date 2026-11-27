#!/bin/bash
# Serve the bundle's checkpoint on the starVLA websocket protocol (deployment/model_server/server_policy.py), with the
# Cosmos3-Edge base weights taken from the bundle instead of the training machine's path.
# Usage: [PY=python] serve_policy.sh [--port 10093] [--use_bf16] [other server_policy.py arguments]
set -eo pipefail
BUNDLE=$(cd "$(dirname "$0")" && pwd)
CKPT=$(ls "${BUNDLE}"/model/checkpoints/*.pt | tail -1)
cd "${BUNDLE}/starVLA_src"
PYTHONPATH=. exec ${PY:-python} deployment/model_server/server_policy.py --ckpt_path "${CKPT}" \
  --config_override "framework.world_model.base_wm=${BUNDLE}/base_model/Cosmos3-Edge" --idle_timeout -1 "$@"
