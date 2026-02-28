#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

PHASE="${1:-provisioning}"
if [[ "${PHASE}" != "provisioning" && "${PHASE}" != "runtime" && "${PHASE}" != "all" ]]; then
  echo "Usage: $0 [provisioning|runtime|all]"
  exit 1
fi

if [[ -f .env ]]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

required_commands=(python3 pip docker nvidia-smi curl)
for cmd in "${required_commands[@]}"; do
  if ! command -v "${cmd}" >/dev/null 2>&1; then
    echo "[bootstrap] Required command not found: ${cmd}"
    exit 1
  fi
done

if ! docker compose version >/dev/null 2>&1; then
  echo "[bootstrap] docker compose is required."
  exit 1
fi

mkdir -p models/acoustic models/reflex models/deliberation hf-cache logs

if [[ ! -d .venv ]]; then
  python3 -m venv .venv
fi

# shellcheck disable=SC1091
source .venv/bin/activate
install_python_deps() {
  python -m pip install --upgrade pip setuptools wheel
  python -m pip install -r requirements.txt
}

run_provisioning() {
  install_python_deps

  python scripts/preflight_strict.py --phase provisioning --check-model-access
  python scripts/download_models.py \
    --models-dir "${ROOT_DIR}/models" \
    --cache-dir "${ROOT_DIR}/hf-cache" \
    --manifest-path "${ROOT_DIR}/models/manifest.json"

  # Optional but recommended while online.
  docker compose pull searxng vllm_acoustic vllm_reflex vllm_deliberation || true
  docker build -f services/bot/Dockerfile -t voicebot-bot:local . || true

  echo "[bootstrap] Provisioning complete. Runtime can now run fully offline."
}

run_runtime() {
  python scripts/preflight_strict.py --phase runtime --check-model-artifacts --skip-vllm-flags

  # Start core runtime stack (SearXNG is optional profile 'rag').
  docker compose up -d vllm_acoustic vllm_reflex vllm_deliberation bot

  # Optional endpoint verification after startup.
  python scripts/preflight_strict.py --phase runtime --check-model-artifacts --check-endpoints --skip-vllm-flags

  echo "[bootstrap] Runtime startup complete."
}

if [[ "${PHASE}" == "provisioning" ]]; then
  run_provisioning
elif [[ "${PHASE}" == "runtime" ]]; then
  run_runtime
else
  install_python_deps
  run_provisioning
  run_runtime
fi
