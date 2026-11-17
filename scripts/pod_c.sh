#!/usr/bin/env bash
# Exploratory Principle C runs on a RunPod pod (docs/decisions.md, 17 Nov). Each line of the list
# is the train.py overrides of one dev run; $PAR runs share the GPU. All carry post_freeze=true
# and write to results/dev/; finished runs are skipped and interrupted ones resume. Afterwards
# scripts/dev_c.py evaluates every finished EuroSAT record that has no results/dev_c/ file,
# including the records listed in $EXTRA (the finished C arms in results/runs/).
#   PAR=8 EXTRA="$(ls results/runs/C-*.json)" bash scripts/pod_c.sh results/pilot/sC3.txt
export FLYPRIOR_DATA=${FLYPRIOR_DATA:-/root/data} WANDB_MODE=offline OMP_NUM_THREADS=2
export UV_PROJECT_ENVIRONMENT=${UV_PROJECT_ENVIRONMENT:-/root/venv} UV_CACHE_DIR=/root/uvcache UV_PYTHON_INSTALL_DIR=/root/uvpython
cd "$(dirname "$0")/.."
mkdir -p results/logs/pilot
if [ -n "${1:-}" ]; then
    grep -v '^\s*\(#\|$\)' "$1" | xargs -P "${PAR:-8}" -L1 bash -c '
        log=results/logs/pilot/$(echo "$*" | md5sum | cut -c1-8).log
        echo "== $*" >> "$log"
        uv run --frozen python scripts/train.py "$@" post_freeze=true >> "$log" 2>&1 < /dev/null \
            || echo "FAILED: $*"' _
fi
todo=()
for f in results/dev/C-*.json ${EXTRA:-}; do
    [ -f "results/dev_c/$(basename "$f")" ] || ! grep -q '"finished"' "$f" || todo+=("$f")
done
[ ${#todo[@]} -eq 0 ] || uv run --frozen python scripts/dev_c.py "${todo[@]}"
echo "$(date -u +%H:%M) done: ${1:-evaluation only}"
