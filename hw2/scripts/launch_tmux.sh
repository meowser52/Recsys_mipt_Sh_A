#!/usr/bin/env bash
# Run a python module in a detached tmux session on the large GPU with the most free memory.
# Usage (from hw2/):  scripts/launch_tmux.sh <session> <log-name> -m scripts.<module> [args...]
# Environment: PYTHON (interpreter, default "python"), WAIT_FOR (file that must exist before starting);
# TMPDIR, HF_HOME, JUPYTER_RUNTIME_DIR, IPYTHONDIR, MPLCONFIGDIR, XDG_CACHE_HOME are forwarded if set.
set -euo pipefail
cd "$(dirname "$0")/.."
session=$1; log=$2; shift 2
python_bin=${PYTHON:-python}
mkdir -p logs
cmd="export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=\${OMP_NUM_THREADS:-8} TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True;"
if [[ -n "${WAIT_FOR:-}" ]]; then
  cmd+=" while [[ ! -e '${WAIT_FOR}' ]]; do sleep 20; done;"
fi
# tmux sessions do not inherit the caller's environment: forward the scratch locations if set
for var in TMPDIR HF_HOME JUPYTER_RUNTIME_DIR IPYTHONDIR MPLCONFIGDIR XDG_CACHE_HOME; do
  if [[ -n "${!var:-}" ]]; then cmd+=" export ${var}='${!var}';"; fi
done
# only the large cards (A100 40 GB); the 11 GB cards of the server are too small for the pipeline
cmd+=" export CUDA_VISIBLE_DEVICES=\$(nvidia-smi --query-gpu=index,memory.total,memory.free --format=csv,noheader,nounits | awk -F', ' '\$2 >= 30000' | sort -t, -k3 -nr | head -1 | cut -d, -f1);"
cmd+=" echo GPU=\$CUDA_VISIBLE_DEVICES > logs/${log}.log; ${python_bin} -u $* >> logs/${log}.log 2>&1; echo EXIT=\$? >> logs/${log}.log"
tmux new-session -d -s "$session" "$cmd"
echo "started $session -> logs/${log}.log"
