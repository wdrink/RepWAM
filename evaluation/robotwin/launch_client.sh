#!/bin/bash
export LD_LIBRARY_PATH=/usr/lib64:/usr/lib:$LD_LIBRARY_PATH

save_root=${1:-./results}
task_name=${2:-adjust_bottle}
seed=${3:-0}

PYTHONWARNINGS=ignore::UserWarning \
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 exec python -m evaluation.robotwin.eval_polict_client_openpi \
    --config policy/ACT/deploy_policy.yml --policy_name ACT \
    --host "${HOST:-127.0.0.1}" --port "${PORT:-29056}" \
    --task_name "$task_name" --task_config "${TASK_CONFIG:-demo_clean}" \
    --ckpt_setting "${CHECKPOINT_ID:-default}" --save_root "$save_root" \
    --seed "$seed" --test_num "${TEST_NUM:-100}"
