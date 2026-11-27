#!/bin/bash
export LD_LIBRARY_PATH=/usr/lib64:/usr/lib:$LD_LIBRARY_PATH

save_root=${1:-'./results'}
task_name=${2:-"adjust_bottle"}

policy_name=ACT
train_config_name=0
model_name=0
seed=0
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-29056}
TASK_CONFIG=${TASK_CONFIG:-demo_clean}
TEST_NUM=${TEST_NUM:-100}
task_config=${TASK_CONFIG}

PYTHONWARNINGS=ignore::UserWarning \
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 python -m evaluation.robotwin.eval_polict_client_openpi --config policy/$policy_name/deploy_policy.yml \
    --overrides \
    --host ${HOST} \
    --task_name ${task_name} \
    --task_config ${task_config} \
    --train_config_name ${train_config_name} \
    --model_name ${model_name} \
    --ckpt_setting ${model_name} \
    --seed ${seed} \
    --policy_name ${policy_name} \
    --save_root ${save_root} \
    --video_guidance_scale 5 \
    --action_guidance_scale 1 \
    --test_num ${TEST_NUM} \
    --port ${PORT}
