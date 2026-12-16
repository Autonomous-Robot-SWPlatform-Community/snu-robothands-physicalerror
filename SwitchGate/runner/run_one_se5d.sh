#!/bin/bash
# run 1회: 캔 무작위 배치 → 시작 자세 → relay (동적 전환 + 보류) → ACT 추론. se_batch.py --run_one 으로 부름
HERE=$(cd "$(dirname "$0")" && pwd); source "$HERE/../common/paths.sh"
export TOP2=0.15
E=$(sg_path act_dataset_dir) || exit 1
ACT=$(sg_path act_repo) || exit 1
CKPT=$(sg_path act_ckpt_dir) || exit 1
trap 'pkill -f relay_switch' EXIT
ros2 service call /randomize_cans std_srvs/srv/SetBool "{data: true}" > /dev/null
sleep 2
python3 $HERE/move_to_start2.py $E/episode_0.hdf5 || exit 1
SE_R=0.008 SE_ARMS=right SE_VEL_SCALE=${SE_VEL_SCALE:-auto} SE_GATE=${SE_GATE:-0} SE_GATE_LOAD=${SE_GATE_LOAD:-0} python3 $HERE/../relay/relay_switch_se5_d.py &
sleep 2
cd $ACT && source .venv/bin/activate && cd act-plus-plus
NO_PEDAL=1 python evaluation.py --ckpt_dir $CKPT --task_name sim_task_can --policy_class ACT --seed 0 --num_steps 2000 --lr 1e-5 --chunk_size 100 --kl_weight 10 --hidden_dim 512 --dim_feedforward 3200
