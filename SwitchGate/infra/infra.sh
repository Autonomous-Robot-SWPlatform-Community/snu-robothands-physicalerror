#!/bin/bash
# 실험 D 기반 프로세스 켜기/끄기 (각자 tmux 창, 로그는 logs/)
#   bash infra.sh isaac          Isaac Sim H 설정 (v2 씬 + viewport 끔, GUI) → tmux expD_isaac
#   bash infra.sh gate           gate: torch_cuda, decision_mode=external, state 10 ms → tmux expD:gate
#   bash infra.sh noise          이미지 노이즈 노드 (평소엔 그대로 통과, evaluation.py 가 _noisy 토픽을 씀) → tmux expD:noise
#   bash infra.sh gen <yaml>     generator (defaults.yaml + 시나리오 yaml). 있던 generator 창은 끄고 새로 → tmux expD:gen
#   bash infra.sh down           이 스크립트가 띄운 gate/noise/gen 만 끔 (Isaac 은 isaac_down)
#   bash infra.sh isaac_down     Isaac tmux 세션 끔
#   bash infra.sh status
# 기존 파일(gate_up.sh, load_up.sh, open_usd.py 등)은 수정하지 않음
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../common/paths.sh"
LOG=$(sg_path log_dir)/infra || exit 1; mkdir -p "$LOG"
S=expD
WS=$(sg_path gate_ws) || exit 1
ROS="source /opt/ros/humble/setup.bash"
GATE_ENV="$ROS && source $WS/install/setup.bash && cd $WS"
SCENE=$(sg_path scene_usd) || exit 1
BOOT=$HERE/scene/viewport_off_boot.py
ISAAC=$(sg_path isaac_sim_dir) || exit 1
OPEN_USD=$(sg_path open_usd_script) || exit 1
TS=$(date +%H%M%S)

win() {   # win <이름> <명령>: expD 세션에 창 하나 (있으면 에러)
  if ! tmux has-session -t =$S 2>/dev/null; then tmux new-session -d -s $S -n idle; fi
  if tmux list-windows -t =$S -F '#W' | grep -qx "$1"; then echo "[infra] $1 이미 켜져 있음"; return 1; fi
  tmux new-window -t =$S: -n "$1" "bash -c '$2'"
}

case "${1:-}" in
isaac)
  if tmux has-session -t =expD_isaac 2>/dev/null; then echo "[infra] Isaac 이미 켜져 있음"; exit 1; fi
  tmux new-session -d -s expD_isaac -n isaac \
    "bash -c 'export DISPLAY=\${DISPLAY:-:0}; ISAAC_SCENE_USD=$SCENE SG_OPEN_USD_SCRIPT=$OPEN_USD $ISAAC/isaac-sim.sh --exec $BOOT 2>&1 | tee $LOG/isaac_$TS.log'"
  echo "[infra] Isaac 시작 → $LOG/isaac_$TS.log  (viewport_off 메시지와 /joint_states 확인)"
  ;;
gate)
  win gate "$GATE_ENV && ros2 run resource_admission_gate resource_admission_gate --ros-args --params-file src/resource_admission_gate/config/defaults.yaml -p backend:=torch_cuda -p decision_mode:=external -p state_publish_period_ms:=10.0 2>&1 | tee $LOG/gate_$TS.log" \
    && echo "[infra] gate 시작 → $LOG/gate_$TS.log"
  ;;
noise)
  win noise "$ROS && python3 -u $HERE/image_noise_injector.py 2>&1 | tee $LOG/noise_$TS.log" \
    && echo "[infra] 노이즈 노드 시작 → $LOG/noise_$TS.log"
  ;;
gen)
  Y=$(readlink -f "${2:?generator yaml}")
  [ -f "$Y" ] || { echo "[infra] 없음: $Y"; exit 1; }
  if tmux list-windows -t =$S -F '#W' 2>/dev/null | grep -qx gen; then
    tmux send-keys -t =$S:gen C-c; sleep 3; tmux kill-window -t =$S:gen 2>/dev/null; sleep 1
  fi
  win gen "$GATE_ENV && ros2 run synthetic_gpu_workload_generator synthetic_gpu_workload_generator --ros-args --params-file src/synthetic_gpu_workload_generator/config/defaults.yaml --params-file $Y 2>&1 | tee $LOG/gen_$(basename $Y .yaml)_$TS.log" \
    && echo "[infra] generator 시작 ($Y) → $LOG/gen_$(basename $Y .yaml)_$TS.log"
  ;;
down)
  for w in gen noise gate; do
    tmux send-keys -t =$S:$w C-c 2>/dev/null
  done
  sleep 5; tmux kill-session -t =$S 2>/dev/null; echo "[infra] gate/noise/gen 끔"
  ;;
isaac_down)
  tmux send-keys -t =expD_isaac: C-c 2>/dev/null; sleep 10; tmux kill-session -t =expD_isaac 2>/dev/null; echo "[infra] Isaac 끔"
  ;;
status)
  tmux ls 2>/dev/null; pgrep -af "isaacsim/4.5.0/kit/kit|resource_admission_gate|synthetic_gpu_workload|image_noise_injector|relay_switch|evaluation.py" | cut -c1-160
  ;;
*) sed -n 2,10p "$0"; exit 1 ;;
esac
