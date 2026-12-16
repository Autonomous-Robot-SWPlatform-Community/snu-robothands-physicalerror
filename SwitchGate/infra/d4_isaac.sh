#!/bin/bash
# D4 Isaac: bash d4_isaac.sh <배율 1|1.5|2|3>  (1 = v2 원래 씬). expD_isaac 세션을 끄고 새로 띄운 뒤 서비스까지 기다림
set -u
HERE=$(cd "$(dirname "$0")" && pwd); source "$HERE/../common/paths.sh"; F=$1
LOG=$(sg_path log_dir)/isaac || exit 1; mkdir -p "$LOG"
ISAAC=$(sg_path isaac_sim_dir) || exit 1; OPEN_USD=$(sg_path open_usd_script) || exit 1
if [ "$F" = 1 ]; then SCENE=$(sg_path scene_usd) || exit 1
else SCENE=$(sg_path scene_dir)/v2_vel${F}x.usda || exit 1; fi
[ -f "$SCENE" ] || { echo "씬 없음 $SCENE"; exit 1; }
if tmux has-session -t =expD_isaac 2>/dev/null; then
  tmux send-keys -t =expD_isaac: C-c; sleep 10; tmux kill-session -t =expD_isaac 2>/dev/null; sleep 5
fi
for i in $(seq 30); do pgrep -f "isaacsim/4.5.0/kit/kit" >/dev/null || break; sleep 2; done
pgrep -f "isaacsim/4.5.0/kit/kit" >/dev/null && { echo "[d4] 이전 Isaac 이 안 꺼짐"; exit 1; }
TS=$(date +%H%M%S); L=$LOG/isaac_${F}x_$TS.log
tmux new-session -d -s expD_isaac -n isaac \
  "bash -c 'export DISPLAY=\${DISPLAY:-:0}; ISAAC_SCENE_USD=$SCENE SG_INFRA=$HERE SG_OPEN_USD_SCRIPT=$OPEN_USD $ISAAC/isaac-sim.sh --exec $HERE/boot_d4.py 2>&1 | tee $L'"
echo "[d4] Isaac ${F}x 시작 $(date +%T) → $L"
set +u; source /opt/ros/humble/setup.bash; set -u
for i in $(seq 200); do
  sleep 3
  pgrep -f "isaacsim/4.5.0/kit/kit" >/dev/null || { echo "[d4] Isaac 죽음"; exit 2; }
  if grep -q "\[d4\] 서비스" "$L" && timeout 8 ros2 service list 2>/dev/null | grep -q /evaluate_cans; then
    grep -E "\[d4\]|viewport_off\]" "$L"; echo "[d4] 준비 끝 $(date +%T)"; exit 0
  fi
  grep -q "❌ \[d4\]" "$L" && { grep "\[d4\]" "$L"; exit 2; }
done
echo "[d4] 시간 초과"; exit 2
