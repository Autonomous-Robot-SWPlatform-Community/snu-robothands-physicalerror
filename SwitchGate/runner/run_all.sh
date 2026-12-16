#!/bin/bash
# 세트 파일의 세트를 차례로: 한 세트에서 a·b·c 를 다 돌리고 다음 세트로 (allowjob1 의 run_all.sh + run_all_v2.sh 를 하나로)
#   bash run_all.sh <sets/*.yaml> [--from T13] [--to T31] [--dry-run]
#   --from/--to: 이 세트부터/까지 (이어 돌릴 때. 이미 유효한 run 은 d2ws.py 가 건너뜀)
#   --dry-run : 실행하지 않고 d2ws.py 명령만 차례로 출력
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
[ $# -ge 1 ] || { sed -n 2,5p "$0"; exit 2; }
F=$1; shift
[ -e "$F" ] && F="$(cd "$(dirname "$F")" && pwd)/$(basename "$F")"   # 부른 곳 기준 경로 → 절대 경로
FROM=""; TO=""; DRY=0
while [ $# -gt 0 ]; do
  case $1 in
    --from) FROM=$2; shift 2 ;;
    --to) TO=$2; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    *) echo "모르는 인자: $1"; exit 2 ;;
  esac
done
NAMES=$(cd "$HERE" && python3 -c "import sys, sets; print(' '.join(sets.jobs(sys.argv[1])))" "$F") || exit 1
[ -z "$FROM" ] || echo " $NAMES " | grep -q " $FROM " || { echo "--from $FROM: $F 에 없음"; exit 2; }
on=$([ -z "$FROM" ] && echo 1 || echo 0)
for s in $NAMES; do
  [ "$s" = "$FROM" ] && on=1
  [ $on = 1 ] || continue
  if [ $DRY = 1 ]; then
    echo "python3 -u d2ws.py --sets $F --set $s --cases a,b,c --n 1"
  else
    echo "[$(date +%H:%M:%S)] === $s 시작"
    (cd "$HERE" && python3 -u d2ws.py --sets "$F" --set $s --cases a,b,c --n 1) || { echo "[$(date +%H:%M:%S)] $s 에서 멈춤"; exit 1; }
  fi
  [ "$s" = "$TO" ] && break
done
[ $DRY = 1 ] || echo "[$(date +%H:%M:%S)] 끝"
