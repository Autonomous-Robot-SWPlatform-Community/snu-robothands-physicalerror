# SwitchGate 경로 설정 (셸). source 해서 쓴다:
#   source "<SwitchGate>/common/paths.sh"
#   SCENE=$(sg_path scene_usd) || exit 1
# SG_ROOT = SwitchGate 폴더. 키와 설정 파일은 common/paths.py 와 같음
SG_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export SG_ROOT
sg_path() { python3 "$SG_ROOT/common/paths.py" "$1"; }
