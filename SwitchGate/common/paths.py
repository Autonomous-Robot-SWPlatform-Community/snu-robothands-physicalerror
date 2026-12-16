#!/usr/bin/env python3
"""SwitchGate 경로 설정 읽기.

설정 파일: $SWITCHGATE_PATHS 또는 <SwitchGate>/config/paths.yaml (예시: config/paths.example.yaml)
  - 형식은 한 줄에 "키: 값" (외부 패키지 없이 읽음. Isaac Sim 파이썬에서도 씀)
  - 각 키는 환경변수 SG_<키 대문자> 가 있으면 그 값을 씀
  - 값의 ~ 와 $VAR 는 읽을 때 펼침
쓰는 법:
    from paths import get, ROOT          # 파이썬
    python3 common/paths.py <키>         # 셸 (common/paths.sh 의 sg_path)
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # SwitchGate


def config_file():
    return os.environ.get('SWITCHGATE_PATHS') or os.path.join(ROOT, 'config', 'paths.yaml')


def load(path=None):
    """설정 파일 → dict. 파일이 없으면 빈 dict"""
    path = path or config_file()
    out = {}
    if not os.path.exists(path):
        return out
    with open(path, encoding='utf-8') as f:
        for n, line in enumerate(f, 1):
            line = line.split(' #', 1)[0].strip()
            if not line or line.startswith('#'):
                continue
            if ':' not in line:
                raise ValueError(f'{path}:{n}: "키: 값" 형식이 아님')
            k, v = line.split(':', 1)
            out[k.strip()] = v.strip().strip('"\'')
    return out


def get(key, default=None):
    """키의 경로. 환경변수 SG_<KEY> > 설정 파일 > default 순. 셋 다 없으면 KeyError"""
    v = os.environ.get('SG_' + key.upper()) or load().get(key) or default
    if not v:
        raise KeyError(f'경로 설정 "{key}" 가 없음: {config_file()} 에 넣거나 SG_{key.upper()} 를 지정하세요 '
                       f'(예시: config/paths.example.yaml)')
    return os.path.expandvars(os.path.expanduser(v))


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit('사용: python3 paths.py <키>')
    try:
        print(get(sys.argv[1]))
    except KeyError as e:
        sys.exit(e.args[0])
