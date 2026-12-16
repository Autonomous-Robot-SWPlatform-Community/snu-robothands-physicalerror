"""작업 세트 정의 읽기 (sets/*.yaml).

형식:
    name: T1_T31
    source: experiments/<원래 폴더>
    sets:
      T1: {jobs: '-0.60:20,0.00:1200', note: 테스트}
jobs = "<오류 기준 제출 시각 s>:<job 길이 ms>,..." (relay 의 SE5D_CAND_FAULT 값 그대로)
"""
import os

import yaml

SETS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'sets')


def resolve(path):
    """경로가 없으면 sets/ 폴더 안에서 찾음 (예: T1_T31.yaml)"""
    if not os.path.exists(path) and os.path.exists(os.path.join(SETS_DIR, path)):
        return os.path.join(SETS_DIR, path)
    return path


def load(path):
    with open(resolve(path), encoding='utf-8') as f:
        d = yaml.safe_load(f)
    if not isinstance(d, dict) or not isinstance(d.get('sets'), dict):
        raise ValueError(f'{path}: "sets:" 가 없음')
    return d


def name(path):
    return load(path).get('name') or os.path.splitext(os.path.basename(path))[0]


def jobs(path):
    """{세트: jobs 문자열} (파일 순서 그대로)"""
    return {k: v['jobs'] for k, v in load(path)['sets'].items()}


def desc(path):
    """{세트: 'jobs (note)'} (collect.py 표의 세트 설명)"""
    return {k: f"{v['jobs']} ({v['note']})" for k, v in load(path)['sets'].items()}
