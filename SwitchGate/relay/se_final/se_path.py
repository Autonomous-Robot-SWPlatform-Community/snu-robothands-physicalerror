"""se_path.py — PATH 층(경로 이탈 검출) 판정 (팔 하나의 J1~J7. 양팔은 각자 하나씩 만들어 씀)

정상 run들이 한 번이라도 취한 자세(J1~J7) 목록에서 지금 자세가 문턱보다 멀리 떨어지면 트리거.
언제 그 자세를 취했는지는 보지 않음. 필요한 것: numpy, 같은 폴더의 se_path_params_right.json / se_path_params_left.json

    from se_path import PathLayer
    p = PathLayer('right')     # 오른팔: se_path_params_right.json (문턱 0.60 rad)
    p = PathLayer('left')      # 왼팔:   se_path_params_left.json  (문턱 0.80 rad)
    (팔 이름 대신 json 경로를 넘겨도 됨)

    p.ok(q7)     # q7: 해당 팔 J1~J7 관절 위치 [rad] 7개 (p.names 순서). False면 트리거 → SC로 전환
    p.dist(q7)   # 가장 가까운 정상 자세까지의 거리 [rad]
"""
import json, os
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))


class PathLayer:
    def __init__(self, arm):
        """arm: 'right' | 'left' | json 경로"""
        path = os.path.join(_HERE, f'se_path_params_{arm}.json') if arm in ('right', 'left') else arm
        p = json.load(open(path))
        self.bank, self.thr, self.names = np.asarray(p['bank'], float), float(p['thr']), list(p['joint_names'])

    def dist(self, q):
        return float(np.sqrt(((self.bank - np.asarray(q, float)) ** 2).sum(1).min()))

    def ok(self, q):
        return self.dist(q) <= self.thr
