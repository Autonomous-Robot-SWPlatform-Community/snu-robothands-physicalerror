#!/usr/bin/env python3
"""정해진 시간 동안 토픽을 받아 시뮬 속도(RTF)와 토픽 주기 통계를 저장한다.

  /usr/bin/python3 measure_topics.py --duration 60 --out <폴더>

- 받은 시각: time.monotonic() (실제 시간)
- 시뮬 시각: /clock 이 있으면 /clock, 없으면 /joint_states 의 header.stamp
- RTF = (시뮬 시간 증가량) / (실제 시간 증가량). 1 이면 실시간, 0.5 면 시뮬이 절반 속도
- 토픽 통계: 받은 시각 기준 평균 Hz, 간격 표준편차, 최대 간격, 99% 간격
             + 시뮬 시간 기준 Hz (시뮬 1초에 몇 개가 나오는지)
결과: <out>/measure.json, <out>/raw_<토픽>.csv
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import String


def stamp_s(st):
    return st.sec + 1e-9 * st.nanosec


class Recorder(Node):
    def __init__(self, js_topic, cam_topics):
        super().__init__('gpu_iso_measure')
        self.rec = {}
        self.status = []
        # best effort 구독은 reliable / best effort 발행자 모두와 연결됨. depth 를 넉넉히 둬서 측정 쪽 누락을 줄임
        self.qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=50,
                              reliability=ReliabilityPolicy.BEST_EFFORT)
        self._sub(Clock, '/clock', lambda m: m.clock)
        self._sub(JointState, js_topic, lambda m: m.header.stamp)
        for c in cam_topics:
            self._sub(Image, c, lambda m: m.header.stamp)
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(String, '/workload/status',
                                 lambda m: self.status.append((time.time(), m.data)), latched)

    def _sub(self, typ, topic, get_stamp):
        lst = self.rec.setdefault(topic, [])

        def cb(msg):
            lst.append((time.monotonic(), stamp_s(get_stamp(msg))))
        self.create_subscription(typ, topic, cb, self.qos)


def interval_stats(rows):
    if len(rows) < 3:
        return None
    w = np.array([r[0] for r in rows])
    s = np.array([r[1] for r in rows])
    dt = np.diff(w)
    out = dict(n=int(len(w)),
               hz=float((len(w) - 1) / (w[-1] - w[0])),
               dt_mean_ms=float(dt.mean() * 1e3),
               dt_std_ms=float(dt.std(ddof=1) * 1e3),
               dt_max_ms=float(dt.max() * 1e3),
               dt_p99_ms=float(np.percentile(dt, 99) * 1e3))
    sim_span = s[-1] - s[0]
    out['hz_sim'] = float((len(s) - 1) / sim_span) if sim_span > 0 else None
    return out


def rtf_stats(rows):
    """rows: (실제 시각, 시뮬 시각). 전체 RTF 와 1초 구간별 RTF 의 표준편차·최솟값"""
    if len(rows) < 3:
        return None
    w = np.array([r[0] for r in rows])
    s = np.array([r[1] for r in rows])
    if np.all(s == 0) or s[-1] <= s[0]:
        return None
    total = float((s[-1] - s[0]) / (w[-1] - w[0]))
    per = []
    a = w[0]
    while a + 1.0 <= w[-1]:
        m = (w >= a) & (w < a + 1.0)
        if m.sum() >= 2:
            ww, ss = w[m], s[m]
            if ww[-1] > ww[0]:
                per.append((ss[-1] - ss[0]) / (ww[-1] - ww[0]))
        a += 1.0
    per = np.array(per)
    return dict(mean=total,
                per_sec_std=float(per.std(ddof=1)) if len(per) > 1 else None,
                per_sec_min=float(per.min()) if len(per) else None,
                per_sec_n=int(len(per)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--duration', type=float, default=60.0)
    ap.add_argument('--out', required=True)
    ap.add_argument('--js', default='/joint_states')
    ap.add_argument('--cam', action='append', default=None,
                    help='카메라 토픽 (여러 번 줄 수 있음). 기본 /head_camera/color/image_raw')
    a = ap.parse_args()
    cams = a.cam or ['/head_camera/color/image_raw']
    os.makedirs(a.out, exist_ok=True)

    rclpy.init()
    node = Recorder(a.js, cams)
    t_wall0 = time.time()
    t_end = time.monotonic() + a.duration
    while time.monotonic() < t_end:
        rclpy.spin_once(node, timeout_sec=0.05)

    res = dict(duration_s=a.duration, started_at=t_wall0, topics={})
    for topic, rows in node.rec.items():
        res['topics'][topic] = interval_stats(rows)
        name = 'raw_' + topic.strip('/').replace('/', '_') + '.csv'
        with open(os.path.join(a.out, name), 'w', newline='') as f:
            wr = csv.writer(f)
            wr.writerow(['wall_monotonic_s', 'sim_stamp_s'])
            wr.writerows(rows)

    clock_rows = node.rec.get('/clock', [])
    if len(clock_rows) >= 3:
        res['rtf'] = rtf_stats(clock_rows)
        res['rtf_source'] = '/clock'
    else:
        res['rtf'] = rtf_stats(node.rec.get(a.js, []))
        res['rtf_source'] = a.js + ' header.stamp'
    res['clock_seen'] = len(clock_rows) > 0
    res['workload_status_first'] = node.status[0][1] if node.status else None
    res['workload_status_last'] = node.status[-1][1] if node.status else None

    with open(os.path.join(a.out, 'measure.json'), 'w') as f:
        json.dump(res, f, indent=2, ensure_ascii=False)

    r = res['rtf']
    print(f"[measure] RTF({res['rtf_source']}) = {r['mean']:.3f}" if r else '[measure] RTF 계산 불가 (시뮬 시각 없음)')
    for topic, st in res['topics'].items():
        if st:
            print(f"[measure] {topic}: {st['hz']:.2f} Hz, 간격 std {st['dt_std_ms']:.1f} ms, 최대 {st['dt_max_ms']:.1f} ms (n={st['n']})")
        else:
            print(f'[measure] {topic}: 데이터 없음')
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
