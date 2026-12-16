#!/usr/bin/env python3
"""gate 사건·generator 상태·오류 명령을 실제 시각(time.time)과 함께 csv 로 남김 (그림·보정 시간 계산용)

    /usr/bin/python3 gate_logger.py --out <csv> [--duration 0]      (0 = Ctrl+C 까지)

열: t_wall, t_mono, topic, data(json 문자열 그대로)
  /resource_gate/events   : accepted / started / completed / cancelled ... (job_id, kind, 길이, queue_wait_ms)
  /workload/status        : phase 가 바뀔 때만 (calibrating → running ...)
  /fault_cmd, /noise_cmd  : 받은 문자열
맨 첫 줄 다음에 time.time() 과 time.monotonic() 쌍을 'clock_pair' 로 적음 (measure_topics.py 의 monotonic 시각 맞추기용)
"""
import argparse
import csv
import json
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from std_msgs.msg import String


class Logger(Node):
    def __init__(self, path):
        super().__init__('expd_gate_logger')
        self.f = open(path, 'a', newline=''); self.w = csv.writer(self.f)
        if self.f.tell() == 0:
            self.w.writerow(['t_wall', 't_mono', 'topic', 'data'])
        self.w.writerow([f'{time.time():.6f}', f'{time.monotonic():.6f}', 'clock_pair', '']); self.f.flush()
        rel = QoSProfile(depth=500, reliability=ReliabilityPolicy.RELIABLE)
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.phase = None
        self.create_subscription(String, '/resource_gate/events', lambda m: self.put('/resource_gate/events', m.data), rel)
        self.create_subscription(String, '/workload/status', self.on_status, latched)
        for t in ('/fault_cmd', '/noise_cmd'):
            self.create_subscription(String, t, lambda m, t=t: self.put(t, m.data), 10)

    def put(self, topic, data):
        self.w.writerow([f'{time.time():.6f}', f'{time.monotonic():.6f}', topic, data]); self.f.flush()

    def on_status(self, m):
        try:
            ph = json.loads(m.data).get('phase')
        except ValueError:
            return
        if ph != self.phase:
            self.phase = ph
            self.put('/workload/status', m.data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True); ap.add_argument('--duration', type=float, default=0)
    a = ap.parse_args()
    rclpy.init(); n = Logger(a.out)
    end = time.monotonic() + a.duration if a.duration > 0 else None
    try:
        while end is None or time.monotonic() < end:
            rclpy.spin_once(n, timeout_sec=0.05)
    except KeyboardInterrupt:
        pass
    n.f.close()


if __name__ == '__main__':
    main()
