#!/usr/bin/env python3
"""
image_noise_injector.py  (2026-11-18)

카메라 이미지를 중간에서 받아서
  - 평소(off): 그대로 넘겨줌
  - 켜면(on):  흑백 지지직 노이즈 등으로 바꿔서 넘겨줌

  Isaac Sim --(IN_TOPIC)--> [이 노드] --(OUT_TOPIC)--> evaluation.py

켜기/끄기 (다른 터미널):
  ros2 topic pub --once /noise_cmd std_msgs/msg/String "{data: 'on'}"
  ros2 topic pub --once /noise_cmd std_msgs/msg/String "{data: 'off'}"

환경변수 (안 주면 기본값):
  IN_TOPIC        /head_camera/color/image_raw
  OUT_TOPIC       /head_camera/color/image_raw_noisy
  NOISE_MODE      static  (static: 흑백 지지직 / gauss: 가우시안 / black: 검은 화면 / freeze: 마지막 정상 화면 고정)
  NOISE_LEVEL     1.0     (static: 바꿀 픽셀 비율 0~1 / gauss: 표준편차 비율 0~1)
  NOISE_DURATION  0       (켠 뒤 몇 초 후 자동으로 끌지. 0이면 'off' 보낼 때까지 계속)
  NOISE_START     -1      (첫 이미지를 받고 몇 초 후 자동으로 켤지. -1이면 자동으로 안 켬)
  NOISE_AFTER_AI  -1      (AI 첫 명령(/ai/joint_command)이 나오고 몇 초 후 자동으로 켤지. -1이면 안 씀)
  AI_TOPIC        /ai/joint_command
  NOISE_SEED      0

기록: <log_dir>/noise_logs/noise_log_<시각>.csv  (프레임마다 wall_time, 노이즈 여부)
      <log_dir>/noise_logs/sample_<시각>_clean.ppm / _noisy.ppm  (처음 켰을 때 정상/노이즈 화면 1장씩)
"""
import os
import sys
import csv
import time
import array
from datetime import datetime

import numpy as np
import rclpy

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'common'))
from paths import get as sg_path   # noqa: E402
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import String

CHANNELS = {'rgb8': 3, 'bgr8': 3, 'rgba8': 4, 'bgra8': 4, 'mono8': 1}


def save_ppm(path, img, encoding):
    """추가 라이브러리 없이 PPM(P6) 이미지로 저장 (보고용 샘플)"""
    if img.ndim == 2 or img.shape[2] == 1:
        rgb = np.repeat(img.reshape(img.shape[0], img.shape[1], 1), 3, axis=2)
    else:
        rgb = img[:, :, :3]
        if encoding.startswith('bgr'):
            rgb = rgb[:, :, ::-1]
    h, w = rgb.shape[:2]
    with open(path, 'wb') as f:
        f.write(f'P6 {w} {h} 255\n'.encode())
        f.write(np.ascontiguousarray(rgb, dtype=np.uint8).tobytes())


class NoiseInjector(Node):
    def __init__(self):
        super().__init__('image_noise_injector')
        self.in_topic = os.environ.get('IN_TOPIC', '/head_camera/color/image_raw')
        self.out_topic = os.environ.get('OUT_TOPIC', '/head_camera/color/image_raw_noisy')
        self.mode = os.environ.get('NOISE_MODE', 'static')
        self.level = float(os.environ.get('NOISE_LEVEL', '1.0'))
        self.duration = float(os.environ.get('NOISE_DURATION', '0'))
        self.auto_start = float(os.environ.get('NOISE_START', '-1'))
        self.after_ai = float(os.environ.get('NOISE_AFTER_AI', '-1'))
        self.ai_topic = os.environ.get('AI_TOPIC', '/ai/joint_command')
        self.first_ai_time = None
        self.rng = np.random.default_rng(int(os.environ.get('NOISE_SEED', '0')))

        if self.mode not in ('static', 'gauss', 'black', 'freeze'):
            raise ValueError(f'NOISE_MODE 잘못됨: {self.mode}')
        if self.in_topic == self.out_topic:
            raise ValueError('IN_TOPIC과 OUT_TOPIC이 같으면 안 됨')

        self.on = False
        self.on_since = None
        self.first_img_time = None
        self.last_clean = None      # freeze 모드용
        self.frame = 0
        self.n_noisy = 0
        self.saved_sample = False

        self.tag = datetime.now().strftime('%y%m%d_%H%M%S')
        self.out_dir = os.path.join(sg_path('log_dir'), 'noise_logs')
        os.makedirs(self.out_dir, exist_ok=True)
        self.csv_f = open(os.path.join(self.out_dir, f'noise_log_{self.tag}.csv'), 'w', newline='')
        self.csv = csv.writer(self.csv_f)
        self.csv.writerow(['wall_time', 'stamp_sec', 'frame', 'noisy', 'mode', 'level'])

        self.pub = self.create_publisher(Image, self.out_topic, 10)
        self.sub = self.create_subscription(Image, self.in_topic, self.on_image, 10)
        self.cmd_sub = self.create_subscription(String, '/noise_cmd', self.on_cmd, 10)
        if self.after_ai >= 0:
            # best effort로 받으면 보내는 쪽 QoS가 reliable이든 best effort든 다 받을 수 있음
            self.ai_sub = self.create_subscription(JointState, self.ai_topic, self.on_ai, qos_profile_sensor_data)
            self.get_logger().info(f'{self.ai_topic} 기다리는 중 (AI 첫 명령 후 {self.after_ai}초 뒤 노이즈 ON)')
        self.create_timer(5.0, self.check_alive)

        self.get_logger().info(
            f'{self.in_topic} -> {self.out_topic} | mode={self.mode} level={self.level} '
            f'duration={self.duration} auto_start={self.auto_start} after_ai={self.after_ai} '
            f'| log: {self.csv_f.name}')

    # ---------- 켜기 / 끄기 ----------
    def set_on(self, on, why):
        if on == self.on:
            return
        self.on = on
        self.on_since = time.time() if on else None
        self.get_logger().info(
            f'[NOISE {"ON " if on else "OFF"}] wall={time.time():.3f} frame={self.frame} ({why})')
        self.csv_f.flush()

    def on_cmd(self, msg):
        c = msg.data.strip().lower()
        if c == 'on':
            self.set_on(True, 'cmd')
        elif c == 'off':
            self.set_on(False, 'cmd')
        else:
            self.get_logger().warn(f"/noise_cmd 는 'on' 또는 'off'만 받음: {msg.data}")

    def on_ai(self, msg):
        if self.first_ai_time is None:
            self.first_ai_time = time.time()
            self.get_logger().info(
                f'AI 첫 명령 감지 wall={self.first_ai_time:.3f} → {self.after_ai}초 뒤 노이즈 ON 예정')

    def check_alive(self):
        if self.frame == 0:
            self.get_logger().warn(f'아직 {self.in_topic} 에서 이미지를 못 받음')

    # ---------- 이미지 처리 ----------
    def on_image(self, msg):
        now = time.time()
        if self.first_img_time is None:
            self.first_img_time = now
            self.get_logger().info(f'첫 이미지: {msg.width}x{msg.height} {msg.encoding}')

        # 자동 켜기(한 번만) / 자동 끄기
        if (self.auto_start >= 0 and not self.on and self.n_noisy == 0
                and now - self.first_img_time >= self.auto_start):
            self.set_on(True, f'auto start {self.auto_start}s')
        if (self.after_ai >= 0 and self.first_ai_time is not None and not self.on
                and self.n_noisy == 0 and now - self.first_ai_time >= self.after_ai):
            self.set_on(True, f'AI 시작 후 {self.after_ai}s')
        if self.on and self.duration > 0 and now - self.on_since >= self.duration:
            self.set_on(False, f'auto stop {self.duration}s')

        ch = CHANNELS.get(msg.encoding)
        if ch is None:
            # 모르는 형식이면 손대지 않고 그대로 넘김
            if self.on:
                self.get_logger().warn(
                    f'지원 안 하는 encoding {msg.encoding} → 노이즈 없이 그대로 넘김',
                    throttle_duration_sec=5.0)
            self.pub.publish(msg)
            self.frame += 1
            return

        h, w = msg.height, msg.width
        img = np.frombuffer(msg.data, dtype=np.uint8).reshape(h, msg.step)[:, :w * ch].reshape(h, w, ch)

        if not self.on:
            self.last_clean = img
            out_msg = msg
        else:
            noisy = self.make_noise(img, ch)
            if not self.saved_sample:
                save_ppm(os.path.join(self.out_dir, f'sample_{self.tag}_clean.ppm'), img, msg.encoding)
                save_ppm(os.path.join(self.out_dir, f'sample_{self.tag}_noisy.ppm'), noisy, msg.encoding)
                self.saved_sample = True
            out_msg = Image()
            out_msg.header = msg.header
            out_msg.height, out_msg.width = h, w
            out_msg.encoding = msg.encoding
            out_msg.is_bigendian = msg.is_bigendian
            out_msg.step = w * ch
            out_msg.data = array.array('B', noisy.tobytes())
            self.n_noisy += 1

        self.pub.publish(out_msg)
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        self.csv.writerow([f'{now:.3f}', f'{stamp:.3f}', self.frame, int(self.on), self.mode, self.level])
        self.frame += 1

    def make_noise(self, img, ch):
        h, w = img.shape[:2]
        color = min(ch, 3)          # alpha 채널은 건드리지 않음
        out = img.copy()
        if self.mode == 'static':
            # 픽셀마다 검정(0) 또는 흰색(255), 채널끼리 같은 값 → TV 흑백 지지직
            bw = (self.rng.random((h, w)) < 0.5).astype(np.uint8) * 255
            mask = self.rng.random((h, w)) < self.level
            for c in range(color):
                out[:, :, c][mask] = bw[mask]
        elif self.mode == 'gauss':
            n = self.rng.normal(0, self.level * 255, (h, w, 1))
            out[:, :, :color] = np.clip(img[:, :, :color].astype(np.float32) + n, 0, 255).astype(np.uint8)
        elif self.mode == 'black':
            out[:, :, :color] = 0
        elif self.mode == 'freeze':
            if self.last_clean is not None:
                out = self.last_clean.copy()
        return out

    def close(self):
        self.get_logger().info(f'종료: 전체 {self.frame}장 중 노이즈 {self.n_noisy}장')
        self.csv_f.close()


def main():
    rclpy.init()
    node = NoiseInjector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
