#!/usr/bin/env python3
"""run 끝 장면 기록 (2026-12-07): 머리 카메라 사진 1장 + /evaluate_cans 결과.
    python3 can_snap.py --out <run 폴더>
저장: <out>/can_final.png, <out>/cans.json
마지막 줄에 요약 JSON 출력: {"right_standing": 0|1|null, "right_tilt": .., "n_standing": .., "img": 0|1}
성공 기준 (사용자 결정 12/07): 오른쪽 캔(coke_can_02)이 서 있으면 성공
"""
import argparse
import json
import os
import time

import numpy as np
import rclpy
from sensor_msgs.msg import Image
from std_srvs.srv import Trigger

RIGHT_CAN = 'coke_can_02'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--topic', default='/head_camera/color/image_raw')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rclpy.init()
    n = rclpy.create_node('can_snap')
    got = {}
    n.create_subscription(Image, a.topic, lambda m: got.setdefault('img', m), 1)
    cli = n.create_client(Trigger, '/evaluate_cans')
    t0 = time.time()
    while 'img' not in got and time.time() - t0 < 5:
        rclpy.spin_once(n, timeout_sec=0.1)
    img_ok = 0
    if 'img' in got:
        m = got['img']
        try:
            import cv2
            arr = np.frombuffer(m.data, dtype=np.uint8).reshape(m.height, m.width, -1)
            if m.encoding == 'rgb8':
                arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            elif m.encoding == 'rgba8':
                arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
            cv2.imwrite(os.path.join(a.out, 'can_final.png'), arr)
            img_ok = 1
        except Exception as e:
            print('사진 저장 실패:', e)
    res = {'right_standing': None, 'right_tilt': None, 'n_standing': None, 'img': img_ok}
    if cli.wait_for_service(timeout_sec=5):
        fut = cli.call_async(Trigger.Request())
        rclpy.spin_until_future_complete(n, fut, timeout_sec=10)
        if fut.result() is not None:
            try:
                d = json.loads(fut.result().message)
                d['_saved_at'] = time.strftime('%Y-%m-%d %H:%M:%S')
                json.dump(d, open(os.path.join(a.out, 'cans.json'), 'w'), indent=1, ensure_ascii=False)
                c = d['cans'][RIGHT_CAN]
                res.update(right_standing=int(bool(c['standing'])), right_tilt=c['tilt_deg'],
                           n_standing=sum(int(bool(v['standing'])) for v in d['cans'].values()))
            except Exception as e:
                print('evaluate_cans 읽기 실패:', e)
    else:
        print('/evaluate_cans 서비스 없음')
    n.destroy_node()
    rclpy.shutdown()
    print(json.dumps(res))


if __name__ == '__main__':
    main()
