import os, sys, time
import numpy as np, h5py, rclpy
from sensor_msgs.msg import JointState
if len(sys.argv) > 1:
    EP = os.path.expanduser(sys.argv[1])
else:
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'common'))
    from paths import get as sg_path
    EP = os.path.join(sg_path('act_dataset_dir'), 'episode_0.hdf5')
T2 = 'ewellix_lift_top2_joint'
names = ['ewellix_lift_top_joint', 'pan_joint', 'tilt_joint'] \
    + [f'left_joint_{i}' for i in range(1, 8)] + [f'right_joint_{i}' for i in range(1, 8)] \
    + [f'left_hand_joint_{i}' for i in range(16)] + [f'right_hand_joint_{i}' for i in range(16)]
with h5py.File(EP, 'r') as f:
    q0 = f['observations/qpos'][0].astype(float)
rclpy.init(); n = rclpy.create_node('move_to_start2'); got = {}
n.create_subscription(JointState, '/joint_states', lambda m: got.__setitem__('m', m), 10)
pub = n.create_publisher(JointState, '/joint_command', 10)
t0 = time.time()
while 'm' not in got and time.time() - t0 < 10:
    rclpy.spin_once(n, timeout_sec=0.5)
d = dict(zip(got['m'].name, got['m'].position))
cur = np.array([d[k] for k in names], dtype=float)
t2cur = float(d.get(T2, 0.15))
HIGH = 0.15; LOW = float(os.environ.get('TOP2', 0.0))

def run(qa, ta, qb, tb, N, label):
    print(label)
    for s in range(1, N + 1):
        a = s / N
        msg = JointState()
        msg.name = names + [T2]
        msg.position = [float(x) for x in (1 - a) * qa + a * qb] + [float((1 - a) * ta + a * tb)]
        pub.publish(msg)
        time.sleep(1 / 30)

mid = q0.copy(); mid[0] = cur[0]
run(cur, t2cur, cur, HIGH, 60, '1/3 몸 올리기')
run(cur, HIGH, mid, HIGH, 120, '2/3 팔을 시작 자세로')
run(mid, HIGH, q0, LOW, 90, '3/3 몸 내리기')
run(q0, LOW, q0, LOW, 30, '자세 유지')
print('done')
n.destroy_node(); rclpy.shutdown()
