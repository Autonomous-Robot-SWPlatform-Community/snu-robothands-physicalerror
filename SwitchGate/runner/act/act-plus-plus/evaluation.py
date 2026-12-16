import traceback
import argparse
import time

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import String
import torch
import numpy as np
import cv2
from einops import rearrange
from cv_bridge import CvBridge
import os
import re
from torchvision import transforms
from policy import ACTPolicy
import pickle
from pathlib import Path
from omegaconf import OmegaConf

root_dir = Path(__file__).resolve().parent.parent
# TODO, best model so far: 536000

# standalone_transformer.py
from typing import Optional, List, Sequence, Tuple
import logging
import numpy as np

from sensor_msgs.msg import JointState
from rclpy.clock import Clock


class LeftHandCommandTransformer:
    """
    Standalone transformer that applies ONLY the left-hand mappings used by
    BaseROSTeleopNode.prepare_joint_command(), plus optional lift expansion.

    - Knuckle sign flip (sim targets)
    - Thumb V4 -> V5 mapping (V5 targets)
    - Optional liftkit_extension -> ewellix 2-joint expansion (sim)
    """

    def __init__(
        self,
        *,
        real_robot: bool,
        hand_type: str,
        j12_offset: float = -0.12,
        left_thumb_limits_v5: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float], Tuple[float, float]] = (
            (-1.84, -0.385), (1.45, 3.37), (-1.86, 0.10), (-1.83, 0.04)
        ),
        left_knuckle_names: Optional[List[str]] = None,
        left_thumb_names: Optional[List[str]] = None,
        default_expand_lift_for_sim: Optional[bool] = None,
        logger: Optional[logging.Logger] = None,
    ):
        """
        Args:
            real_robot: True if target is a real robot; False if simulation target.
            hand_type: 'v4' or 'v5'. If 'v5', thumb mapping V4->V5 will be applied.
            j12_offset: offset used in V4->V5 thumb mapping for J12.
            left_thumb_limits_v5: clamp limits for V5 thumb joints (J12..J15).
            left_knuckle_names: list of left knuckle joint names to sign-flip in sim.
            left_thumb_names: list of 4 left thumb joint names [J12, J13, J14, J15].
            default_expand_lift_for_sim: If None, defaults to (not real_robot).
            logger: optional python logger (defaults to module logger).
        """
        self.real_robot = bool(real_robot)
        self.is_allegro_v5 = (hand_type == 'v5')
        self.J12_OFFSET = float(j12_offset)
        self.LEFT_THUMB_LIMITS_V5 = left_thumb_limits_v5

        self.left_knuckle_names = left_knuckle_names or [
            "left_hand_joint_0", "left_hand_joint_4", "left_hand_joint_8"
        ]
        self.left_thumb_names = left_thumb_names or [
            "left_hand_joint_12", "left_hand_joint_13", "left_hand_joint_14", "left_hand_joint_15"
        ]

        self.default_expand_lift_for_sim = (
            (not self.real_robot) if default_expand_lift_for_sim is None else bool(default_expand_lift_for_sim)
        )

        self.log = logger or logging.getLogger(__name__)

    # ------------------------- Public API -------------------------

    def prepare_joint_command(
        self,
        cmd: JointState,
        *,
        stamp_now: bool = False,
        clamp_thumb: bool = True,
        expand_lift_for_sim: Optional[bool] = None,
    ) -> JointState:
        """
        Returns a transformed copy of `cmd` suitable for the current target described
        by (real_robot, is_allegro_v5).

        - Left hand only: knuckles sign flip (sim), V4->V5 thumb mapping (V5)
        - Optionally expand lift 'liftkit_extension' -> 'ewellix_lift_top_joint' & '...top2_joint'

        Args:
            cmd: input JointState (names must include any left-hand joints you want transformed).
            stamp_now: if True, set header.stamp = Clock().now().to_msg()
            clamp_thumb: clamp thumb to LEFT_THUMB_LIMITS_V5 when mapping V4->V5
            expand_lift_for_sim: overrides default; if True, expand liftkit for sim

        Returns:
            A new JointState with transformations applied.
        """
        if not isinstance(cmd, JointState) or not cmd.name:
            raise ValueError("Input JointState is not initialized or has no joint names.")

        is_real = self.real_robot
        is_v5 = self.is_allegro_v5
        if expand_lift_for_sim is None:
            expand_lift_for_sim = self.default_expand_lift_for_sim

        names = list(cmd.name)
        N = len(names)

        # Copy
        out = JointState()
        out.header = cmd.header
        out.name = names
        out.position = list(cmd.position or [0.0] * N)
        out.velocity = list(cmd.velocity or [0.0] * N)
        out.effort = list(cmd.effort or [0.0] * N)
        if len(out.position) != N: out.position = list(out.position)[:N] + [0.0] * max(0, N - len(out.position))
        if len(out.velocity) != N: out.velocity = list(out.velocity)[:N] + [0.0] * max(0, N - len(out.velocity))
        if len(out.effort) != N: out.effort = list(out.effort)[:N] + [0.0] * max(0, N - len(out.effort))

        # Left hand transform (exactly what BaseROSTeleopNode.prepare_joint_command did)
        self._transform_left_hand_outgoing(
            names, out.position, out.velocity,
            is_real=is_real, is_v5=is_v5, clamp_thumb=clamp_thumb
        )

        # Optional: expand lift for sim targets
        if expand_lift_for_sim and "liftkit_extension" in names:
            out = self.expand_lift_to_ewellix(out)

        if stamp_now:
            out.header.stamp = Clock().now().to_msg()
        return out

    # ------------------------- Internals used by prepare_* -------------------------

    def _transform_left_hand_outgoing(
        self,
        names: Sequence[str],
        pos: List[float],
        vel: List[float],
        *,
        is_real: bool,
        is_v5: bool,
        clamp_thumb: bool = True
    ) -> None:
        """
        Transform left hand when SENDING commands:
        - Sim V4: flip knuckle signs
        - Sim V5: flip knuckles + V4→V5 thumb
        - Real V5: V4→V5 thumb
        - Real V4: no change
        """
        # Knuckles (sim only)
        if not is_real:
            kn_idxs = self._indices_or_warn(names, self.left_knuckle_names, "knuckles")
            self._flip_signs(pos, vel, kn_idxs)

        # Thumb (V5 targets only)
        if is_v5:
            if isinstance(self.left_thumb_names, (list, tuple)) and len(self.left_thumb_names) == 4:
                idxs = self._indices_or_warn(names, self.left_thumb_names, "thumb_v4_to_v5")
                if len(idxs) == 4:
                    self._thumb_v4_to_v5(pos, vel, *idxs, clamp=clamp_thumb)

    def _indices_or_warn(self, names: Sequence[str], subset: Sequence[str], label: str) -> List[int]:
        idxs, missing = [], []
        for j in subset or []:
            try:
                idxs.append(names.index(j))
            except ValueError:
                missing.append(j)
        if missing:
            self.log.warning(f"[{label}] Missing joints: {missing}")
        return idxs

    def _flip_signs(self, pos: List[float], vel: List[float], idxs: Sequence[int]) -> None:
        for i in idxs:
            pos[i] = -float(pos[i])
            if i < len(vel):
                vel[i] = -float(vel[i])

    def _thumb_v4_to_v5(
        self,
        pos: List[float],
        vel: List[float],
        i12: int, i13: int, i14: int, i15: int,
        *,
        clamp: bool = True
    ) -> None:
        """In-place map V4→V5 for left thumb (pos & vel)."""
        j12_v4, j13_v4, j14_v4, j15_v4 = pos[i12], pos[i13], pos[i14], pos[i15]
        d12_v4 = vel[i12] if i12 < len(vel) else 0.0
        d13_v4 = vel[i13] if i13 < len(vel) else 0.0
        d14_v4 = vel[i14] if i14 < len(vel) else 0.0
        d15_v4 = vel[i15] if i15 < len(vel) else 0.0

        # Position mapping (same as original)
        j12_v5 = -float(j12_v4) + self.J12_OFFSET
        j13_v5 = float(np.pi) - float(j13_v4)
        j14_v5 = -float(j14_v4) + 0.10
        j15_v5 = -float(j15_v4)

        # Velocity mapping (derivatives): all scale by -1
        d12_v5, d13_v5, d14_v5, d15_v5 = -d12_v4, -d13_v4, -d14_v4, -d15_v4

        if clamp:
            (lo12, hi12), (lo13, hi13), (lo14, hi14), (lo15, hi15) = self.LEFT_THUMB_LIMITS_V5
            j12_v5 = float(np.clip(j12_v5, lo12, hi12))
            j13_v5 = float(np.clip(j13_v5, lo13, hi13))
            j14_v5 = float(np.clip(j14_v5, lo14, hi14))
            j15_v5 = float(np.clip(j15_v5, lo15, hi15))

        pos[i12], pos[i13], pos[i14], pos[i15] = j12_v5, j13_v5, j14_v5, j15_v5
        if i12 < len(vel): vel[i12] = d12_v5
        if i13 < len(vel): vel[i13] = d13_v5
        if i14 < len(vel): vel[i14] = d14_v5
        if i15 < len(vel): vel[i15] = d15_v5

    # ------------------------- Optional lift expansion -------------------------

    def expand_lift_to_ewellix(self, js: JointState) -> JointState:
        """
        For simulation robot:
        Replace 'liftkit_extension' with two joints:
          - 'ewellix_lift_top_joint'
          - 'ewellix_lift_top2_joint'
        Each gets half of the original position; velocity/effort are copied.
        """
        if "liftkit_extension" not in js.name:
            return js  # nothing to do

        i = js.name.index("liftkit_extension")
        pos = list(js.position or [])
        vel = list(js.velocity or [])
        eff = list(js.effort or [])

        N = len(js.name)
        if len(vel) != N: vel = (vel + [0.0] * N)[:N]
        if len(eff) != N: eff = (eff + [0.0] * N)[:N]

        v_pos = float(pos[i]) if i < len(pos) else 0.0
        v_vel = float(vel[i]) if i < len(vel) else 0.0
        v_eff = float(eff[i]) if i < len(eff) else 0.0

        half_pos = v_pos / 2.0

        new_name = js.name[:i] + ["ewellix_lift_top_joint", "ewellix_lift_top2_joint"] + js.name[i + 1:]
        new_pos  = pos[:i] + [half_pos, half_pos] + pos[i + 1:]
        new_vel  = vel[:i] + [v_vel, v_vel] + vel[i + 1:]
        new_eff  = eff[:i] + [v_eff, v_eff] + eff[i + 1:]

        out = JointState()
        out.header = js.header
        out.name = new_name
        out.position = new_pos
        out.velocity = new_vel
        out.effort = new_eff
        return out


def make_policy(policy_class, policy_config):
    if policy_class == 'ACT':
        policy = ACTPolicy(args_override=policy_config)
    else:
        raise NotImplementedError(f"Policy class {policy_class} is not implemented.")
    return policy

def get_image(input_image):
    curr_images = []
    curr_image = rearrange(input_image, 'h w c -> c h w')
    curr_images.append(curr_image)
    curr_image = np.stack(curr_images, axis=0)
    curr_image = torch.from_numpy(curr_image / 255.0).float().cuda().unsqueeze(0)
    return curr_image

def find_best_latest_checkpoint(ckpt_root, target_ckpt=None):
    best_ckpt_path = os.path.join(ckpt_root, "policy_best.ckpt" if target_ckpt is None else target_ckpt)
    if os.path.isfile(best_ckpt_path):
        print(f"[INFO] Found best checkpoint: {best_ckpt_path}")
        return best_ckpt_path

    # Regex pattern to extract step number
    pattern = re.compile(r"policy_step_(\d+)_seed_\d+\.ckpt")

    best_step = -1
    best_file = None

    for fname in os.listdir(ckpt_root):
        match = pattern.match(fname)
        if match:
            step = int(match.group(1))
            if step > best_step:
                best_step = step
                best_file = fname

    if best_file:
        best_ckpt_path = os.path.join(ckpt_root, best_file)
        print(f"[INFO] Found latest checkpoint by step: {best_ckpt_path}")
        return best_ckpt_path

    print("[WARN] No checkpoint found in the given directory.")
    return None


class PolicyExecutor(Node):
    def __init__(self, args):
        super().__init__('policy_executor')
        self.policy_class = args['policy_class']
        self.policy_config = {
            'lr': args['lr'],
            'num_queries': args['chunk_size'],
            'kl_weight': args['kl_weight'],
            'hidden_dim': args['hidden_dim'],
            'dim_feedforward': args['dim_feedforward'],
            'lr_backbone': 1e-5,
            'backbone': 'resnet18',
            'enc_layers': 4,  #여기 default:4
            'dec_layers': 7,  #여기 default:7
            'nheads': 8,
            'camera_names': ['head_camera'],
            'vq': args['use_vq'],
            'vq_class': args['vq_class'],
            'vq_dim': args['vq_dim'],
            'action_dim': 49,  #여기 TODO, hardcode!
            'no_encoder': args['no_encoder'],
            'temporal_agg': False
        }
        topic_cfg_path = os.path.join(root_dir, 'config','topic.yaml')
        config = OmegaConf.load(topic_cfg_path)
        self.real_robot = config.real_robot
        self.is_allegro_v5 = (config.get('hand_type', 'v4') == 'v5')
        self.left_hand_name_space = "allegroHand_1/" if self.is_allegro_v5 else "allegroHand_left/"
        self.right_hand_name_space = "allegroHand_0/" if self.is_allegro_v5 else "allegroHand_right/"

        self.topic_cfg = config.real if config.real_robot else config.sim
        self.policy = make_policy(self.policy_class, self.policy_config)
        ckpt_root = os.path.join(root_dir, args['ckpt_dir'], args['task_name'])
        best_policy_name = find_best_latest_checkpoint(ckpt_root, target_ckpt=None)
        ckpt_path = os.path.join(ckpt_root, best_policy_name)

        self.policy.load_state_dict(torch.load(ckpt_path))
        self.policy.eval()
        self.policy.cuda()
        self.get_logger().info(f"Loaded policy from {ckpt_path}")
        # warm-up: 첫 추론 지연(약 1.4초) 때문에 명령이 몰리는 것 방지
        _dev = next(self.policy.parameters()).device
        with torch.no_grad():
            for _ in range(2):
                self.policy(torch.zeros(1, 49, device=_dev), torch.zeros(1, 1, 3, 480, 640, device=_dev))
        torch.cuda.synchronize()
        self.get_logger().info("warm-up done")

        stats_path = os.path.join(ckpt_root, f'dataset_stats.pkl')
        with open(stats_path, 'rb') as f:
            stats = pickle.load(f)

        self.pre_process = lambda s_qpos: (s_qpos - stats['qpos_mean']) / stats['qpos_std']
        self.post_process = lambda a: a * stats['action_std'] + stats['action_mean']

        #self.query_frequency = self.policy_config['num_queries']
        self.query_frequency = 20 #여기
    

        self.target_joints = [f'left_joint_{i}' for i in range(1, 8)]
        self.target_joints += [f'right_joint_{i}' for i in range(1, 8)]
        self.target_joints += [f'left_hand_joint_{i}' for i in range(16)]
        self.target_joints += [f'right_hand_joint_{i}' for i in range(16)]

        self.image_subscription = self.create_subscription(
            Image, self.topic_cfg.image, self.image_callback, 10)

        self.joint_subscription_main = self.create_subscription(
            JointState, self.topic_cfg.state, self.joint_callback_main, 10)
        self.joint_subscription_left = self.create_subscription(
            JointState, self.left_hand_name_space + 'joint_states', self.joint_callback_left, 10)
        self.joint_subscription_right = self.create_subscription(
            JointState, self.right_hand_name_space + 'joint_states', self.joint_callback_right, 10)

        self.joint_publisher = self.create_publisher(JointState, self.topic_cfg.action, 10)

        self.ordered_action_names = self.topic_cfg.action_names

        self.bridge = CvBridge()
        self.latest_qpos = None
        self.latest_header = None
        self.joint_states_init = None

        self.latest_joint_data = {
            'joint_states': {},
            self.left_hand_name_space + 'joint_states': {},
            self.right_hand_name_space + 'joint_states': {},
        }

        self.iteration_count = 0
        self.all_actions = []

        # ── Pedal (Safety Switch) ─────────────────────────────────────────
        self.no_pedal = os.environ.get('NO_PEDAL', '0') == '1'
        if self.no_pedal:
            self.clutch_on = True
            self.get_logger().warn(
                "\n"
                "╔══════════════════════════════════════════════════════╗\n"
                "║  :warning:  NO-PEDAL MODE: Robot will move immediately!    ║\n"
                "║  Safety pedal is DISABLED. Use Ctrl+C to stop.      ║\n"
                "╚══════════════════════════════════════════════════════╝"
            )
        else:
            self.clutch_on = None
            self.pedal_subscription = self.create_subscription(
                String, '/pedal_status', self.pedal_callback, 10)
            self.get_logger().info(
                "\n"
                "╔══════════════════════════════════════════════════════╗\n"
                "║  :foot: PEDAL MODE: Waiting for foot pedal press...     ║\n"
                "║  Robot will only move while the pedal is held.      ║\n"
                "╚══════════════════════════════════════════════════════╝"
            )
        # ─────────────────────────────────────────────────────────────────

        # V5 transformer
        self.xf = LeftHandCommandTransformer(
            real_robot=self.real_robot,  # 시뮬 대상이면 False
            hand_type='v5' if self.is_allegro_v5 else 'v4',  # 대상 손 버전에 맞게 전달
        )

    def pedal_callback(self, msg):
        if msg.data == 'Pedal Pressed':
            self.clutch_on = True
        elif msg.data == 'Pedal Released':
            self.clutch_on = False
        else:
            self.get_logger().warn(":warning: Robot won't move — pedal switch not connected!")

    def joint_callback_main(self, msg):
        self.latest_header = msg.header
        name_to_pos = dict(zip(msg.name, msg.position))
        self.latest_joint_data['joint_states'].update(name_to_pos)

        if self.joint_states_init is None:
            joint_names_order = [
                'ewellix_lift_top_joint', 'ewellix_lift_top2_joint', 'pan_joint', 'tilt_joint',
                'left_joint_1', 'left_joint_2', 'left_joint_3', 'left_joint_4', 'left_joint_5',
                'left_joint_6', 'left_joint_7', 'right_joint_1', 'right_joint_2', 'right_joint_3',
                'right_joint_4', 'right_joint_5', 'right_joint_6', 'right_joint_7'
            ]
            if all(j in name_to_pos for j in joint_names_order):
                self.joint_states_init = np.array([name_to_pos[j] for j in joint_names_order], dtype=np.float32)

        self.update_latest_qpos()

    def joint_callback_left(self, msg):
        name_to_pos = dict(zip(msg.name, msg.position))
        self.latest_joint_data[self.left_hand_name_space + 'joint_states'].update(name_to_pos)
        self.update_latest_qpos()

    def joint_callback_right(self, msg):
        name_to_pos = dict(zip(msg.name, msg.position))
        self.latest_joint_data[self.right_hand_name_space + 'joint_states'].update(name_to_pos)
        self.update_latest_qpos()

    def update_latest_qpos(self):
        joint_map = []
        joint_map += [(f'ewellix_lift_top_joint', 'joint_states')]
        joint_map += [(f'pan_joint', 'joint_states')]
        joint_map += [(f'tilt_joint', 'joint_states')]
        joint_map += [(f'left_joint_{i}', 'joint_states') for i in range(1, 8)]
        joint_map += [(f'right_joint_{i}', 'joint_states') for i in range(1, 8)]
        if 'real' == self.topic_cfg.mode:
            joint_map += [(f'joint_{i}.0', self.left_hand_name_space + 'joint_states') for i in range(16)]
            joint_map += [(f'joint_{i}.0', self.right_hand_name_space + 'joint_states') for i in range(16)]
        elif 'sim' == self.topic_cfg.mode:
            joint_map += [(f'left_hand_joint_{i}', 'joint_states') for i in range(16)]
            joint_map += [(f'right_hand_joint_{i}', 'joint_states') for i in range(16)]

        qpos = []
        for name, topic in joint_map:
            val = self.latest_joint_data[topic].get(name)
            if val is None:
                return
            qpos.append(val)

        self.latest_qpos = np.array(qpos, dtype=np.float32)     # 50

    def image_callback(self, msg):
        if self.latest_qpos is None or self.latest_header is None or self.clutch_on is False or self.clutch_on is None:
            # self.get_logger().warn(f"Cannot move due to qpos: {self.latest_qpos}, header: {self.latest_header}, clutch: {self.clutch_on}")
            return

        image_np = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, -1)
        image_resized = cv2.resize(image_np, (640, 480), interpolation=cv2.INTER_AREA)
        image_tensor = get_image(image_resized)
        qpos = self.pre_process(self.latest_qpos)
        qpos_tensor = torch.tensor(qpos, dtype=torch.float32).unsqueeze(0).cuda()

        if not hasattr(self, "_logged_dims"):
            self.get_logger().info(f":rocket: [DIM DEBUG] qpos_tensor shape (Input State): {qpos_tensor.shape}")
            self.get_logger().info(f":rocket: [DIM DEBUG] image_tensor shape (Input Image): {image_tensor.shape}")
            self.get_logger().info(f":rocket: [DIM DEBUG] topic.yaml action_names length: {len(self.ordered_action_names)}")
            self._logged_dims = True

        with torch.no_grad():
            if self.iteration_count % self.query_frequency == 0:
                torch.cuda.synchronize()
                _t0 = time.perf_counter()
                self.all_actions = self.policy(qpos_tensor, image_tensor)
                torch.cuda.synchronize()
                print(f"[infer] {(time.perf_counter() - _t0) * 1000:.1f} ms", flush=True)
                if not hasattr(self, "_logged_out_dims"):
                    self.get_logger().info(f":rocket: [DIM DEBUG] all_actions shape from policy: {self.all_actions.shape}")
                    self._logged_out_dims = True
            else:
                raw_action = self.all_actions[:, self.iteration_count % self.query_frequency]
                raw_action = raw_action.squeeze(0).cpu().numpy()
                action = self.post_process(raw_action)
                if not hasattr(self, "_logged_final_action"):
                    self.get_logger().info(f":rocket: [DIM DEBUG] final action shape (post_process): {action.shape}")
                    self._logged_final_action = True
                self.publish_joint_command(action)

            self.iteration_count += 1

    def publish_joint_command(self, raw_action):
        # print(len(raw_action), raw_action, self.clutch_on)
        if self.joint_states_init is None or len(raw_action) != 49: # 여기 TODO, hardcode!
            self.get_logger().warn("Invalid joint_states_init or raw_action length.")
            return

        try:
            joint_msg = JointState()
            joint_msg.header = self.latest_header
            joint_msg.name = self.ordered_action_names

            base_pos = (
                [float(0.4),
                 float(0.0),
                 float(1.0533)]
                if self.topic_cfg.mode == 'real'
                else [float(x) for x in raw_action[:3]]
            )

            # TODO, hardcode! 4 for sim, 3 for real
            offset = 3  # 0 (w/o lift & pan-tilt) or 4 (w/o lift & pan-tilt action)
            arm_pos = [float(x) for x in raw_action[offset:14+offset]]
            hand_pos = [float(x) for x in raw_action[14+offset:]] #여기 dummy action

            joint_msg.position = base_pos + arm_pos + hand_pos
            joint_msg.name = list(joint_msg.name) + ["ewellix_lift_top2_joint"]  # [261112] top2 = 0 like data collection
            joint_msg.position = list(joint_msg.position) + [0.15]

            # fianl cmd
            cvt_joint_msg = self.xf.prepare_joint_command(joint_msg)
            # print(cvt_joint_msg.position[2])

            self.joint_publisher.publish(cvt_joint_msg)
        except Exception as e:
            self.get_logger().error(f"Failed to publish joint command: {e}")
            traceback.print_exc()


def main(args):
    rclpy.init()
    executor = PolicyExecutor(args)
    try:
        rclpy.spin(executor)
    except KeyboardInterrupt:
        executor.get_logger().info("Policy executor shutting down.")
    finally:
        executor.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    # 필수 인자
    parser.add_argument('--ckpt_dir', type=str, required=True, help='Checkpoint directory')
    parser.add_argument('--policy_class', type=str, required=True, help='Policy class to use')
    parser.add_argument('--task_name', type=str, required=True, help='Task name')
    parser.add_argument('--seed', type=int, required=True, help='Random seed')
    parser.add_argument('--num_steps', type=int, required=True, help='Number of training steps')
    parser.add_argument('--lr', type=float, required=True, help='Learning rate')

    # ACT 관련 인자
    parser.add_argument('--kl_weight', type=int, default=10, help='KL Weight')
    parser.add_argument('--chunk_size', type=int, default=100, help='Chunk size')
    parser.add_argument('--hidden_dim', type=int, default=512, help='Hidden dimension')
    parser.add_argument('--dim_feedforward', type=int, default=3200, help='Feedforward dimension')
    parser.add_argument('--temporal_agg', action='store_true', help='Use temporal aggregation')
    parser.add_argument('--use_vq', action='store_true', help='Use vector quantization')
    parser.add_argument('--vq_class', type=int, default=None, help='Vector quantization class')
    parser.add_argument('--vq_dim', type=int, default=None, help='Vector quantization dimension')
    parser.add_argument('--no_encoder', action='store_true', help='Disable encoder')

    # 추가 설정
    parser.add_argument('--load_pretrain', action='store_true', help='Load pretrained model')
    parser.add_argument('--eval_every', type=int, default=500, help='Evaluation frequency')
    parser.add_argument('--validate_every', type=int, default=500, help='Validation frequency')
    parser.add_argument('--save_every', type=int, default=500, help='Checkpoint save frequency')

    # 인자 파싱 후 main() 실행
    main(vars(parser.parse_args()))