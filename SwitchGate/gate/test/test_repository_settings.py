"""Static extraction tests; no ROS, NumPy, PyYAML, policy, or robot code runs."""

import json
import math
from pathlib import Path
import tempfile
import unittest

from resource_admission_gate.repository_settings import extract_repository_settings


SOLVER_MODULE = "teleop.etri_arm_retargeting.kinova_arm_ik_solver.kinova_gen3_dual_arm_ik"
SOLVER_FILE = SOLVER_MODULE.replace(".", "/") + ".py"


def write_fixture(root):
    files = {
        "config/topic.yaml": """real_robot: False
sim:
  mode: 'sim'
  image: '/sim/image#camera'
  state: '/sim/state'
  action: '/sim/action'
  action_names: ['joint_a',
                 'joint_b']
real:
  mode: real
  image: /real/image
  state: /real/state
  action: /real/action
  action_names: ['joint_a']
""",
        "teleop/cfg/config.yaml": """sim:
  qpos_dim: 50
real:
  qpos_dim: 50
control:
  mode: position
  p_gain: 0.8
  d_gain: 0.05
dataset:
  rate: 30
""",
        "teleop/teleoperation.py": """raise RuntimeError('source must never execute')
from teleop.etri_arm_retargeting.kinova_arm_ik_solver.kinova_gen3_dual_arm_ik import KinovaGen3DualArmIK
class VuerTeleop:
    def __init__(self):
        urdf_path = 'robot/singlearm.urdf'
        self.ik = KinovaGen3DualArmIK(urdf_path, shoulder_offset=0.09 / 2, neck_offset=0.0)
        self.robot_arm_len = 0.85
        self.human_arm_len = 0.7
""",
        SOLVER_FILE: """import definitely_not_installed_numpy as np
def inverse_kinematics_solver():
    joint_min = np.array([-2*np.pi, -2.41, -3.15, -2.66, -2*np.pi, -2.23, -2*np.pi])
    joint_max = np.array([2*np.pi, 2.41, 3.15, 2.66, 2*np.pi, 2.23, 2*np.pi])
    eps = 1e-3
    IT_MAX = 30
    DT = 0.05
    damp = 1e-12
""",
        "act-plus-plus/evaluation.py": """class PolicyExecutor:
    def __init__(self, args):
        self.policy_config = {'action_dim':51, 'num_queries':args['chunk_size'],
                              'hidden_dim':args['hidden_dim'], 'temporal_agg':False,
                              'vq':args['use_vq']}
    def image_callback(self, image):
        if self.iteration_count % self.query_frequency == 0:
            self.all_actions = self.policy(image)
        else:
            self.publish_joint_command(self.all_actions)
parser.add_argument('--chunk_size', type=int, default=100)
parser.add_argument('--hidden_dim', type=int, default=512)
parser.add_argument('--use_vq', action='store_true')
""",
        "requirements.txt": "torch\ntorchvision==0.15.2\nnumpy==1.26.4\npin<3\nnlopt==2.7.1\n",
        "teleop/requirements.txt": "torch==2.5.1+cu118\ntorchvision==0.20.1+cu118\nnumpy==1.23.0\nisaacsim==4.5.0.0\n",
    }
    for side in ("left", "right"):
        relative = "teleop/ros2_pkgs/etri_kinova_pos_sender/etri_kinova_pos_sender/" + side + "_arm_pos_sender.py"
        files[relative] = """class ArmController:
    def __init__(self):
        self.p_gain = 2.5
        self.d_gain = 0.01
        self.max_velocity = 50.0
        self.target_deg_list = [90.0, -90.0, 90.0, -90.0, 0.0, 0.0, 0.0]
        self.timer = self.create_timer(0.05, self.control_loop)
"""
    documentation = {
        "Backbone": "ResNet-18", "Main Transformer": "Encoder 5 layers + Decoder 8 layers",
        "CVAE Encoder": "Transformer Encoder 5 layers", "Hidden / FFN Dim": "512 / 3,200 (8 heads)",
        "입력 (Image)": "640x480 RGB", "입력 (State)": "50", "출력 (Action)": "51",
        "Action Chunk Size": "100 steps", "전체 파라미터": "98,120,500", "Checkpoint 크기 (FP32)": "392.5 MB",
        "GPU": "NVIDIA RTX 6000 Ada Generation", "CUDA": "11.7", "PyTorch": "2.0.1+cu117",
        "정밀도": "FP32", "측정 방법": "50 warmups / 500 trials", "평균": "6.99 ms", "중앙값": "6.97 ms",
        "표준편차": "0.27 ms", "p90": "7.39 ms", "p95": "7.48 ms", "p99": "7.71 ms",
        "최대(최악)": "8.17 ms", "최소": "6.55 ms"}
    files["ckpt/README.md"] = "\n".join("| **{}** | {} |".format(key, value)
                                            for key, value in documentation.items())
    for relative, text in files.items():
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")


class RepositorySettingsTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        write_fixture(self.root)

    def test_extracts_source_without_executing_modules_or_loading_checkpoint(self):
        checkpoint = self.root / "ckpt" / "test.ckpt"
        checkpoint.write_bytes(b"invalid checkpoint must not be opened or deserialized")
        settings = extract_repository_settings(self.root)
        self.assertFalse(settings["source_code_executed"])
        self.assertFalse(settings["checkpoint_verified"])
        self.assertFalse(settings["checkpoint_inventory"]["contents_loaded"])
        self.assertEqual([str(Path("ckpt/test.ckpt"))], settings["checkpoint_inventory"]["present_files"])
        self.assertEqual(30, settings["ik"]["parameters"]["IT_MAX"])
        self.assertAlmostEqual(-2 * math.pi, settings["ik"]["joint_lower_limits_rad"][0])
        self.assertAlmostEqual(0.045, settings["ik"]["shoulder_offset_m"])
        self.assertEqual("/sim/image#camera", settings["topics"]["sim"]["image"])
        self.assertEqual(2, settings["topics"]["sim"]["action_joint_count"])
        json.dumps(settings, allow_nan=False)

    def test_pd_caps_and_teleop_controls_remain_distinct_and_follow_source_changes(self):
        path = self.root / "teleop/ros2_pkgs/etri_kinova_pos_sender/etri_kinova_pos_sender/left_arm_pos_sender.py"
        path.write_text(path.read_text(encoding="utf-8").replace("max_velocity = 50.0", "max_velocity = 40.0"), encoding="utf-8")
        control = extract_repository_settings(self.root)["control"]
        self.assertEqual(30, control["teleop"]["rate_hz"])
        self.assertEqual(0.8, control["teleop"]["p_gain"])
        self.assertEqual(20, control["real_arm"]["left"]["rate_hz"])
        self.assertEqual(2.5, control["real_arm"]["left"]["p_gain"])
        self.assertAlmostEqual(math.radians(40), control["real_arm"]["left"]["max_velocity_rad_s"])
        self.assertEqual(50.0, control["real_arm"]["right"]["max_velocity_deg_s"])

    def test_runtime_defaults_callback_gap_and_historical_claims_are_separate(self):
        settings = extract_repository_settings(self.root)
        runtime = settings["act"]["runtime"]
        self.assertEqual((50, 51, 100), (runtime["state_dim"], runtime["action_dim"], runtime["default_chunk_size"]))
        self.assertFalse(runtime["policy_config_defaults"]["vq"])
        self.assertTrue(runtime["skips_publish_on_query_callback"])
        historical = settings["act"]["historical_benchmark"]
        self.assertFalse(historical["measured_by_this_workspace"])
        self.assertEqual("6.99 ms", historical["metrics"]["평균"]["value"])
        self.assertEqual("documented_claim", historical["metrics"]["평균"]["provenance"]["kind"])
        self.assertEqual({"numpy", "torch", "torchvision"},
                         {item["package"] for item in settings["dependencies"]["contradictions"]})

    def test_evidence_identifies_actual_line_and_hash(self):
        settings = extract_repository_settings(self.root)
        evidence = settings["provenance"]["ik.parameters.IT_MAX"]
        source = (self.root / evidence["path"]).read_text(encoding="utf-8").splitlines()
        self.assertIn("IT_MAX = 30", source[evidence["line"] - 1])
        self.assertEqual(64, len(evidence["sha256"]))

    def test_unsupported_executable_numeric_expression_fails_without_execution(self):
        path = self.root / SOLVER_FILE
        path.write_text(path.read_text(encoding="utf-8").replace("IT_MAX = 30", "IT_MAX = __import__('os').system('DO_NOT_RUN')"), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "unsupported source expression"):
            extract_repository_settings(self.root)

    def test_yaml_object_tags_are_rejected(self):
        path = self.root / "teleop/cfg/config.yaml"
        path.write_text(path.read_text(encoding="utf-8").replace("rate: 30", "rate: !!python/object/apply:os.system ['DO_NOT_RUN']"), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "YAML tags"):
            extract_repository_settings(self.root)

    def test_real_unpacked_repository_when_present(self):
        root = Path(__file__).resolve().parents[3] / "etri-robot-hands-main/etri-robot-hands-main"
        if not root.is_dir():
            self.skipTest("optional unpacked original ETRI repository is not installed")
        settings = extract_repository_settings(root)
        self.assertEqual([50, 49], [settings["topics"][mode]["action_joint_count"] for mode in ("sim", "real")])
        self.assertEqual(30, settings["ik"]["parameters"]["IT_MAX"])
        self.assertEqual(50.0, settings["control"]["real_arm"]["left"]["max_velocity_deg_s"])
        self.assertTrue(settings["act"]["runtime"]["skips_publish_on_query_callback"])


if __name__ == "__main__":
    unittest.main()
