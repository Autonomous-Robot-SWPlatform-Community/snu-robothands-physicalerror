"""Adapter contract tests with fake cuRobo/CUDA objects, never hardware results."""

from contextlib import nullcontext
import copy
from dataclasses import dataclass
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from resource_admission_gate.curobo_executor import CuroboExecutor, CuroboPlanningError
from resource_admission_gate.executors import ExecutorUnavailableError


class FakeEnvironment:
    def __init__(self, version="0.7.8"):
        self.version = version
        self.ns = 0
        self.trace = []
        self.synchronizations = 0
        self.fail_sync_calls = set()
        self.success = True
        self.planning_error = None
        self.motion = None

    def step(self, name, ms=1):
        self.trace.append(name)
        self.ns += int(ms * 1e6)

    def tensor(self, value):
        environment = self

        class Tensor:
            def __init__(self, data):
                self.data = data

            def detach(self):
                return self

            def cpu(self):
                environment.step("cpu_transfer", 3)
                return self

            def tolist(self):
                return copy.deepcopy(self.data)

            def item(self):
                return self.data

            def reshape(self, *_):
                return self

            def __getitem__(self, index):
                return Tensor(self.data[index])

        return Tensor(value)

    def runtime(self):
        environment = self

        class Cuda:
            @staticmethod
            def is_available():
                return True

            @staticmethod
            def device_count():
                return 1

            @staticmethod
            def set_device(device):
                environment.step("set_device")

            @staticmethod
            def device(device):
                return nullcontext()

            @staticmethod
            def synchronize(device):
                environment.synchronizations += 1
                environment.step("sync", 2)
                if environment.synchronizations in environment.fail_sync_calls:
                    raise RuntimeError("simulated synchronization failure")

        class TensorDeviceType:
            def __init__(self, device, dtype):
                self.device = device
                self.dtype = dtype

            def to_device(self, value):
                environment.step("input_tensor", 2)
                return environment.tensor(value)

        class WorldConfig:
            @staticmethod
            def from_dict(value):
                environment.step("world_parse", 1)
                return copy.deepcopy(value)

        class MotionGenConfig:
            @staticmethod
            def load_from_robot_config(robot, world, tensor_args, **kwargs):
                environment.step("load_config", 20)
                return {"robot": robot, "world": world, "kwargs": kwargs}

        class JointState:
            @staticmethod
            def from_position(position, joint_names):
                return SimpleNamespace(position=position, joint_names=joint_names)

        class Pose:
            @staticmethod
            def from_list(value, tensor_args):
                environment.step("goal_pose", 2)
                return copy.deepcopy(value)

        class Result:
            def __init__(self):
                self.success = environment.tensor(environment.success)
                self.status = "SUCCESS" if environment.success else "NO_PATH"
                self.total_time = 0.02
                self.solve_time = 0.018
                self.ik_time = 0.003
                self.graph_time = 0.002
                self.trajopt_time = 0.012
                self.finetune_time = 0.001
                self.interpolation_dt = 0.01
                self.position_error = environment.tensor(0.001)
                self.cspace_error = environment.tensor(0.002)

            def get_interpolated_plan(self):
                environment.step("get_interpolated_plan", 2)
                return SimpleNamespace(
                    position=environment.tensor([[0.0] * 7, [0.1] * 7, [0.2] * 7]),
                    velocity=environment.tensor([[0.0] * 7] * 3),
                    acceleration=environment.tensor([[0.0] * 7] * 3),
                    jerk=environment.tensor([[0.0] * 7] * 3))

        @dataclass
        class KinematicModelState:
            # Exact relevant fields of v0.7.8 rollout KinematicModelState;
            # deliberately no lower-level CudaRobotModelState aliases.
            state_seq: object
            ee_pos_seq: object = None
            ee_quat_seq: object = None

        class MotionGen:
            def __init__(self, config):
                self.config = config
                self.dof = 7
                self.kinematics = SimpleNamespace(joint_names=["joint" + str(i) for i in range(7)])
                self.last_world = None
                self.last_goal = None
                self.last_plan_config = None
                environment.motion = self

            def warmup(self, **kwargs):
                self.warmup_kwargs = kwargs
                environment.step("warmup", 100)

            def update_world(self, world):
                self.last_world = world
                environment.step("update_world", 10)

            def plan_single_js(self, start, goal, plan_config):
                self.last_goal, self.last_plan_config = goal, plan_config
                environment.step("plan_joint", 20)
                if environment.planning_error:
                    raise environment.planning_error
                return Result()

            def plan_single(self, start, goal, plan_config):
                self.last_goal, self.last_plan_config = goal, plan_config
                environment.step("plan_cartesian", 20)
                return Result()

            def compute_kinematics(self, start):
                environment.step("start_fk", 4)
                return KinematicModelState(
                    start, environment.tensor([[.4, .1, .5]]),
                    environment.tensor([[1.0, 0.0, 0.0, 0.0]]))

        torch = SimpleNamespace(
            cuda=Cuda(), device=lambda *args: args, no_grad=nullcontext, float32="float32")
        return {"torch": torch, "curobo": SimpleNamespace(__version__=self.version),
                "MotionGen": MotionGen, "MotionGenConfig": MotionGenConfig,
                "MotionGenPlanConfig": lambda **kwargs: kwargs,
                "TensorDeviceType": TensorDeviceType, "WorldConfig": WorldConfig,
                "JointState": JointState, "Pose": Pose,
                "CollisionCheckerType": SimpleNamespace(PRIMITIVE="PRIMITIVE")}


class CuroboExecutorTests(unittest.TestCase):
    def initialize(self, config=None, environment=None):
        environment = environment or FakeEnvironment()
        executor = CuroboExecutor(config)
        with patch.object(CuroboExecutor, "_load_runtime", return_value=environment.runtime()), \
                patch("resource_admission_gate.curobo_executor.time.perf_counter_ns",
                      side_effect=lambda: environment.ns):
            executor.initialize()
        return executor, environment

    @staticmethod
    def request(**changes):
        planning = {"start_joint_positions": [0.0] * 7,
                    "goal_joint_positions": [0.2] * 7, "obstacles": [], "seed": 42}
        planning.update(changes)
        return {"job_id": "query", "workload": {"type": "trajectory", "planning": planning}}

    def execute(self, executor, environment, request):
        with patch("resource_admission_gate.curobo_executor.time.perf_counter_ns",
                   side_effect=lambda: environment.ns):
            return executor.execute(request)

    def test_construction_does_not_import_optional_dependencies(self):
        with patch("resource_admission_gate.curobo_executor.importlib.import_module") as importer:
            executor = CuroboExecutor()
        importer.assert_not_called()
        self.assertIsNone(executor.last_trajectory)

    def test_wrong_curobo_api_profile_fails_before_gpu_initialization(self):
        environment = FakeEnvironment("0.8.0")
        with self.assertRaisesRegex(RuntimeError, "v0.7.8"):
            self.initialize(environment=environment)
        self.assertNotIn("set_device", environment.trace)

    def test_warmup_once_in_initialize_and_full_return_ready_timing(self):
        executor, environment = self.initialize()
        initialized_trace = len(environment.trace)
        result = self.execute(executor, environment, self.request())
        trace = environment.trace[initialized_trace:]
        self.assertEqual("sync", trace[0])
        self.assertEqual("sync", trace[-1])
        self.assertEqual(1, environment.trace.count("warmup"))
        self.assertEqual(4, trace.count("cpu_transfer"))
        self.assertGreater(executor.warmup_ms, 100)
        self.assertLess(result.actual_execution_ms, executor.warmup_ms)
        summary = result.details["trajectory"]
        self.assertTrue(summary["success"])
        self.assertEqual(3, summary["waypoint_count"])
        self.assertEqual(0.02, summary["trajectory_duration_s"])
        self.assertEqual(20.0, summary["planner_reported_ms"]["total_time"])
        self.assertEqual(result.actual_execution_ms, summary["full_generation_ms"])
        self.assertEqual(0.001, summary["goal_error_m"])
        self.assertEqual(0.002, executor.last_trajectory["goal_error_rad"])
        self.assertEqual(0.0, result.preparation_ms)
        self.assertEqual([0.0, 0.01, 0.02], executor.last_trajectory["time_from_start_s"])
        json.dumps(executor.last_trajectory, allow_nan=False)
        json.dumps(result.details, allow_nan=False)

    def test_per_request_spheres_merge_static_world_and_cache_is_bounded(self):
        config = {"curobo": {"max_obstacles": 2, "world": {"cuboid": {
            "table": {"dims": [2, 2, .1], "pose": [0, 0, -.2, 1, 0, 0, 0]}}}}}
        executor, environment = self.initialize(config)
        request = self.request(obstacles=[{"center_m": [1, 2, 3], "radius_m": .1}])
        result = self.execute(executor, environment, request)
        world = environment.motion.last_world["cuboid"]
        self.assertIn("cuboid:table", world)
        self.assertEqual([.2, .2, .2], world["request_sphere:0"]["dims"])
        self.assertEqual("sphere_enclosing_cuboids", result.details["trajectory"]["collision_geometry"])
        request["workload"]["planning"]["obstacles"].append({"center_m": [0, 0, 0], "radius_m": .1})
        with self.assertRaisesRegex(ValueError, "max_obstacles"):
            executor.validate_workload(request["workload"])

    def test_cartesian_goal_supplied_orientation_routes_through_plan_single(self):
        executor, environment = self.initialize()
        result = self.execute(executor, environment, self.request(
            goal_joint_positions=None, goal_position_m=[.4, .1, .5],
            goal_orientation_wxyz=[2, 0, 0, 0]))
        self.assertIn("plan_cartesian", environment.trace)
        self.assertNotIn("start_fk", environment.trace)
        self.assertEqual([.4, .1, .5, 1.0, 0.0, 0.0, 0.0], environment.motion.last_goal)
        self.assertEqual("request_wxyz", result.details["trajectory"]["goal_orientation_source"])

    def test_cartesian_translation_preserves_start_orientation_when_unspecified(self):
        executor, environment = self.initialize()
        result = self.execute(executor, environment, self.request(
            goal_joint_positions=None, goal_position_m=[.4, .1, .5]))
        self.assertIn("start_fk", environment.trace)
        self.assertEqual("preserve_start_fk_orientation",
                         result.details["trajectory"]["goal_orientation_source"])

    def test_no_path_is_failed_query_with_elapsed_time_and_no_trajectory(self):
        executor, environment = self.initialize()
        environment.success = False
        with self.assertRaises(CuroboPlanningError) as raised:
            self.execute(executor, environment, self.request())
        summary = raised.exception.details["trajectory"]
        self.assertFalse(summary["success"])
        self.assertFalse(summary["planner_success"])
        self.assertGreater(summary["full_generation_ms"], 0)
        self.assertIsNone(executor.last_trajectory)

    def test_unconfirmed_cuda_completion_stops_executor_instead_of_cpu_fallback(self):
        executor, environment = self.initialize()
        environment.planning_error = RuntimeError("CUDA launch failed")
        environment.fail_sync_calls.add(environment.synchronizations + 2)
        with self.assertRaises(ExecutorUnavailableError) as raised:
            self.execute(executor, environment, self.request())
        self.assertTrue(raised.exception.details["trajectory"]["executor_unavailable"])
        self.assertIsNone(executor.last_trajectory)

    def test_invalid_configuration_and_ambiguous_goals_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown"):
            CuroboExecutor({"unsupported_setting": True})
        with self.assertRaises(ValueError):
            CuroboExecutor({"timeout_s": float("nan")})
        executor, environment = self.initialize()
        with self.assertRaisesRegex(ValueError, "exactly one"):
            executor.validate_workload(self.request(goal_position_m=[.4, .1, .5])["workload"])

    def test_real_gate_workload_validation_accepts_orientation_without_gpu_import(self):
        from resource_admission_gate.core import AdmissionGate, GateConfig
        environment = FakeEnvironment()
        executor = CuroboExecutor()
        with patch.object(CuroboExecutor, "_load_runtime", return_value=environment.runtime()):
            gate = AdmissionGate(executor, GateConfig(decision_mode="bypass"), autostart=False)
        request = self.request(goal_joint_positions=None, goal_position_m=[.4, .1, .5],
                               goal_orientation_wxyz=[1, 0, 0, 0])
        request.update(schema_version=1, kind="normal", producer_id="test",
                       session_id="session", submitted_at_unix_ns=1)
        self.assertTrue(gate.submit(request))
        self.assertTrue(gate.dispatch_once())
        completed = [event for event in gate.drain_events() if event["event_type"] == "completed"]
        self.assertEqual(1, len(completed))
        self.assertTrue(completed[0]["details"]["trajectory"]["success"])
        self.assertEqual(3, len(executor.last_trajectory["positions"]))
        gate.shutdown()


if __name__ == "__main__":
    unittest.main()
