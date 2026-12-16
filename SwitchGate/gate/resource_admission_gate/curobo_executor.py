"""Optional cuRobo v0.7.8 whole-trajectory executor (no import-time GPU deps).

This adapter deliberately targets the v1 MotionGen API at NVlabs/curobo tag
v0.7.8. The project's current main branch uses a different API. It performs
planning only; it never commands a robot or advances an Isaac Sim scene.

The measured interval starts after a pre-measurement CUDA synchronization and
ends after planning, interpolated-trajectory transfer to CPU Python lists, and
a final CUDA synchronization. It includes per-request world/tensor preparation
and excludes queue waiting and initialize()/warmup(). This wall interval is
not the sum of GPU kernel execution times. Other processes can contend for the
device, and synchronizing this process does not wait for their GPU queues.

Primitive collision checking uses cuboids. Input spheres are conservatively
enclosed by axis-aligned cuboids of side 2r; this representation is reported in
every result, and is different from the CPU simulator's spherical geometry.
"""

import copy
import importlib
import json
import math
import re
import time
from pathlib import Path
import xml.etree.ElementTree as ET

from .executors import ExecutionResult, ExecutorUnavailableError, PlanningFailureError


class CuroboPlanningError(PlanningFailureError):
    """A measured query failed to produce a successful full trajectory."""

    def __init__(self, message, details, actual_execution_ms=None):
        super().__init__(message, details, actual_execution_ms)


def _float(value, name, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(name + " must be a finite number")
    try:
        number = float(value)
    except (OverflowError, ValueError):
        raise ValueError(name + " must be a finite number") from None
    if not math.isfinite(number) or (positive and number <= 0):
        raise ValueError(name + " must be finite" + (" and positive" if positive else ""))
    return number


def _int(value, name, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError("{} must be an integer in {}..{}".format(name, low, high))
    return value


def _vector(value, length, name):
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ValueError("{} must contain {} values".format(name, length))
    return [_float(item, name) for item in value]


def _quaternion(value, name):
    values = _vector(value, 4, name)
    norm = math.sqrt(sum(item * item for item in values))
    if not math.isfinite(norm) or norm <= 1e-12:
        raise ValueError(name + " must have a nonzero finite norm")
    return [item / norm for item in values]


def _scalar(value):
    if value is None:
        return None
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, (float, int)) and not isinstance(value, bool):
        try:
            number = float(value)
        except OverflowError:
            return None
        return number if math.isfinite(number) else None
    return None


class CuroboExecutor:
    backend = "curobo"
    accepted_workload_types = ("trajectory",)
    api_profile = "curobo_v0_7_8_motiongen"

    DEFAULTS = {
        "robot_config": "franka.yml", "gpu_id": 0,
        "interpolation_dt_s": 0.01, "interpolation_steps": 10000,
        "trajopt_tsteps": 32, "num_ik_seeds": 32, "num_graph_seeds": 4,
        "num_trajopt_seeds": 4, "use_cuda_graph": True,
        "max_attempts": 5, "timeout_s": 10.0, "max_obstacles": 64,
        "seed": 1531, "world": {},
        "self_collision_check": True, "self_collision_opt": True,
        "model_metadata": {},
    }

    def __init__(self, config=None):
        if config is None:
            config = {}
        if not isinstance(config, dict):
            raise ValueError("cuRobo config must be a JSON object")
        if "curobo" in config:
            config = config["curobo"]
        elif any(key in config for key in ("robot", "planner", "scenarios", "benchmark")):
            config = {}
        if not isinstance(config, dict):
            raise ValueError("curobo config section must be a JSON object")
        unknown = set(config) - set(self.DEFAULTS)
        if unknown:
            raise ValueError("Unknown curobo settings: " + ", ".join(sorted(unknown)))
        self.config = copy.deepcopy(self.DEFAULTS)
        self.config.update(copy.deepcopy(config))
        cfg = self.config
        metadata = cfg["model_metadata"]
        if not isinstance(metadata, dict):
            raise ValueError("model_metadata must be a bounded JSON object")
        try:
            serialized_metadata = json.dumps(metadata, allow_nan=False)
        except (ValueError, TypeError, OverflowError) as error:
            raise ValueError("model_metadata must contain finite JSON data") from error
        if len(serialized_metadata.encode('utf-8')) > 16384:
            raise ValueError("model_metadata exceeds its 16 KiB summary limit")
        self.model_metadata = copy.deepcopy(metadata)
        self.joint_names = None
        self._robot_kinematics = None
        robot = cfg["robot_config"]
        if isinstance(robot, str) and robot:
            self.dof = 7
            self.robot_config_label = robot if len(robot) <= 256 else Path(robot).name[:256]
        elif isinstance(robot, dict):
            definition = robot.get("robot_cfg", robot)
            kinematics = definition.get("kinematics") if isinstance(definition, dict) else None
            cspace = kinematics.get("cspace") if isinstance(kinematics, dict) else None
            names = cspace.get("joint_names") if isinstance(cspace, dict) else None
            if (not isinstance(names, list) or not 1 <= len(names) < 128
                    or any(not isinstance(name, str) or not name or len(name) > 160 for name in names)
                    or len(set(names)) != len(names)):
                raise ValueError("inline robot_config requires cspace.joint_names with 1..127 unique names")
            locks = kinematics.get("lock_joints", {})
            if locks is None:
                locks = {}
            if not isinstance(locks, dict) or any(not isinstance(name, str) or not name for name in locks):
                raise ValueError("kinematics.lock_joints must be a named-joint dictionary")
            for name, value in locks.items():
                _float(value, "lock_joints." + name)
            self.joint_names = [name for name in names if name not in locks]
            if not self.joint_names:
                raise ValueError("inline robot_config has no unlocked active joints")
            self.dof = len(self.joint_names)
            self._robot_kinematics = kinematics
            self.robot_config_label = "inline_robot_config"
            expected = metadata.get("active_joint_names")
            if expected is not None and expected != self.joint_names:
                raise ValueError("model_metadata.active_joint_names must match unlocked cspace joint order")
        else:
            raise ValueError("robot_config must be a cuRobo YAML name or an inline robot configuration object")
        units = metadata.get("joint_position_units")
        if units is None and self._robot_kinematics is not None:
            # Read only kinematic joint types when a local URDF is available.
            # No mesh, ROS, torch, or cuRobo import is needed for this inference.
            urdf = self._robot_kinematics.get("urdf_path")
            if isinstance(urdf, str) and Path(urdf).is_file():
                joint_types = {joint.get("name"): joint.get("type")
                               for joint in ET.parse(urdf).getroot().findall("joint")}
                units = ["m" if joint_types.get(name) == "prismatic" else "rad"
                         if joint_types.get(name) in ("revolute", "continuous") else "unspecified"
                         for name in self.joint_names]
        if units is None:
            units = ["rad" if isinstance(robot, str) else "unspecified"] * self.dof
        if (not isinstance(units, list) or len(units) != self.dof
                or any(unit not in ("rad", "m", "unspecified") for unit in units)):
            raise ValueError("joint_position_units must have one rad, m, or unspecified unit per active joint")
        self.joint_position_units = list(units)
        self._runtime_joint_names = None
        self._input_order = self._output_order = None
        for key, low, high in (
                ("gpu_id", 0, 255), ("interpolation_steps", 2, 100000),
                ("trajopt_tsteps", 4, 512), ("num_ik_seeds", 1, 1024),
                ("num_graph_seeds", 1, 256), ("num_trajopt_seeds", 1, 256),
                ("max_attempts", 1, 100), ("max_obstacles", 1, 4096),
                ("seed", 0, 2147483647)):
            _int(cfg[key], key, low, high)
        for key in ("interpolation_dt_s", "timeout_s"):
            cfg[key] = _float(cfg[key], key, positive=True)
        for name in ("use_cuda_graph", "self_collision_check", "self_collision_opt"):
            if type(cfg[name]) is not bool:
                raise ValueError(name + " must be boolean")
        self._base_world = self._world_dictionary(cfg["world"])
        self._torch = self._motion_gen = None
        self._runtime = None
        self._device = self._tensor_args = None
        self._version = None
        self.initialization_ms = None
        self.warmup_ms = None
        self.last_trajectory = None

    def _world_dictionary(self, value, obstacles=None):
        if not isinstance(value, dict) or set(value) - {"cuboid", "sphere"}:
            raise ValueError("world supports only cuboid and sphere dictionaries")
        cuboids = {}
        for shape in ("cuboid", "sphere"):
            entries = value.get(shape, {})
            if not isinstance(entries, dict):
                raise ValueError("world." + shape + " must be a named-object dictionary")
            for name, item in entries.items():
                if not isinstance(name, str) or not name or not isinstance(item, dict):
                    raise ValueError("world objects require string names and object definitions")
                pose = _vector(item.get("pose"), 7, "world object pose")
                pose[3:] = _quaternion(pose[3:], "world object quaternion")
                if shape == "cuboid":
                    dims = _vector(item.get("dims"), 3, "cuboid dims")
                    if any(size <= 0 for size in dims):
                        raise ValueError("cuboid dims must be positive")
                else:
                    radius = _float(item.get("radius"), "sphere radius", positive=True)
                    dims = [2.0 * radius] * 3
                    pose[3:] = [1.0, 0.0, 0.0, 0.0]
                cuboids[shape + ":" + name] = {"pose": pose, "dims": dims}
        if obstacles is not None:
            if not isinstance(obstacles, list):
                raise ValueError("planning.obstacles must be a list")
            for index, obstacle in enumerate(obstacles):
                if not isinstance(obstacle, dict):
                    raise ValueError("planning obstacle must be an object")
                center = _vector(obstacle.get("center_m"), 3, "obstacle center_m")
                radius = _float(obstacle.get("radius_m"), "obstacle radius_m", positive=True)
                cuboids["request_sphere:" + str(index)] = {
                    "pose": center + [1.0, 0.0, 0.0, 0.0], "dims": [2.0 * radius] * 3}
        if len(cuboids) > self.config["max_obstacles"]:
            raise ValueError("static and request obstacles exceed curobo.max_obstacles")
        return {"cuboid": cuboids}

    @staticmethod
    def _load_runtime():
        """Kept behind initialize() so Windows pure logic never imports torch."""
        try:
            torch = importlib.import_module("torch")
            curobo = importlib.import_module("curobo")
            version = str(getattr(curobo, "__version__", "unknown"))
            if not re.fullmatch(r"v?0\.7\.8(?:\+[^ ]+)?", version):
                raise RuntimeError("This adapter requires cuRobo v0.7.8 MotionGen API; found "
                                   + version + ". Pin NVlabs/curobo to tag v0.7.8.")
            motion = importlib.import_module("curobo.wrap.reacher.motion_gen")
            base = importlib.import_module("curobo.types.base")
            state = importlib.import_module("curobo.types.state")
            math_types = importlib.import_module("curobo.types.math")
            geometry = importlib.import_module("curobo.geom.types")
            collision = importlib.import_module("curobo.geom.sdf.world")
        except ImportError as error:
            raise RuntimeError(
                "backend=curobo requires CUDA-enabled PyTorch and NVlabs/curobo tag v0.7.8; "
                "install them in the target environment; no CPU fallback is used") from error
        return {"torch": torch, "curobo": curobo, "MotionGen": motion.MotionGen,
                "MotionGenConfig": motion.MotionGenConfig,
                "MotionGenPlanConfig": motion.MotionGenPlanConfig,
                "TensorDeviceType": base.TensorDeviceType, "JointState": state.JointState,
                "Pose": math_types.Pose, "WorldConfig": geometry.WorldConfig,
                "CollisionCheckerType": collision.CollisionCheckerType}

    def initialize(self):
        if self._motion_gen is not None:
            raise RuntimeError("cuRobo executor is already initialized")
        before = time.perf_counter_ns()
        runtime = self._load_runtime()
        version = str(getattr(runtime["curobo"], "__version__", "unknown"))
        if not re.fullmatch(r"v?0\.7\.8(?:\+[^ ]+)?", version):
            raise RuntimeError("This adapter requires cuRobo v0.7.8 MotionGen API; found " + version
                               + ". Pin NVlabs/curobo to tag v0.7.8, not its main branch.")
        torch = runtime["torch"]
        if not torch.cuda.is_available():
            raise RuntimeError("backend=curobo requires an available CUDA GPU; no CPU fallback")
        if self.config["gpu_id"] >= torch.cuda.device_count():
            raise ValueError("curobo.gpu_id is outside the available CUDA device range")
        self._runtime, self._torch, self._version = runtime, torch, version
        self._device = torch.device("cuda", self.config["gpu_id"])
        torch.cuda.set_device(self._device)
        self._tensor_args = runtime["TensorDeviceType"](device=self._device, dtype=torch.float32)
        cfg = self.config
        with torch.cuda.device(self._device), torch.no_grad():
            world = runtime["WorldConfig"].from_dict(copy.deepcopy(self._base_world))
            motion_cfg = runtime["MotionGenConfig"].load_from_robot_config(
                copy.deepcopy(cfg["robot_config"]), world, self._tensor_args,
                interpolation_dt=cfg["interpolation_dt_s"],
                interpolation_steps=cfg["interpolation_steps"],
                trajopt_tsteps=cfg["trajopt_tsteps"],
                num_ik_seeds=cfg["num_ik_seeds"], num_graph_seeds=cfg["num_graph_seeds"],
                num_trajopt_seeds=cfg["num_trajopt_seeds"],
                use_cuda_graph=cfg["use_cuda_graph"],
                collision_checker_type=runtime["CollisionCheckerType"].PRIMITIVE,
                collision_cache={"obb": cfg["max_obstacles"]},
                ik_seed=cfg["seed"], graph_seed=cfg["seed"],
                self_collision_check=cfg["self_collision_check"],
                self_collision_opt=cfg["self_collision_opt"],
                evaluate_interpolated_trajectory=True)
            motion_gen = runtime["MotionGen"](motion_cfg)
            names = list(motion_gen.kinematics.joint_names)
            if (motion_gen.dof != self.dof or len(names) != self.dof
                    or any(not isinstance(name, str) or not name for name in names)
                    or len(set(names)) != self.dof):
                raise ValueError("cuRobo runtime active DOF/names differ from the configured {} joints".format(self.dof))
            if self.joint_names is None:
                self.joint_names = list(names)
            elif set(names) != set(self.joint_names):
                raise ValueError("cuRobo runtime active joint names differ from unlocked cspace names; "
                                 "check lock_joints and the selected robot")
            self._runtime_joint_names = names
            # cuRobo traverses the end-effector chain first, which can differ
            # from configured cspace order on a branched whole-body model.
            # Both request values and returned rows are mapped by physical name.
            self._input_order = [self.joint_names.index(name) for name in names]
            self._output_order = [names.index(name) for name in self.joint_names]
            torch.cuda.synchronize(self._device)
            warmup_start = time.perf_counter_ns()
            motion_gen.warmup(enable_graph=True, warmup_js_trajopt=True)
            torch.cuda.synchronize(self._device)
            self.warmup_ms = (time.perf_counter_ns() - warmup_start) / 1e6
            self._motion_gen = motion_gen
        self.initialization_ms = (time.perf_counter_ns() - before) / 1e6

    def _planning(self, request):
        workload = request.get("workload")
        planning = workload.get("planning") if isinstance(workload, dict) else None
        if not isinstance(planning, dict):
            raise ValueError("cuRobo requests require workload.planning")
        unknown = set(planning) - {"start_joint_positions", "goal_joint_positions", "goal_position_m",
                                   "goal_orientation_wxyz", "obstacles", "seed"}
        if unknown:
            raise ValueError("Unsupported cuRobo planning fields: " + ", ".join(sorted(unknown)))
        start = _vector(planning.get("start_joint_positions"), self.dof, "start_joint_positions")
        goal_joint = planning.get("goal_joint_positions")
        goal_position = planning.get("goal_position_m")
        if (goal_joint is None) == (goal_position is None):
            raise ValueError("exactly one goal_joint_positions or goal_position_m is required")
        if goal_joint is not None:
            goal_joint = _vector(goal_joint, self.dof, "goal_joint_positions")
            if "goal_orientation_wxyz" in planning:
                raise ValueError("goal_orientation_wxyz is valid only for Cartesian goals")
        else:
            goal_position = _vector(goal_position, 3, "goal_position_m")
        orientation = planning.get("goal_orientation_wxyz")
        if orientation is not None:
            orientation = _quaternion(orientation, "goal_orientation_wxyz")
        if "seed" in planning:
            _int(planning["seed"], "planning.seed", 0, 2147483647)
        # Static geometry remains present when request obstacles are supplied.
        base_cuboids = copy.deepcopy(self._base_world["cuboid"])
        request_world = self._world_dictionary({}, planning.get("obstacles", []))
        base_cuboids.update(request_world["cuboid"])
        if len(base_cuboids) > self.config["max_obstacles"]:
            raise ValueError("static and request obstacles exceed curobo.max_obstacles")
        return planning, start, goal_joint, goal_position, orientation, {"cuboid": base_cuboids}

    def validate_workload(self, workload):
        """Validate on ROS callback without importing ROS, cuRobo, or torch."""
        if not isinstance(workload, dict) or workload.get("type") != "trajectory":
            raise ValueError("cuRobo requires workload.type=trajectory")
        planning, start, joint, position, orientation, _ = self._planning({"workload": workload})
        normalized = {"start_joint_positions": start,
                      "obstacles": copy.deepcopy(planning.get("obstacles", []))}
        if joint is not None:
            normalized["goal_joint_positions"] = joint
        else:
            normalized["goal_position_m"] = position
        if orientation is not None:
            normalized["goal_orientation_wxyz"] = orientation
        if "seed" in planning:
            normalized["seed"] = planning["seed"]
        return {"type": "trajectory", "planning": normalized}

    @staticmethod
    def _tolist(tensor):
        if tensor is None:
            return None
        return tensor.detach().cpu().tolist()

    def execute(self, request):
        if self._motion_gen is None or self._torch is None:
            raise RuntimeError("cuRobo executor is not initialized")
        self.last_trajectory = None
        runtime, torch = self._runtime, self._torch
        summary = {"success": False, "backend": self.backend, "api_profile": self.api_profile,
                   "curobo_version": self._version, "robot_config": self.robot_config_label,
                   "dof": self.dof, "joint_names": list(self.joint_names),
                   "joint_position_units": list(self.joint_position_units),
                   "robot_model_metadata": copy.deepcopy(self.model_metadata),
                   "robot_model_is_synthetic": self.model_metadata.get("robot_model_is_synthetic"),
                   "collision_model_is_approximate": self.model_metadata.get("collision_model_is_approximate"),
                   "runtime_joint_order_remapped": self._runtime_joint_names != self.joint_names,
                   "self_collision_check": self.config["self_collision_check"],
                   "self_collision_opt": self.config["self_collision_opt"],
                   "gpu_id": self.config["gpu_id"], "waypoint_count": 0,
                   "trajectory_duration_s": None, "initialization_ms": self.initialization_ms,
                   "warmup_ms": self.warmup_ms, "collision_geometry": "sphere_enclosing_cuboids",
                   "configured_seed": self.config["seed"], "request_seed_applied": False,
                   "timing_scope": "whole_query_through_full_cpu_trajectory_ready_excludes_queue_and_initialization",
                   "goal_type": None}
        begin = None
        try:
            with torch.cuda.device(self._device), torch.no_grad():
                # Establish a clean boundary for this process before measuring.
                torch.cuda.synchronize(self._device)
                begin = time.perf_counter_ns()
                planning, start, goal_joint, goal_position, orientation, world = self._planning(request)
                summary.update(obstacle_count=len(world["cuboid"]), request_seed=planning.get("seed"),
                               goal_type="joint" if goal_joint is not None else "cartesian")
                self._motion_gen.update_world(runtime["WorldConfig"].from_dict(world))
                names = list(self._motion_gen.kinematics.joint_names)
                if names != self._runtime_joint_names:
                    raise ValueError("cuRobo runtime joint order changed after initialization")
                runtime_start = [start[index] for index in self._input_order]
                start_state = runtime["JointState"].from_position(
                    self._tensor_args.to_device([runtime_start]), joint_names=names)
                plan_config = runtime["MotionGenPlanConfig"](
                    max_attempts=self.config["max_attempts"], timeout=self.config["timeout_s"])
                if goal_joint is not None:
                    goal_state = runtime["JointState"].from_position(
                        self._tensor_args.to_device([[goal_joint[index] for index in self._input_order]]),
                        joint_names=names)
                    result = self._motion_gen.plan_single_js(start_state, goal_state, plan_config)
                else:
                    if orientation is None:
                        kinematics = self._motion_gen.compute_kinematics(start_state)
                        # v0.7.8 MotionGen -> ArmBase returns KinematicModelState
                        # (ee_quat_seq), not CudaRobotModel.get_state()'s
                        # CudaRobotModelState (ee_quaternion).
                        orientation = self._tolist(kinematics.ee_quat_seq.reshape(-1, 4)[0])
                        summary["goal_orientation_source"] = "preserve_start_fk_orientation"
                    else:
                        summary["goal_orientation_source"] = "request_wxyz"
                    pose = runtime["Pose"].from_list(goal_position + orientation, self._tensor_args)
                    result = self._motion_gen.plan_single(start_state, pose, plan_config)
                torch.cuda.synchronize(self._device)
                summary["planner_success"] = bool(result.success.item())
                summary["planner_status"] = str(getattr(result, "status", "unknown"))
                summary["planner_reported_ms"] = {
                    key: (_scalar(getattr(result, key, None)) * 1000.0
                          if _scalar(getattr(result, key, None)) is not None else None)
                    for key in ("total_time", "solve_time", "ik_time", "graph_time",
                                "trajopt_time", "finetune_time")}
                if not summary["planner_success"]:
                    raise CuroboPlanningError("cuRobo did not generate a successful trajectory", {})
                trajectory = result.get_interpolated_plan()
                position = self._tolist(trajectory.position)
                # v0.7.8 single-query returns [T,DOF]; tolerate [1,T,DOF].
                if position and isinstance(position[0], list) and position[0] and isinstance(position[0][0], list):
                    position = position[0]
                if not position or len(position) > self.config["interpolation_steps"]:
                    raise ValueError("cuRobo trajectory is empty or exceeds interpolation_steps")
                if any(len(row) != self.dof or not all(math.isfinite(float(x)) for x in row) for row in position):
                    raise ValueError("cuRobo returned invalid joint trajectory positions")
                position = [[row[index] for index in self._output_order] for row in position]
                dt = _scalar(getattr(result, "interpolation_dt", None))
                if dt is None or dt <= 0:
                    raise ValueError("cuRobo did not return a positive interpolation_dt")
                path_length = sum(math.sqrt(sum((b-a)**2 for a, b in zip(previous, following)))
                                  for previous, following in zip(position, position[1:]))
                all_radians = all(unit == "rad" for unit in self.joint_position_units)
                full = {"joint_names": list(self.joint_names), "positions": position, "success": True,
                        "dof": self.dof, "joint_position_units": list(self.joint_position_units),
                        "robot_model_metadata": copy.deepcopy(self.model_metadata),
                        "robot_model_is_synthetic": self.model_metadata.get("robot_model_is_synthetic"),
                        "collision_model_is_approximate": self.model_metadata.get("collision_model_is_approximate"),
                        "trajectory_duration_s": (len(position) - 1) * dt,
                        "output_waypoint_count": len(position),
                        "path_length_rad": path_length if all_radians else None,
                        "path_length_joint_space": path_length,
                        "path_length_metric": "euclidean_in_configured_joint_coordinates",
                        "goal_error_m": _scalar(getattr(result, "position_error", None)),
                        "goal_error_rad": _scalar(getattr(result, "cspace_error", None)) if all_radians else None,
                        "goal_error_joint_space": _scalar(getattr(result, "cspace_error", None)),
                        "units": {"positions": list(self.joint_position_units),
                                  "velocities": [unit + "/s" for unit in self.joint_position_units],
                                  "accelerations": [unit + "/s^2" for unit in self.joint_position_units],
                                  "jerks": [unit + "/s^3" for unit in self.joint_position_units],
                                  "time_from_start_s": "s"},
                        "interpolation_dt_s": dt,
                        "time_from_start_s": [index * dt for index in range(len(position))]}
                for attribute, output in (("velocity", "velocities"),
                                          ("acceleration", "accelerations"),
                                          ("jerk", "jerks")):
                    values = self._tolist(getattr(trajectory, attribute, None))
                    if values and isinstance(values[0], list) and values[0] and isinstance(values[0][0], list):
                        values = values[0]
                    if values is not None and (len(values) != len(position) or any(
                            len(row) != self.dof or not all(math.isfinite(float(x)) for x in row) for row in values)):
                        raise ValueError("cuRobo returned invalid " + output)
                    if values is not None:
                        values = [[row[index] for index in self._output_order] for row in values]
                    full[output] = values if values is not None else []
                json.dumps(full, allow_nan=False, separators=(",", ":"))
                torch.cuda.synchronize(self._device)
                elapsed = (time.perf_counter_ns() - begin) / 1e6
                self.last_trajectory = full
                summary.update(success=True, full_generation_ms=elapsed,
                               waypoint_count=len(position), output_waypoint_count=len(position),
                               trajectory_duration_s=(len(position) - 1) * dt,
                               path_length_rad=full["path_length_rad"],
                               path_length_joint_space=path_length,
                               goal_error_m=full["goal_error_m"],
                               trajectory_returned_to_cpu=True)
                return ExecutionResult(elapsed, 0.0, details={"trajectory": summary})
        except Exception as error:
            try:
                torch.cuda.synchronize(self._device)
            except Exception as sync_error:
                unavailable = ExecutorUnavailableError(
                    "cuRobo failed and CUDA completion cannot be confirmed; restart required: " + str(sync_error))
                summary["error"] = str(error)
                summary["executor_unavailable"] = True
                if begin is not None:
                    summary["full_generation_ms"] = (time.perf_counter_ns() - begin) / 1e6
                    unavailable.actual_execution_ms = summary["full_generation_ms"]
                unavailable.details = {"trajectory": summary}
                raise unavailable from error
            if begin is not None:
                summary["full_generation_ms"] = (time.perf_counter_ns() - begin) / 1e6
            summary["error"] = str(error)
            raise CuroboPlanningError(str(error), {"trajectory": summary},
                                      summary.get("full_generation_ms")) from error

    def close(self):
        self._motion_gen = None
        self._runtime = None
        self._torch = None
        self.last_trajectory = None
