"""Replaceable execution boundary used only by the admission gate worker.

``actual_execution_ms`` measures the warmed, synchronized operation loop.
Allocation and warmup are separately reported as ``preparation_ms``. Neither
duration includes time spent waiting in the admission queue. ``trajectory_cpu``
instead measures the complete trajectory-planning call, including validation
and constructing a serialization-ready result; it does not emulate GPU work.
"""

from dataclasses import dataclass
from copy import deepcopy
import json
import time
from typing import Protocol


@dataclass(frozen=True)
class ExecutionResult:
    actual_execution_ms: float
    preparation_ms: float = 0.0
    details: dict = None


class ExecutorUnavailableError(RuntimeError):
    """GPU completion could not be confirmed; further dispatch must stop."""


class PlanningFailureError(RuntimeError):
    """A completed planning computation did not produce a valid trajectory."""

    def __init__(self, message, details=None, actual_execution_ms=None):
        super().__init__(message)
        self.details = details or {}
        self.actual_execution_ms = actual_execution_ms


class Executor(Protocol):
    """Implement this boundary to replace synthetic backup with cuRobo later."""

    backend: str

    def initialize(self): ...
    def execute(self, request: dict) -> ExecutionResult: ...
    def close(self): ...


class MockExecutor:
    """CPU sleep simulation; creates no GPU load."""

    backend = 'mock'
    accepted_workload_types = ('synthetic_matmul',)

    def __init__(self, iteration_ms=1.0):
        self.iteration_ms = iteration_ms

    def initialize(self):
        pass

    def execute(self, request):
        work = request['workload']
        before = time.perf_counter_ns()
        time.sleep(work['warmup_iterations'] * self.iteration_ms / 1000.0)
        start = time.perf_counter_ns()
        time.sleep(work['iterations'] * self.iteration_ms / 1000.0)
        end = time.perf_counter_ns()
        return ExecutionResult((end - start) / 1e6, (start - before) / 1e6)

    def close(self):
        pass


class TorchCudaExecutor:
    """Float32 matrix products on an explicitly selected CUDA device.

    No torch import or CUDA initialization occurs until initialize(), which the
    gate invokes on its single execution worker. CUDA absence is a failure;
    there is deliberately no CPU fallback.
    """

    backend = 'torch_cuda'
    accepted_workload_types = ('synthetic_matmul',)

    def __init__(self, gpu_id=0, allow_tf32=False):
        self.gpu_id = gpu_id
        self.allow_tf32 = allow_tf32
        self._torch = None
        self._buffers = None
        self._size = None

    def initialize(self):
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('torch_cuda requires a CUDA-enabled PyTorch and available CUDA GPU')
        if self.gpu_id >= torch.cuda.device_count():
            raise ValueError('gpu_id is outside the available CUDA device range')
        self._torch = torch
        self._device = torch.device('cuda', self.gpu_id)
        torch.cuda.set_device(self._device)
        torch.backends.cuda.matmul.allow_tf32 = self.allow_tf32
        torch.cuda.synchronize(self._device)

    def execute(self, request):
        if self._torch is None:
            raise RuntimeError('executor is not initialized')
        torch = self._torch
        work = request['workload']
        before = time.perf_counter_ns()
        try:
            with torch.cuda.device(self._device), torch.no_grad():
                size = work['matrix_size']
                if self._size != size:
                    self._buffers = None
                    a = torch.randn((size, size), device=self._device, dtype=torch.float32)
                    b = torch.randn((size, size), device=self._device, dtype=torch.float32)
                    out = torch.empty_like(a)
                    self._buffers = (a, b, out)
                    self._size = size
                a, b, out = self._buffers
                for _ in range(work['warmup_iterations']):
                    torch.mm(a, b, out=out)
                torch.cuda.synchronize(self._device)
                start = time.perf_counter_ns()
                for _ in range(work['iterations']):
                    torch.mm(a, b, out=out)
                torch.cuda.synchronize(self._device)
                end = time.perf_counter_ns()
        except Exception as error:
            # Some launches may already have succeeded when a later call fails.
            # Never let another managed job overlap those unconfirmed launches.
            try:
                torch.cuda.synchronize(self._device)
            except Exception as sync_error:
                raise ExecutorUnavailableError(
                    'CUDA execution failed and completion cannot be confirmed; restart required: '
                    + str(sync_error)) from error
            raise
        return ExecutionResult((end - start) / 1e6, (start - before) / 1e6)

    def close(self):
        self._buffers = None


class TrajectoryCpuExecutor:
    """Compute a genuine bounded trajectory using the standard-library planner.

    The complete computation runs on the gate's single worker. No sleep,
    target-duration calibration, or matrix multiplication substitutes for
    planning. The result stays available as ``last_trajectory`` for an offline
    artifact writer; ROS events contain only a bounded planning summary.
    """

    backend = 'trajectory_cpu'
    accepted_workload_types = ('trajectory',)

    def __init__(self, config=None, planner=None, monotonic_ns=time.perf_counter_ns):
        self.config = deepcopy(config) if config is not None else None
        self._planner = planner
        self._clock = monotonic_ns
        self.last_trajectory = None

    @property
    def planner(self):
        """The initialized planner, available to offline FK/artifact tools."""
        return self._planner

    def initialize(self):
        if self._planner is None:
            from .trajectory import TrajectoryPlanner
            config = self.config
            if isinstance(config, dict) and 'trajectory_cpu' in config:
                config = config['trajectory_cpu']
            self._planner = TrajectoryPlanner(config)

    def validate_workload(self, workload):
        from .trajectory import validate_planning_request
        config = self.config
        if isinstance(config, dict) and 'trajectory_cpu' in config:
            config = config['trajectory_cpu']
        planning = validate_planning_request(workload.get('planning'), config)
        if 'goal_orientation_wxyz' in planning:
            raise ValueError('trajectory_cpu supports Cartesian position goals without orientation constraints')
        return {'type': 'trajectory', 'planning': planning}

    @staticmethod
    def _summary(result):
        keys = ('success', 'failure_reason', 'planner_id', 'robot_model_id',
                'compute_backend', 'robot_model_is_synthetic', 'collision_model',
                'robot_model_metadata', 'collision_model_is_approximate',
                'dof', 'joint_names', 'joint_types', 'joint_position_units', 'units',
                'self_collision_checked', 'direct_edge_valid',
                'goal_error_m', 'phases_ms', 'counters', 'path_length_rad',
                'path_length_joint_space', 'path_length_metric',
                'trajectory_duration_s', 'output_waypoint_count',
                'resolved_goal_joint_positions', 'resolved_goal_position_m',
                'raw_path_waypoint_count', 'path_waypoint_count')
        return {key: deepcopy(result[key]) for key in keys if key in result}

    def execute(self, request):
        if self._planner is None:
            raise RuntimeError('trajectory executor is not initialized')
        self.last_trajectory = None
        start = self._clock()
        result = self._planner.plan(deepcopy(request['workload']['planning']))
        if not isinstance(result, dict) or not isinstance(result.get('success'), bool):
            raise RuntimeError('planner must return a result object with boolean success')
        summary = self._summary(result)
        # Ensure all trajectory samples are ready for a JSON artifact before the
        # timer ends, even though only the summary is sent over ROS.
        json.dumps(result, allow_nan=False, separators=(',', ':'))
        actual_ms = max(0.0, (self._clock() - start) / 1e6)
        self.last_trajectory = result
        details = {'trajectory': summary}
        if not result['success']:
            raise PlanningFailureError(
                str(result.get('failure_reason', 'trajectory planning failed')),
                details=details, actual_execution_ms=actual_ms)
        return ExecutionResult(actual_ms, 0.0, details)

    def close(self):
        pass
