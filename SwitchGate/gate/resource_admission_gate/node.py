"""ROS 2 adapter. Importing this module requires neither ROS nor PyTorch."""

from dataclasses import fields
from copy import deepcopy
import json
import math
from pathlib import Path

from .core import AdmissionGate, GateConfig
from .executors import MockExecutor, TorchCudaExecutor


def resolve_trajectory_config_paths(config, config_directory):
    """Resolve asset references against a portable profile's own directory."""
    directory = Path(config_directory).resolve()
    result = deepcopy(config)
    path_keys = {'urdf_path', 'asset_root_path', 'collision_spheres_file',
                 'robot_config_file', 'mesh_root_path', 'checkpoint_path',
                 'normalization_json', 'policy_config_json'}

    def visit(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key in path_keys and isinstance(item, str) and item and '://' not in item:
                    candidate = Path(item)
                    value[key] = str(candidate if candidate.is_absolute() else (directory / candidate).resolve())
                elif key == 'robot_config' and isinstance(item, str):
                    candidate = directory / item
                    # Built-in cuRobo names such as franka.yml remain library names.
                    if candidate.is_file():
                        value[key] = str(candidate.resolve())
                else:
                    visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)
    visit(result)
    return result


def load_trajectory_config(filename):
    """Load a startup-only JSON profile, without introducing a YAML dependency."""
    if not filename:
        return None
    if not isinstance(filename, str):
        raise ValueError('trajectory_config_file must be a filename string')
    with open(filename, 'r', encoding='utf-8-sig') as stream:
        contents = stream.read(1048577)
    if len(contents.encode('utf-8')) > 1048576:
        raise ValueError('trajectory_config_file exceeds 1 MiB')

    def invalid_constant(value):
        raise ValueError('nonfinite JSON constant: ' + value)

    config = json.loads(contents, parse_constant=invalid_constant)
    if not isinstance(config, dict):
        raise ValueError('trajectory_config_file must contain a JSON object')
    return resolve_trajectory_config_paths(config, Path(filename).parent)


def make_executor(backend, gpu_id=0, allow_tf32=False, mock_iteration_ms=1.0,
                  trajectory_config_file=''):
    """Construct only the selected backend; CUDA imports remain lazy."""
    if backend == 'mock':
        return MockExecutor(mock_iteration_ms)
    if backend == 'torch_cuda':
        return TorchCudaExecutor(gpu_id, allow_tf32)
    if backend == 'trajectory_cpu':
        from .executors import TrajectoryCpuExecutor
        return TrajectoryCpuExecutor(config=load_trajectory_config(trajectory_config_file))
    if backend == 'curobo':
        from .curobo_executor import CuroboExecutor
        return CuroboExecutor(config=load_trajectory_config(trajectory_config_file))
    if backend == 'act_inference':
        from .act_executor import ActInferenceExecutor
        return ActInferenceExecutor(config=load_trajectory_config(trajectory_config_file))
    raise ValueError('backend must be mock, torch_cuda, trajectory_cpu, curobo, or act_inference')


def create_node():
    import rclpy
    from rclpy.clock import Clock, ClockType
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from rcl_interfaces.msg import ParameterDescriptor
    from std_msgs.msg import String
    from std_srvs.srv import Trigger

    class GateNode(Node):
        def __init__(self):
            super().__init__('resource_admission_gate')
            defaults = GateConfig()
            values = {field.name: getattr(defaults, field.name) for field in fields(defaults)}
            values.update(backend='mock', gpu_id=0, allow_tf32=False,
                          mock_iteration_ms=1.0, state_publish_period_ms=100.0,
                          max_message_bytes=65536, trajectory_config_file='')
            for name, value in values.items():
                self.declare_parameter(name, value, ParameterDescriptor(
                    read_only=True, description='Restart the node to change this parameter.'))
            parameters = {name: self.get_parameter(name).value for name in values}
            backend = parameters['backend']
            gpu_id = parameters['gpu_id']
            if isinstance(gpu_id, bool) or not isinstance(gpu_id, int) or gpu_id < 0:
                raise ValueError('gpu_id must be a nonnegative integer')
            iteration_ms = parameters['mock_iteration_ms']
            period = parameters['state_publish_period_ms']
            if not math.isfinite(iteration_ms) or iteration_ms <= 0:
                raise ValueError('mock_iteration_ms must be finite and positive')
            if not math.isfinite(period) or period <= 0:
                raise ValueError('state_publish_period_ms must be finite and positive')
            self._max_message_bytes = parameters['max_message_bytes']
            if self._max_message_bytes < 256:
                raise ValueError('max_message_bytes must be at least 256')
            config = GateConfig(**{field.name: parameters[field.name] for field in fields(defaults)})
            executor = make_executor(backend, gpu_id=gpu_id,
                                     allow_tf32=parameters['allow_tf32'],
                                     mock_iteration_ms=iteration_ms,
                                     trajectory_config_file=parameters['trajectory_config_file'])
            if backend == 'mock':
                self.get_logger().warning('backend=mock: CPU sleep simulation; no GPU load is generated.')
            elif backend == 'trajectory_cpu':
                self.get_logger().info(
                    'backend=trajectory_cpu: complete CPU trajectory planning; no GPU timing is inferred.')
            if config.decision_mode == 'bypass':
                self.get_logger().warning('decision_mode=bypass is for testing without Safety decision only.')
            qos = QoSProfile(depth=200, reliability=ReliabilityPolicy.RELIABLE)
            state_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                                  durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self._event_pub = self.create_publisher(String, '/resource_gate/events', qos)
            self._state_pub = self.create_publisher(String, '/resource_gate/state', state_qos)
            self._subscriptions = [
                self.create_subscription(String, '/resource_gate/requests',
                                         lambda msg: self._receive(msg, self.gate.submit), qos),
                self.create_subscription(String, '/resource_gate/decisions',
                                         lambda msg: self._receive(msg, self.gate.decide), qos),
                self.create_subscription(String, '/resource_gate/cancel',
                                         lambda msg: self._receive(msg, self.gate.cancel), qos)]
            self._resume_service = self.create_service(Trigger, '/resource_gate/resume_normal', self._resume)
            self._steady_clock = Clock(clock_type=ClockType.STEADY_TIME)
            self._timer = self.create_timer(period / 1000.0, self.publish_state, clock=self._steady_clock)
            # Start the non-daemon execution worker only after ROS setup succeeds.
            self.gate = AdmissionGate(executor, config)

        def _receive(self, message, callback):
            try:
                if len(message.data.encode('utf-8')) > self._max_message_bytes:
                    raise ValueError('message exceeds max_message_bytes')
                def invalid_constant(value):
                    raise ValueError('nonfinite JSON constant: ' + value)
                callback(json.loads(message.data, parse_constant=invalid_constant))
            except (ValueError, TypeError, KeyError, OverflowError) as exc:
                self.get_logger().warning('Rejected malformed input: ' + str(exc))

        def _resume(self, _request, response):
            response.success = self.gate.resume_normal()
            response.message = ('Explicitly resumed normal mode.' if response.success else
                                'Resume requires no running or queued backup job and a live gate.')
            return response

        def publish_state(self):
            for event in self.gate.drain_events():
                self._event_pub.publish(String(data=json.dumps(event, allow_nan=False)))
            self._state_pub.publish(String(data=json.dumps(self.gate.snapshot(), allow_nan=False)))

        def close(self):
            self._timer.cancel()
            self.gate.shutdown(wait=True)
            if rclpy.ok():
                self.publish_state()

    return GateNode()


def main(args=None):
    import rclpy
    from rclpy.executors import ExternalShutdownException
    rclpy.init(args=args)
    node = None
    try:
        node = create_node()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.close()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
