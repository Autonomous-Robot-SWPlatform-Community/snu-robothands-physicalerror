"""Optional source ACT architecture inference, executed only by the gate worker.

The isolated runtime preserves the supplied ETRI DETRVAE/ResNet-18 architecture.
Architecture mode explicitly uses random parameters and synthetic images. A
finite action chunk is returned; no robot commands, goal planner, or simulated
GPU latency is produced. Checkpoint mode requires safe JSON configuration and
normalization exports plus tensor-only weights; pickle metadata is never read.
"""

from copy import deepcopy
import importlib
import json
import math
from pathlib import Path
import time

from .executors import ExecutionResult, ExecutorUnavailableError


def _finite(value, name, minimum=None, maximum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(name + ' must be a finite number')
    try:
        valid = math.isfinite(value)
    except OverflowError:
        valid = False
    if (not valid or (minimum is not None and value < minimum)
            or (maximum is not None and value > maximum)):
        raise ValueError(name + ' is outside permitted bounds')
    return float(value)


def _vector(value, count, name, positive=False):
    if not isinstance(value, list) or len(value) != count:
        raise ValueError('{} requires {} entries'.format(name, count))
    result = [_finite(item, name) for item in value]
    if positive and any(item <= 0 for item in result):
        raise ValueError(name + ' entries must be positive')
    return result


def _read_json(path):
    with Path(path).open(encoding='utf-8-sig') as source:
        contents = source.read(1048577)
    if len(contents.encode('utf-8')) > 1048576:
        raise ValueError('ACT JSON metadata exceeds 1 MiB')
    def invalid(value):
        raise ValueError('Nonfinite JSON metadata: ' + value)
    result = json.loads(contents, parse_constant=invalid)
    if not isinstance(result, dict):
        raise ValueError('ACT JSON metadata must be an object')
    return result


class ActInferenceError(RuntimeError):
    def __init__(self, message, details=None, actual_execution_ms=None):
        super().__init__(message)
        self.details = details or {}
        self.actual_execution_ms = actual_execution_ms


class _TorchActRuntime:
    """Thin optional numerical runtime; constructing the executor imports none of it."""

    def initialize(self, config, stats, checkpoint):
        before = time.perf_counter_ns()
        self.config = config
        self.torch = importlib.import_module('torch')
        torchvision = importlib.import_module('torchvision')
        torch = self.torch
        if config['device'] == 'cuda':
            if not torch.cuda.is_available():
                raise RuntimeError('ACT device=cuda requires available CUDA; no CPU fallback')
            if config['gpu_id'] >= torch.cuda.device_count():
                raise ValueError('ACT gpu_id is outside available CUDA devices')
            self.device = torch.device('cuda', config['gpu_id'])
            torch.cuda.set_device(self.device)
            device_name = torch.cuda.get_device_name(self.device)
        else:
            self.device = torch.device('cpu')
            device_name = 'CPU'
        torch.manual_seed(config['seed'])
        from .act_runtime import build_model
        self.model = build_model(config).to(device=self.device, dtype=torch.float32).eval()
        if checkpoint is not None:
            # ACTPolicy.serialize() prefixes DETRVAE keys with model.; remove
            # that wrapper without executing the source policy or its imports.
            weights = torch.load(checkpoint, map_location='cpu', weights_only=True)
            if isinstance(weights, dict) and 'state_dict' in weights:
                weights = weights['state_dict']
            if (not isinstance(weights, dict) or not weights
                    or any(not isinstance(key, str) or not torch.is_tensor(value)
                           for key, value in weights.items())):
                raise ValueError('ACT checkpoint must contain only tensor state-dict entries')
            if all(key.startswith('model.') for key in weights):
                weights = {key[len('model.'):]: value for key, value in weights.items()}
            self.model.load_state_dict(weights, strict=True)
        self.q_mean = torch.tensor(stats['qpos_mean'], device=self.device, dtype=torch.float32)
        self.q_std = torch.tensor(stats['qpos_std'], device=self.device, dtype=torch.float32)
        self.a_mean = torch.tensor(stats['action_mean'], dtype=torch.float32)
        self.a_std = torch.tensor(stats['action_std'], dtype=torch.float32)
        self.image_mean = torch.tensor([0.485, 0.456, 0.406], device=self.device,
                                       dtype=torch.float32).view(1, 1, 3, 1, 1)
        self.image_std = torch.tensor([0.229, 0.224, 0.225], device=self.device,
                                      dtype=torch.float32).view(1, 1, 3, 1, 1)
        self.synchronize()
        warmup_start = time.perf_counter_ns()
        if config['warmup_iterations']:
            with self.inference_context():
                inputs = self.prepare([0.0] * config['state_dim'], config['seed'])
                for _ in range(config['warmup_iterations']):
                    self.forward(inputs)
            self.synchronize()
        warmup_ms = (time.perf_counter_ns() - warmup_start) / 1e6
        return {'torch_version': str(torch.__version__), 'torchvision_version': str(torchvision.__version__),
                'device_name': device_name, 'parameter_count': sum(item.numel() for item in self.model.parameters()),
                'initialization_ms': (time.perf_counter_ns() - before) / 1e6, 'warmup_ms': warmup_ms}

    def prepare(self, qpos, seed):
        torch, config = self.torch, self.config
        generator = torch.Generator(device='cpu')
        generator.manual_seed(seed)
        # Synthetic pixels are generated and transferred inside each measured
        # query, not mistaken for camera observations or target trajectories.
        pixels = torch.randint(0, 256, (1, len(config['camera_names']), 3,
                                       config['image_height'], config['image_width']),
                               dtype=torch.uint8, generator=generator)
        image = pixels.to(device=self.device, dtype=torch.float32) / 255.0
        image = (image - self.image_mean) / self.image_std
        q_tensor = torch.tensor(qpos, device=self.device, dtype=torch.float32).unsqueeze(0)
        return (q_tensor - self.q_mean) / self.q_std, image

    def forward(self, inputs):
        qpos, image = inputs
        return self.model(qpos, image, None)[0]

    def to_actions(self, output):
        expected = (1, self.config['num_queries'], self.config['action_dim'])
        if tuple(output.shape) != expected:
            raise ValueError('ACT returned unexpected chunk shape: ' + str(tuple(output.shape)))
        actions = output.detach().cpu() * self.a_std + self.a_mean
        if not bool(self.torch.isfinite(actions).all().item()):
            raise ValueError('ACT returned nonfinite actions')
        return actions.squeeze(0).tolist()

    def synchronize(self):
        if self.config['device'] == 'cuda':
            self.torch.cuda.synchronize(self.device)

    def inference_context(self):
        return self.torch.inference_mode()

    def close(self):
        self.model = None


class ActInferenceExecutor:
    backend = 'act_inference'
    accepted_workload_types = ('act_inference',)
    DEFAULTS = {
        'mode': 'checkpoint', 'device': 'cuda', 'gpu_id': 0, 'dtype': 'float32',
        'state_dim': 50, 'action_dim': 51, 'num_queries': 100,
        'hidden_dim': 512, 'dim_feedforward': 3200, 'enc_layers': 5,
        'dec_layers': 8, 'nheads': 8, 'latent_dim': 32, 'backbone': 'resnet18',
        'camera_names': ['head_camera'], 'image_height': 480, 'image_width': 640,
        'warmup_iterations': 2, 'seed': 0,
        'checkpoint_path': '', 'normalization_json': '', 'policy_config_json': '',
    }

    def __init__(self, config=None):
        if config is None:
            config = {}
        if not isinstance(config, dict):
            raise ValueError('ACT config must be an object')
        if 'act_inference' in config:
            config = config['act_inference']
        if not isinstance(config, dict) or set(config) - set(self.DEFAULTS):
            raise ValueError('ACT config contains unsupported settings')
        self.config = deepcopy(self.DEFAULTS)
        self.config.update(deepcopy(config))
        self._validate_config(self.config)
        self._runtime = None
        self._metadata = {}
        self._ready = False
        self.last_action_chunk = None

    @staticmethod
    def _validate_config(config):
        if config['mode'] not in ('checkpoint', 'architecture_only'):
            raise ValueError('ACT mode must be checkpoint or explicit architecture_only')
        if config['device'] not in ('cuda', 'cpu'):
            raise ValueError('ACT device must be cuda or cpu')
        if (any(type(config[key]) is not int for key in ('state_dim', 'action_dim', 'latent_dim'))
                or config['dtype'] != 'float32' or config['backbone'] != 'resnet18'
                or config['state_dim'] != 50 or config['action_dim'] != 51 or config['latent_dim'] != 32):
            raise ValueError('This source ACT profile requires float32/resnet18/state50/action51/latent32')
        limits = {'gpu_id': (0, 255), 'num_queries': (1, 400), 'hidden_dim': (32, 1024),
                  'dim_feedforward': (32, 8192), 'enc_layers': (1, 24), 'dec_layers': (1, 24),
                  'nheads': (1, 32), 'image_height': (32, 1024), 'image_width': (32, 1024),
                  'warmup_iterations': (0, 100), 'seed': (0, 2147483647)}
        for name, (low, high) in limits.items():
            if type(config[name]) is not int or not low <= config[name] <= high:
                raise ValueError('{} must be an integer in {}..{}'.format(name, low, high))
        if config['hidden_dim'] % config['nheads'] or config['hidden_dim'] % 4:
            raise ValueError('ACT hidden_dim must be divisible by nheads and by four')
        names = config['camera_names']
        if (not isinstance(names, list) or not 1 <= len(names) <= 4
                or any(not isinstance(name, str) or not 1 <= len(name) <= 160 for name in names)
                or len(set(names)) != len(names)):
            raise ValueError('ACT camera_names must contain 1..4 unique bounded names')
        for key in ('checkpoint_path', 'normalization_json', 'policy_config_json'):
            if not isinstance(config[key], str):
                raise ValueError(key + ' must be a filename string')

    def validate_workload(self, workload):
        if not isinstance(workload, dict) or workload.get('type') != 'act_inference':
            raise ValueError('ACT requires workload.type=act_inference')
        if set(workload) - {'type', 'qpos', 'input_mode', 'seed'}:
            raise ValueError('ACT workload contains unsupported fields')
        if workload.get('input_mode', 'synthetic') != 'synthetic':
            raise ValueError('This ACT experiment currently supports input_mode=synthetic only')
        qpos = _vector(workload.get('qpos'), 50, 'qpos')
        if any(abs(value) > 10000 for value in qpos):
            raise ValueError('ACT qpos exceeds transport bounds')
        seed = workload.get('seed', self.config['seed'])
        if type(seed) is not int or not 0 <= seed <= 2147483647:
            raise ValueError('ACT request seed must be an integer in 0..2147483647')
        return {'type': 'act_inference', 'qpos': qpos, 'input_mode': 'synthetic', 'seed': seed}

    @staticmethod
    def _load_runtime():
        return _TorchActRuntime()

    @property
    def metadata(self):
        return deepcopy(self._metadata)

    def _checkpoint_metadata(self):
        missing = [name for name in ('checkpoint_path', 'normalization_json', 'policy_config_json')
                   if not self.config[name] or not Path(self.config[name]).is_file()]
        if missing:
            raise RuntimeError('ACT checkpoint mode requires trained tensor weights and safe JSON exports; missing: '
                               + ', '.join(missing) + '. Supplied ckpt/ has README only; no pickle metadata is read.')
        for name in ('normalization_json', 'policy_config_json'):
            if Path(self.config[name]).suffix.lower() != '.json':
                raise ValueError(name + ' must be a safe JSON export, not pickle metadata')
        policy = _read_json(self.config['policy_config_json'])
        architecture = policy.get('policy_config', policy)
        if not isinstance(architecture, dict):
            raise ValueError('policy_config_json must contain a policy_config object')
        if architecture.get('vq', False) or architecture.get('no_encoder', False):
            raise ValueError('This isolated ACT profile supports non-VQ with CVAE encoder only')
        for name in ('num_queries', 'hidden_dim', 'dim_feedforward', 'enc_layers',
                     'dec_layers', 'nheads', 'camera_names', 'action_dim'):
            if name not in architecture:
                raise ValueError('policy_config_json is missing architecture field: ' + name)
            self.config[name] = deepcopy(architecture[name])
        self._validate_config(self.config)
        raw = _read_json(self.config['normalization_json'])
        return {'qpos_mean': _vector(raw.get('qpos_mean'), 50, 'qpos_mean'),
                'qpos_std': _vector(raw.get('qpos_std'), 50, 'qpos_std', positive=True),
                'action_mean': _vector(raw.get('action_mean'), 51, 'action_mean'),
                'action_std': _vector(raw.get('action_std'), 51, 'action_std', positive=True)}

    def initialize(self):
        if self._ready:
            raise RuntimeError('ACT executor is already initialized')
        if self.config['mode'] == 'checkpoint':
            stats = self._checkpoint_metadata()
            checkpoint = self.config['checkpoint_path']
        else:
            stats = {'qpos_mean': [0.0] * 50, 'qpos_std': [1.0] * 50,
                     'action_mean': [0.0] * 51, 'action_std': [1.0] * 51}
            checkpoint = None
        self._runtime = self._load_runtime()
        try:
            self._metadata = self._runtime.initialize(self.config, stats, checkpoint)
        except ImportError as error:
            raise RuntimeError('ACT inference requires compatible PyTorch and torchvision for the selected device; '
                               'no dependency installation or CPU fallback is performed') from error
        self._ready = True

    def execute(self, request):
        if not self._ready or self._runtime is None:
            raise RuntimeError('ACT executor is not initialized')
        work = self.validate_workload(request.get('workload'))
        self.last_action_chunk = None
        runtime = self._runtime
        started = None
        summary = {'mode': self.config['mode'], 'input_mode': work['input_mode'],
                   'device': self.config['device'], 'dtype': self.config['dtype'],
                   'source_architecture': 'ETRI_ACT_DETRVAE_ResNet18',
                   'random_weights': self.config['mode'] == 'architecture_only',
                   'trained_weights_loaded': self.config['mode'] == 'checkpoint',
                   'chunk_size': self.config['num_queries'], 'action_dim': 51,
                   'state_dim': 50, 'full_goal_trajectory': False,
                   'robot_commands_published': False,
                   'timing_scope': 'input_preparation_synchronized_forward_and_full_chunk_CPU_JSON_ready',
                   **deepcopy(self._metadata)}
        try:
            runtime.synchronize()
            started = time.perf_counter_ns()
            with runtime.inference_context():
                inputs = runtime.prepare(work['qpos'], work['seed'])
                runtime.synchronize()
                prepared = time.perf_counter_ns()
                output = runtime.forward(inputs)
                runtime.synchronize()
                forwarded = time.perf_counter_ns()
                actions = runtime.to_actions(output)
                if (not isinstance(actions, list) or len(actions) != self.config['num_queries']
                        or any(not isinstance(row, list) or len(row) != 51 for row in actions)):
                    raise ValueError('ACT runtime returned an incomplete action chunk')
                for row in actions:
                    for value in row:
                        _finite(value, 'ACT output')
                full = {'actions': actions, 'output_kind': 'ACT_action_chunk',
                        'chunk_size': len(actions), 'action_dim': 51, 'qpos': list(work['qpos']),
                        'mode': self.config['mode'], 'input_mode': work['input_mode'],
                        'seed': work['seed'], 'trained_weights_loaded': summary['trained_weights_loaded'],
                        'full_goal_trajectory': False, 'robot_commands_published': False,
                        'value_semantics': ('untrained_model_coordinates' if summary['random_weights']
                                            else 'denormalized_source_action_coordinates'),
                        'source_action_mapping': {'arms': [3, 17], 'hands': [17, 49], 'discarded_dummy': [49, 51]}}
                json.dumps(full, allow_nan=False, separators=(',', ':'))
                runtime.synchronize()
                completed = time.perf_counter_ns()
            total_ms = (completed - started) / 1e6
            summary.update(success=True, actual_execution_ms=total_ms,
                           preprocessing_ms=(prepared - started) / 1e6,
                           forward_ms=(forwarded - prepared) / 1e6,
                           output_ms=(completed - forwarded) / 1e6)
            self.last_action_chunk = full
            return ExecutionResult(total_ms, 0.0, {'act_inference': summary})
        except Exception as error:
            summary.update(success=False, error=str(error))
            try:
                runtime.synchronize()
            except Exception as sync_error:
                elapsed = None if started is None else (time.perf_counter_ns() - started) / 1e6
                unavailable = ExecutorUnavailableError('ACT CUDA completion unconfirmed; restart required: ' + str(sync_error))
                unavailable.details = {'act_inference': summary}
                unavailable.actual_execution_ms = elapsed
                self._ready = False
                raise unavailable from error
            elapsed = None if started is None else (time.perf_counter_ns() - started) / 1e6
            summary['actual_execution_ms'] = elapsed
            raise ActInferenceError(str(error), {'act_inference': summary}, elapsed) from error

    def close(self):
        if self._runtime is not None:
            self._runtime.close()
        self._runtime = None
        self._ready = False
