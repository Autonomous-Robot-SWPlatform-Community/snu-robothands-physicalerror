"""Optional ACT boundary tests using an injected numerical runtime, without torch."""

from contextlib import nullcontext
import copy
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from resource_admission_gate.act_executor import ActInferenceError, ActInferenceExecutor
from resource_admission_gate.executors import ExecutorUnavailableError


def request(**work):
    return {'workload': {'type': 'act_inference', 'qpos': [0.0] * 50,
                         'input_mode': 'synthetic', 'seed': 4, **work}}


class FakeRuntime:
    def __init__(self):
        self.calls = []
        self.fail_forward = False
        self.fail_drain = False
        self.launched = False
        self.invalid_output = False

    def initialize(self, config, stats, checkpoint):
        self.config = copy.deepcopy(config)
        self.stats = copy.deepcopy(stats)
        self.checkpoint = checkpoint
        self.calls.append('initialize')
        return {'parameter_count': 123, 'device_name': 'test numerical runtime',
                'initialization_ms': 2.0, 'warmup_ms': 1.0}

    def synchronize(self):
        self.calls.append('synchronize')
        if self.launched and self.fail_drain:
            raise RuntimeError('completion unknown')

    def inference_context(self):
        return nullcontext()

    def prepare(self, qpos, seed):
        self.calls.append('prepare')
        self.inputs = (qpos, seed)
        return self.inputs

    def forward(self, inputs):
        self.calls.append('forward')
        self.launched = True
        if self.fail_forward:
            raise RuntimeError('inference failure')
        return object()

    def to_actions(self, _):
        self.calls.append('to_actions')
        value = math.nan if self.invalid_output else 0.25
        return [[value] * 51 for _ in range(self.config['num_queries'])]

    def close(self):
        self.calls.append('close')


class ActExecutorTests(unittest.TestCase):
    def make_executor(self, **settings):
        runtime = FakeRuntime()
        executor = ActInferenceExecutor({'mode': 'architecture_only', **settings})
        with patch.object(executor, '_load_runtime', return_value=runtime):
            executor.initialize()
        self.addCleanup(executor.close)
        return executor, runtime

    def checkpoint_files(self, directory):
        directory = Path(directory)
        weights = directory / 'weights.ckpt'
        # This is never deserialized: the test runtime merely records its path.
        weights.write_bytes(b'test placeholder')
        stats = directory / 'normalization.json'
        stats.write_text(json.dumps({'qpos_mean': [0.0] * 50, 'qpos_std': [1.0] * 50,
                                     'action_mean': [0.0] * 51, 'action_std': [1.0] * 51}), encoding='utf-8')
        config = directory / 'policy.json'
        keys = ('num_queries', 'hidden_dim', 'dim_feedforward', 'enc_layers',
                'dec_layers', 'nheads', 'camera_names', 'action_dim')
        config.write_text(json.dumps({'policy_config': {
            key: ActInferenceExecutor.DEFAULTS[key] for key in keys}}), encoding='utf-8')
        return {'mode': 'checkpoint', 'checkpoint_path': str(weights),
                'normalization_json': str(stats), 'policy_config_json': str(config)}

    def test_construction_and_payload_validation_need_no_optional_dependencies(self):
        with patch('resource_admission_gate.act_executor.importlib.import_module',
                   side_effect=AssertionError('no import before initialize')):
            executor = ActInferenceExecutor()
            work = executor.validate_workload(request()['workload'])
        self.assertEqual(len(work['qpos']), 50)
        self.assertEqual(work['input_mode'], 'synthetic')

    def test_checkpoint_is_default_and_missing_assets_fail_before_runtime_import(self):
        executor = ActInferenceExecutor()
        self.assertEqual(executor.config['mode'], 'checkpoint')
        with patch.object(executor, '_load_runtime', side_effect=AssertionError('must fail first')):
            with self.assertRaisesRegex(RuntimeError, 'checkpoint_path.*normalization_json.*policy_config_json'):
                executor.initialize()

    def test_architecture_mode_returns_entire_chunk_and_explicit_random_weight_metadata(self):
        executor, runtime = self.make_executor(device='cpu')
        result = executor.execute(request())
        summary = result.details['act_inference']
        self.assertTrue(summary['random_weights'])
        self.assertFalse(summary['trained_weights_loaded'])
        self.assertFalse(summary['full_goal_trajectory'])
        self.assertFalse(summary['robot_commands_published'])
        self.assertEqual(summary['device'], 'cpu')
        self.assertIsNone(runtime.checkpoint)
        self.assertEqual(runtime.stats['qpos_std'], [1.0] * 50)
        self.assertEqual(len(executor.last_action_chunk['actions']), 100)
        self.assertEqual(len(executor.last_action_chunk['actions'][0]), 51)
        self.assertEqual(runtime.calls.count('forward'), 1)
        self.assertEqual(result.preparation_ms, 0.0)

    def test_total_timer_includes_preparation_forward_and_full_output(self):
        executor, runtime = self.make_executor()
        with patch('resource_admission_gate.act_executor.time.perf_counter_ns',
                   side_effect=[1_000_000, 3_000_000, 7_000_000, 10_000_000]):
            result = executor.execute(request())
        summary = result.details['act_inference']
        self.assertEqual(result.actual_execution_ms, 9.0)
        self.assertEqual(summary['preprocessing_ms'], 2.0)
        self.assertEqual(summary['forward_ms'], 4.0)
        self.assertEqual(summary['output_ms'], 3.0)
        self.assertEqual(runtime.calls[1:], ['synchronize', 'prepare', 'synchronize',
                                           'forward', 'synchronize', 'to_actions', 'synchronize'])

    def test_failed_forward_confirms_completion_and_has_measured_failure(self):
        executor, runtime = self.make_executor()
        runtime.fail_forward = True
        with self.assertRaises(ActInferenceError) as result:
            executor.execute(request())
        self.assertIsNotNone(result.exception.actual_execution_ms)
        self.assertFalse(result.exception.details['act_inference']['success'])
        self.assertEqual(runtime.calls[-1], 'synchronize')
        self.assertIsNone(executor.last_action_chunk)

    def test_failed_query_duration_includes_confirming_pending_work_completion(self):
        executor, runtime = self.make_executor()
        runtime.fail_forward = True
        ticks = iter([1_000_000, 3_000_000, 5_000_000])
        observed = {'completion_confirmed': False}
        original_sync = runtime.synchronize
        def synchronize():
            original_sync()
            if runtime.launched:
                observed['completion_confirmed'] = True
        def clock():
            if runtime.launched:
                self.assertTrue(observed['completion_confirmed'])
            return next(ticks)
        with patch.object(runtime, 'synchronize', side_effect=synchronize), patch(
                'resource_admission_gate.act_executor.time.perf_counter_ns', side_effect=clock):
            with self.assertRaises(ActInferenceError) as result:
                executor.execute(request())
        self.assertEqual(result.exception.actual_execution_ms, 4.0)
        self.assertEqual(result.exception.details['act_inference']['actual_execution_ms'], 4.0)

    def test_unconfirmed_cuda_completion_marks_executor_unavailable(self):
        executor, runtime = self.make_executor()
        runtime.fail_forward = runtime.fail_drain = True
        with self.assertRaises(ExecutorUnavailableError):
            executor.execute(request())
        with self.assertRaisesRegex(RuntimeError, 'not initialized'):
            executor.execute(request())

    def test_invalid_outputs_are_failures_not_successful_chunks(self):
        executor, runtime = self.make_executor()
        runtime.invalid_output = True
        with self.assertRaises(ActInferenceError):
            executor.execute(request())
        self.assertIsNone(executor.last_action_chunk)

    def test_checkpoint_metadata_uses_json_and_never_unpickles(self):
        with tempfile.TemporaryDirectory() as directory:
            config = self.checkpoint_files(directory)
            executor = ActInferenceExecutor(config)
            runtime = FakeRuntime()
            with patch.object(executor, '_load_runtime', return_value=runtime):
                executor.initialize()
            self.addCleanup(executor.close)
            result = executor.execute(request())
            self.assertEqual(runtime.checkpoint, config['checkpoint_path'])
            self.assertTrue(result.details['act_inference']['trained_weights_loaded'])
            self.assertFalse(result.details['act_inference']['random_weights'])
            bad = dict(config, normalization_json=str(Path(directory) / 'stats.pkl'))
            Path(bad['normalization_json']).write_bytes(b'not parsed')
            with self.assertRaisesRegex(ValueError, 'safe JSON'):
                ActInferenceExecutor(bad).initialize()

    def test_invalid_normalization_fails_before_runtime(self):
        with tempfile.TemporaryDirectory() as directory:
            config = self.checkpoint_files(directory)
            raw = json.loads(Path(config['normalization_json']).read_text(encoding='utf-8'))
            raw['qpos_std'][0] = 0.0
            Path(config['normalization_json']).write_text(json.dumps(raw), encoding='utf-8')
            executor = ActInferenceExecutor(config)
            with patch.object(executor, '_load_runtime', side_effect=AssertionError('must fail first')):
                with self.assertRaises(ValueError):
                    executor.initialize()

    def test_config_and_request_dimensions_are_bounded(self):
        for config in ({'mode': 'random'}, {'device': 'auto'}, {'dtype': 'float16'},
                       {'state_dim': 49}, {'hidden_dim': 63}, {'enc_layers': 25},
                       {'warmup_iterations': 101}, {'camera_names': ['a'] * 5}):
            with self.subTest(config=config):
                with self.assertRaises(ValueError):
                    ActInferenceExecutor(config)
        executor = ActInferenceExecutor()
        for invalid in ({'qpos': [0.0] * 49}, {'qpos': [math.nan] * 50},
                        {'input_mode': 'camera'}, {'seed': True}, {'unknown': 1}):
            with self.subTest(workload=invalid):
                with self.assertRaises(ValueError):
                    executor.validate_workload(request(**invalid)['workload'])


if __name__ == '__main__':
    unittest.main()
