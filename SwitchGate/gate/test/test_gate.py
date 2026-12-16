import importlib
from contextlib import nullcontext
import sys
import threading
import time
import unittest

from resource_admission_gate.core import AdmissionGate, GateConfig
from resource_admission_gate.executors import (
    ExecutionResult, ExecutorUnavailableError, MockExecutor, TorchCudaExecutor)


class FakeClock:
    def __init__(self):
        self.wall = 1_000_000_000_000
        self.mono = 0

    def unix_ns(self):
        return self.wall

    def monotonic_ns(self):
        return self.mono

    def advance(self, ms):
        self.wall += int(ms * 1e6)
        self.mono += int(ms * 1e6)


def request(job_id='n1', kind='normal', session='s1'):
    return {'schema_version': 1, 'job_id': job_id, 'kind': kind,
            'producer_id': 'test', 'session_id': session,
            'submitted_at_unix_ns': 1_000_000_000_000,
            'target_duration_ms': 50.0, 'expected_duration_ms': 50.0,
            'workload': {'matrix_size': 16, 'iterations': 2, 'warmup_iterations': 0}}


class RecordingExecutor:
    backend = 'mock'

    def __init__(self):
        self.jobs = []

    def initialize(self):
        pass

    def execute(self, req):
        self.jobs.append(req['job_id'])
        return ExecutionResult(2.0, 1.0)

    def close(self):
        pass


class GateTests(unittest.TestCase):
    def make_gate(self, **kwargs):
        self.clock = FakeClock()
        self.executor = RecordingExecutor()
        gate = AdmissionGate(self.executor, GateConfig(**kwargs), self.clock, autostart=False)
        self.addCleanup(gate.shutdown)
        return gate

    def approve(self, gate, job_id='n1', allow=True, ttl=100.0):
        return gate.decide({'schema_version': 1, 'job_id': job_id, 'allow': allow,
                            'generated_at_unix_ns': self.clock.unix_ns(), 'valid_for_ms': ttl})

    def test_external_holds_then_allows_and_records_execution(self):
        gate = self.make_gate()
        self.assertTrue(gate.submit(request()))
        self.assertFalse(gate.dispatch_once())
        self.assertEqual(gate.snapshot()['normal_queue'][0]['admission'], 'held')
        self.approve(gate)
        self.clock.advance(30)
        self.assertTrue(gate.dispatch_once())
        complete = [event for event in gate.drain_events() if event['event_type'] == 'completed'][0]
        self.assertEqual(complete['queue_wait_ms'], 30.0)
        self.assertEqual(complete['actual_execution_ms'], 2.0)
        self.assertEqual(complete['preparation_ms'], 1.0)
        self.assertEqual(gate.snapshot()['last_completion']['job_id'], 'n1')

    def test_hold_expiry_and_future_approval(self):
        gate = self.make_gate()
        gate.submit(request())
        self.approve(gate, allow=False)
        self.assertFalse(gate.dispatch_once())
        self.clock.advance(1)
        self.approve(gate, ttl=10)
        self.clock.advance(10)
        self.assertFalse(gate.dispatch_once())
        with self.assertRaises(ValueError):
            gate.decide({'schema_version': 1, 'job_id': 'n1', 'allow': True,
                         'generated_at_unix_ns': self.clock.unix_ns() + 1_000_000_000,
                         'valid_for_ms': 100.0})

    def test_monotonic_expiry_cannot_be_extended_by_wall_rollback(self):
        gate = self.make_gate()
        gate.submit(request())
        self.approve(gate, ttl=10)
        self.clock.advance(11)
        self.clock.wall -= 5_000_000
        self.assertFalse(gate.dispatch_once())

    def test_stale_decision_does_not_replace_newer_hold(self):
        gate = self.make_gate()
        old_wall = self.clock.wall
        self.clock.advance(1)
        self.approve(gate, allow=False)
        self.assertFalse(gate.decide({'schema_version': 1, 'job_id': 'n1', 'allow': True,
                                    'generated_at_unix_ns': old_wall, 'valid_for_ms': 100.0}))
        gate.submit(request())
        self.assertFalse(gate.dispatch_once())

    def test_limit_duplicate_cancel_and_session_tombstone(self):
        gate = self.make_gate(normal_queue_limit=1)
        self.assertTrue(gate.submit(request()))
        self.assertFalse(gate.submit(request()))
        self.assertFalse(gate.submit(request('n2')))
        self.assertEqual(gate.cancel({'schema_version': 1, 'job_ids': ['n1']}), ['n1'])
        self.assertFalse(gate.submit(request()))
        self.assertTrue(gate.submit(request('n2')))
        gate.cancel({'schema_version': 1, 'producer_id': 'test', 'session_id': 's1'})
        self.assertFalse(gate.submit(request('late')))
        self.assertTrue(gate.submit(request('next-session', session='s2')))

    def test_duplicate_event_does_not_terminate_original_job(self):
        gate = self.make_gate(decision_mode='bypass')
        gate.submit(request())
        self.assertFalse(gate.submit(request()))
        events = gate.drain_events()
        self.assertEqual(events[-1]['event_type'], 'duplicate')
        self.assertEqual(len(gate.snapshot()['normal_queue']), 1)
        self.assertTrue(gate.dispatch_once())
        self.assertEqual(gate.snapshot()['last_completion']['job_id'], 'n1')
        self.assertEqual(self.executor.jobs, ['n1'])

    def test_backup_latches_and_waiting_allowed_normal_does_not_bypass(self):
        gate = self.make_gate(decision_mode='bypass')
        gate.submit(request())
        gate.submit(request('backup', kind='backup'))
        self.assertTrue(gate.dispatch_once())
        self.assertEqual(self.executor.jobs, ['backup'])
        self.assertFalse(gate.dispatch_once())
        self.assertEqual(gate.snapshot()['mode'], 'backup_latched')
        self.assertTrue(gate.resume_normal())
        self.assertTrue(gate.dispatch_once())

    def test_invalid_inputs_do_not_allocate_queue(self):
        gate = self.make_gate()
        invalid = request()
        invalid['workload']['iterations'] = 10**9
        with self.assertRaises(ValueError):
            gate.submit(invalid)
        invalid = request()
        invalid['expected_duration_ms'] = float('nan')
        with self.assertRaises(ValueError):
            gate.submit(invalid)
        self.assertEqual(gate.snapshot()['normal_queue'], [])

    def test_event_buffer_and_dedup_history_are_bounded(self):
        gate = self.make_gate(decision_mode='bypass', event_queue_limit=2, history_limit=2)
        for i in range(5):
            gate.submit(request(str(i)))
            gate.dispatch_once()
        self.assertEqual(len(gate.drain_events()), 2)
        self.assertGreater(gate.snapshot()['events_dropped'], 0)
        self.assertEqual(len(gate._history), 2)

    def test_executor_failure_releases_running_job(self):
        gate = self.make_gate(decision_mode='bypass')
        def fail(_):
            raise RuntimeError('synthetic failure')
        self.executor.execute = fail
        gate.submit(request())
        self.assertTrue(gate.dispatch_once())
        state = gate.snapshot()
        self.assertIsNone(state['running'])
        self.assertIsNone(state['last_completion'])
        self.assertIn('synthetic failure', state['last_failure']['error'])

    def test_unconfirmed_gpu_completion_disables_further_dispatch(self):
        gate = self.make_gate(decision_mode='bypass')
        def fail(_):
            raise ExecutorUnavailableError('GPU completion unconfirmed')
        self.executor.execute = fail
        gate.submit(request())
        gate.submit(request('next'))
        self.assertTrue(gate.dispatch_once())
        self.assertFalse(gate.snapshot()['executor_ready'])
        self.assertFalse(gate.dispatch_once())
        self.assertTrue(gate.snapshot()['last_failure']['executor_unavailable'])

    def test_calibration_also_requires_approval(self):
        gate = self.make_gate()
        gate.submit(request(kind='calibration'))
        self.assertFalse(gate.dispatch_once())
        self.approve(gate)
        self.assertTrue(gate.dispatch_once())

    def test_held_head_does_not_block_another_allowed_job(self):
        gate = self.make_gate()
        gate.submit(request('held'))
        gate.submit(request('allowed'))
        self.approve(gate, 'allowed')
        self.assertTrue(gate.dispatch_once())
        self.assertEqual(self.executor.jobs, ['allowed'])
        self.assertEqual(gate.snapshot()['normal_queue'][0]['job_id'], 'held')

    def test_backup_limit_and_cancellation_do_not_clear_latch(self):
        gate = self.make_gate(backup_queue_limit=1)
        self.assertTrue(gate.submit(request('backup1', 'backup')))
        self.assertFalse(gate.submit(request('backup2', 'backup')))
        gate.cancel({'schema_version': 1, 'job_ids': ['backup1']})
        self.assertEqual(gate.snapshot()['backup_queue'], [])
        self.assertEqual(gate.snapshot()['mode'], 'backup_latched')

    def test_malformed_version_and_huge_numeric_input_rejected(self):
        gate = self.make_gate()
        req = request()
        req['schema_version'] = True
        with self.assertRaises(ValueError):
            gate.submit(req)
        req = request()
        req['target_duration_ms'] = 10**1000
        with self.assertRaises(ValueError):
            gate.submit(req)

    def test_node_import_does_not_import_ros_or_torch(self):
        before = set(sys.modules)
        importlib.import_module('resource_admission_gate.node')
        added = set(sys.modules) - before
        self.assertFalse(any(name.startswith(('torch', 'rclpy')) for name in added))

    def test_mock_reports_execution_separate_from_warmup(self):
        executor = MockExecutor(iteration_ms=2)
        req = request()
        req['workload']['warmup_iterations'] = 2
        result = executor.execute(req)
        self.assertGreaterEqual(result.actual_execution_ms, 3.0)
        self.assertGreaterEqual(result.preparation_ms, 3.0)


class ThreadedGateTests(unittest.TestCase):
    def test_callbacks_unblocked_and_backup_runs_after_whole_running_job(self):
        entered = threading.Event()
        release = threading.Event()
        class BlockingExecutor(RecordingExecutor):
            def execute(self, req):
                self.jobs.append(req['job_id'])
                if req['job_id'] == 'running':
                    entered.set()
                    if not release.wait(timeout=3):
                        raise RuntimeError('test release timeout')
                return ExecutionResult(1.0)
        executor = BlockingExecutor()
        gate = AdmissionGate(executor, GateConfig(decision_mode='bypass'))
        try:
            gate.submit(request('running'))
            self.assertTrue(entered.wait(timeout=2))
            gate.submit(request('waiting'))
            gate.submit(request('backup', kind='backup'))
            self.assertEqual(gate.snapshot()['running']['job_id'], 'running')
            gate.cancel({'schema_version': 1, 'job_ids': ['running']})
            self.assertFalse(gate.resume_normal())
            self.assertEqual(executor.jobs, ['running'])
            release.set()
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                if gate.snapshot()['last_completion'] and gate.snapshot()['last_completion']['job_id'] == 'backup':
                    break
                time.sleep(0.005)
            self.assertEqual(executor.jobs, ['running', 'backup'])
            self.assertEqual(gate.snapshot()['normal_queue'][0]['job_id'], 'waiting')
        finally:
            release.set()
            gate.shutdown()


class CudaErrorHandlingTests(unittest.TestCase):
    def executor_with_launch_error(self, fail_sync):
        class FakeCuda:
            def __init__(self):
                self.synchronizations = 0

            def device(self, _):
                return nullcontext()

            def synchronize(self, _):
                self.synchronizations += 1
                if fail_sync and self.synchronizations > 1:
                    raise RuntimeError('sync failed')

        class FakeTorch:
            def __init__(self):
                self.cuda = FakeCuda()

            def no_grad(self):
                return nullcontext()

            def mm(self, *args, **kwargs):
                raise RuntimeError('launch failed after earlier work')

        executor = TorchCudaExecutor()
        executor._torch = FakeTorch()
        executor._device = 'fake-device'
        executor._size = 16
        executor._buffers = ('a', 'b', 'out')
        return executor

    def test_failed_launch_drains_previously_submitted_work(self):
        executor = self.executor_with_launch_error(False)
        with self.assertRaisesRegex(RuntimeError, 'launch failed'):
            executor.execute(request())
        self.assertEqual(executor._torch.cuda.synchronizations, 2)

    def test_failed_drain_marks_executor_unavailable(self):
        executor = self.executor_with_launch_error(True)
        with self.assertRaises(ExecutorUnavailableError):
            executor.execute(request())


if __name__ == '__main__':
    unittest.main()
