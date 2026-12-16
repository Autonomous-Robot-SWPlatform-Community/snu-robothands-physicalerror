"""Verify that complete planning uses the existing admission/worker boundary."""

import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from resource_admission_gate.core import AdmissionGate, GateConfig
from resource_admission_gate.executors import (
    ExecutionResult, MockExecutor, PlanningFailureError, TrajectoryCpuExecutor)
from resource_admission_gate.node import load_trajectory_config, make_executor


def trajectory_request(job_id='plan', kind='normal', seed=1):
    return {
        'schema_version': 1, 'job_id': job_id, 'kind': kind,
        'producer_id': 'trajectory-test', 'session_id': 'scenario',
        'submitted_at_unix_ns': time.time_ns(),
        'workload': {'type': 'trajectory', 'planning': {
            'start_joint_positions': [0.0] * 7,
            'goal_joint_positions': [0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            'obstacles': [], 'seed': seed}},
    }


class FakePlanner:
    def __init__(self, success=True):
        self.success = success
        self.calls = []

    def plan(self, planning):
        self.calls.append(planning)
        if not self.success:
            return {'success': False, 'failure_reason': 'no_collision_free_route',
                    'planner_id': 'fixture', 'phases_ms': {'validation': 2.0}}
        return {
            'success': True, 'planner_id': 'fixture', 'robot_model_id': 'test-7dof',
            'positions': [[0.0] * 7, [0.1] + [0.0] * 6],
            'velocities': [[0.0] * 7] * 2, 'accelerations': [[0.0] * 7] * 2,
            'time_from_start_s': [0.0, 0.5], 'goal_error_m': 0.0,
            'phases_ms': {'ik': 1.0, 'search': 2.0, 'validation': 1.0},
            'counters': {'collision_checks': 3}, 'path_length_rad': 0.1,
            'trajectory_duration_s': 0.5, 'output_waypoint_count': 2,
            'resolved_goal_joint_positions': [0.1] + [0.0] * 6,
        }


class TrajectoryGateTests(unittest.TestCase):
    def make_gate(self, **config):
        self.planner = FakePlanner()
        self.executor = TrajectoryCpuExecutor(planner=self.planner)
        gate = AdmissionGate(self.executor, GateConfig(**config), autostart=False)
        self.addCleanup(gate.shutdown)
        return gate

    def test_planning_held_without_external_approval_and_payload_preserved(self):
        gate = self.make_gate()
        request = trajectory_request()
        self.assertTrue(gate.submit(request))
        request['workload']['planning']['goal_joint_positions'][0] = 9.0
        self.assertFalse(gate.dispatch_once())
        waiting = gate.snapshot()['normal_queue'][0]
        self.assertEqual(waiting['workload']['planning']['goal_joint_positions'][0], 0.1)
        self.assertEqual(waiting['admission'], 'held')
        gate.decide({'schema_version': 1, 'job_id': 'plan', 'allow': True,
                     'generated_at_unix_ns': time.time_ns(), 'valid_for_ms': 1000.0})
        self.assertTrue(gate.dispatch_once())
        self.assertEqual(self.planner.calls[0]['goal_joint_positions'][0], 0.1)
        event = gate.snapshot()['last_completion']
        self.assertEqual(event['workload']['type'], 'trajectory')
        self.assertIn('trajectory', event['details'])
        self.assertEqual(event['details']['trajectory']['output_waypoint_count'], 2)
        self.assertNotIn('positions', event['details']['trajectory'])
        self.assertEqual(len(self.executor.last_trajectory['positions']), 2)

    def test_cpu_executor_times_complete_plan_without_sleep_or_target_calibration(self):
        ticks = iter([1_000_000, 8_500_000])
        executor = TrajectoryCpuExecutor(planner=FakePlanner(), monotonic_ns=lambda: next(ticks))
        executor.initialize()
        request = trajectory_request()
        request['target_duration_ms'] = 50.0
        with patch('resource_admission_gate.executors.time.sleep', side_effect=AssertionError('no sleep')):
            result = executor.execute(request)
        self.assertEqual(result.actual_execution_ms, 7.5)
        self.assertEqual(result.preparation_ms, 0.0)
        self.assertEqual(result.details['trajectory']['goal_error_m'], 0.0)

    def test_real_cpu_trajectory_end_to_end_through_gate(self):
        executor = TrajectoryCpuExecutor(config={'shortcut_attempts': 0})
        gate = AdmissionGate(executor, GateConfig(decision_mode='bypass'), autostart=False)
        self.addCleanup(gate.shutdown)
        self.assertIsNotNone(executor.planner)
        request = trajectory_request()
        self.assertTrue(gate.submit(request))
        with patch('resource_admission_gate.executors.time.sleep', side_effect=AssertionError('no sleep')):
            self.assertTrue(gate.dispatch_once())
        event = gate.snapshot()['last_completion']
        self.assertIsNotNone(event)
        self.assertGreater(event['actual_execution_ms'], 0.0)
        trajectory = executor.last_trajectory
        self.assertEqual(trajectory['positions'][0], [0.0] * 7)
        self.assertEqual(trajectory['positions'][-1], [0.1] + [0.0] * 6)
        self.assertEqual(len(trajectory['positions']), len(trajectory['time_from_start_s']))
        summary = event['details']['trajectory']
        self.assertTrue(summary['robot_model_is_synthetic'])
        self.assertFalse(summary['self_collision_checked'])
        self.assertGreater(summary['output_waypoint_count'], 1)

    def test_unsolved_plan_is_failed_event_with_measured_compute(self):
        gate = self.make_gate(decision_mode='bypass')
        self.planner.success = False
        gate.submit(trajectory_request())
        self.assertTrue(gate.dispatch_once())
        state = gate.snapshot()
        self.assertIsNone(state['last_completion'])
        self.assertTrue(state['executor_ready'])
        failure = state['last_failure']
        self.assertIn('no_collision_free_route', failure['error'])
        self.assertGreaterEqual(failure['actual_execution_ms'], 0)
        self.assertFalse(failure['details']['trajectory']['success'])

    def test_incompatible_backends_reject_instead_of_running_other_work(self):
        gate = self.make_gate(decision_mode='bypass')
        synthetic = trajectory_request('synthetic')
        synthetic['workload'] = {'matrix_size': 16, 'iterations': 1, 'warmup_iterations': 0}
        self.assertFalse(gate.submit(synthetic))
        self.assertEqual(gate.drain_events()[-1]['reason'], 'backend_workload_mismatch')
        mock = AdmissionGate(MockExecutor(), GateConfig(decision_mode='bypass'), autostart=False)
        self.addCleanup(mock.shutdown)
        self.assertFalse(mock.submit(trajectory_request()))
        self.assertEqual(mock.drain_events()[-1]['reason'], 'backend_workload_mismatch')
        self.assertFalse(mock.dispatch_once())
        self.assertFalse(gate.dispatch_once())

    def test_backup_planning_latches_and_runs_before_pending_normal(self):
        gate = self.make_gate(decision_mode='bypass')
        gate.submit(trajectory_request('normal', seed=1))
        gate.submit(trajectory_request('backup', kind='backup', seed=2))
        self.assertTrue(gate.dispatch_once())
        self.assertEqual(self.planner.calls[0]['seed'], 2)
        self.assertEqual(gate.snapshot()['mode'], 'backup_latched')
        self.assertFalse(gate.dispatch_once())
        self.assertTrue(gate.resume_normal())
        self.assertTrue(gate.dispatch_once())
        self.assertEqual(self.planner.calls[1]['seed'], 1)

    def test_invalid_or_excess_planning_payload_never_queues(self):
        gate = self.make_gate()
        invalid = trajectory_request()
        invalid['workload']['planning']['start_joint_positions'] = [0.0] * 100
        with self.assertRaises(ValueError):
            gate.submit(invalid)
        invalid = trajectory_request()
        invalid['workload']['planning']['obstacles'] = [
            {'center_m': [0.0, 0.0, 0.0], 'radius_m': 0.1}] * 10000
        with self.assertRaises(ValueError):
            gate.submit(invalid)
        self.assertEqual(gate.snapshot()['normal_queue'], [])

    def test_legacy_execution_result_positional_arguments_preserved(self):
        result = ExecutionResult(2.0, 1.0)
        self.assertIsNone(result.details)

    def test_startup_json_profile_and_executor_selection_need_no_ros(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'profile.json'
            path.write_text(json.dumps({'trajectory_cpu': {'rrt_max_iterations': 10}}), encoding='utf-8')
            self.assertEqual(load_trajectory_config(str(path))['trajectory_cpu']['rrt_max_iterations'], 10)
            executor = make_executor('trajectory_cpu', trajectory_config_file=str(path))
            self.assertEqual(executor.backend, 'trajectory_cpu')
            self.assertEqual(executor.config['trajectory_cpu']['rrt_max_iterations'], 10)
            path.write_text('{"invalid": NaN}', encoding='utf-8')
            with self.assertRaises(ValueError):
                load_trajectory_config(str(path))
        with self.assertRaises(ValueError):
            make_executor('unknown')


if __name__ == '__main__':
    unittest.main()
