"""Actual ETRI profiles plus fake-runtime adapter checks; no GPU claims."""

import copy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from resource_admission_gate.curobo_executor import CuroboExecutor, CuroboPlanningError
from resource_admission_gate.node import load_trajectory_config
from test_curobo_executor import FakeEnvironment


PROFILE_DIRECTORY = Path(__file__).resolve().parents[1] / 'config' / 'etri'


class DynamicFakeEnvironment(FakeEnvironment):
    """Model cuRobo's physical joint names and return nonuniform joint rows."""

    def __init__(self, names, returned_names=None):
        super().__init__()
        self.names = list(names)
        self.returned_names = list(returned_names or names)
        self.bad_row_dimensions = False

    def runtime(self):
        runtime = super().runtime()
        base_motion_gen = runtime['MotionGen']
        environment = self

        class MotionGen(base_motion_gen):
            def __init__(self, config):
                super().__init__(config)
                self.dof = len(environment.returned_names)
                self.kinematics = SimpleNamespace(joint_names=list(environment.returned_names))
                self.last_start = None

            def plan_single_js(self, start, goal, plan_config):
                self.last_start = start
                result = super().plan_single_js(start, goal, plan_config)

                def interpolated():
                    environment.step('get_interpolated_plan', 2)
                    first = copy.deepcopy(start.position.data[0])
                    last = copy.deepcopy(goal.position.data[0])
                    middle = [(a+b)/2 for a, b in zip(first, last)]
                    rows = [first, middle, last]
                    derivative = [[float(i+1) for i in range(len(first))]] * 3
                    if environment.bad_row_dimensions:
                        rows = [row[:-1] for row in rows]
                    return SimpleNamespace(position=environment.tensor(rows),
                                           velocity=environment.tensor(derivative),
                                           acceleration=environment.tensor(derivative),
                                           jerk=environment.tensor(derivative))

                result.get_interpolated_plan = interpolated
                return result

        runtime['MotionGen'] = MotionGen
        return runtime


class EtriCuroboTests(unittest.TestCase):
    def profile(self, group):
        return load_trajectory_config(str(PROFILE_DIRECTORY / (group + '_curobo.json')))

    def initialize(self, group, runtime_names=None):
        executor = CuroboExecutor(self.profile(group))
        environment = DynamicFakeEnvironment(executor.joint_names, runtime_names)
        with patch.object(CuroboExecutor, '_load_runtime', return_value=environment.runtime()), \
                patch('resource_admission_gate.curobo_executor.time.perf_counter_ns',
                      side_effect=lambda: environment.ns):
            executor.initialize()
        return executor, environment

    def request(self, executor):
        start = [0.01*(i+1) for i in range(executor.dof)]
        goal = [value+0.1 for value in start]
        return {'job_id': 'test-query', 'workload': {'type': 'trajectory', 'planning': {
            'start_joint_positions': start, 'goal_joint_positions': goal, 'obstacles': []}}}

    def execute(self, executor, environment, request):
        with patch('resource_admission_gate.curobo_executor.time.perf_counter_ns',
                   side_effect=lambda: environment.ns):
            return executor.execute(request)

    def test_all_eight_actual_profiles_construct_and_validate_without_gpu_imports(self):
        expected_dof = {'whole_body': 50, 'left_arm': 7, 'right_arm': 7,
                        'dual_arm': 14, 'left_hand': 16, 'right_hand': 16,
                        'lift': 2, 'head': 2}
        with patch('resource_admission_gate.curobo_executor.importlib.import_module') as importer:
            for group, dof in expected_dof.items():
                with self.subTest(group=group):
                    executor = CuroboExecutor(self.profile(group))
                    self.assertEqual(executor.dof, dof)
                    self.assertEqual(executor.joint_names, executor.model_metadata['active_joint_names'])
                    normalized = executor.validate_workload(self.request(executor)['workload'])
                    self.assertEqual(len(normalized['planning']['start_joint_positions']), dof)
                    bad = copy.deepcopy(normalized)
                    bad['planning']['start_joint_positions'].pop()
                    with self.assertRaisesRegex(ValueError, 'must contain'):
                        executor.validate_workload(bad)
                    kinematics = executor.config['robot_config']['robot_cfg']['kinematics']
                    self.assertTrue(Path(kinematics['urdf_path']).is_absolute())
                    self.assertTrue(Path(kinematics['urdf_path']).is_file())
                    self.assertFalse(executor.config['self_collision_check'])
                    self.assertFalse(executor.config['self_collision_opt'])
            importer.assert_not_called()

    def test_lift_two_dof_runtime_preserves_full_timing_and_linear_units(self):
        executor, environment = self.initialize('lift')
        request = self.request(executor)
        result = self.execute(executor, environment, request)
        full, summary = executor.last_trajectory, result.details['trajectory']
        self.assertEqual(full['positions'][0], request['workload']['planning']['start_joint_positions'])
        self.assertEqual(full['positions'][-1], request['workload']['planning']['goal_joint_positions'])
        self.assertEqual(full['joint_position_units'], ['m', 'm'])
        self.assertEqual(full['units']['velocities'], ['m/s', 'm/s'])
        self.assertIsNone(full['path_length_rad'])
        self.assertIsNone(full['goal_error_rad'])
        self.assertGreater(full['path_length_joint_space'], 0)
        self.assertEqual(summary['full_generation_ms'], result.actual_execution_ms)
        self.assertGreater(result.actual_execution_ms, 20)
        self.assertLess(result.actual_execution_ms, executor.warmup_ms)
        self.assertEqual(environment.trace.count('warmup'), 1)
        self.assertFalse(environment.motion.config['kwargs']['self_collision_check'])
        self.assertFalse(environment.motion.config['kwargs']['self_collision_opt'])

    def test_dual_arm_fourteen_dof_rows_and_derivatives_remap_by_physical_name(self):
        canonical = CuroboExecutor(self.profile('dual_arm')).joint_names
        executor, environment = self.initialize('dual_arm', list(reversed(canonical)))
        request = self.request(executor)
        result = self.execute(executor, environment, request)
        full = executor.last_trajectory
        self.assertEqual(environment.motion.last_start.joint_names, list(reversed(canonical)))
        self.assertEqual(environment.motion.last_start.position.data[0],
                         list(reversed(request['workload']['planning']['start_joint_positions'])))
        self.assertEqual(environment.motion.last_goal.position.data[0],
                         list(reversed(request['workload']['planning']['goal_joint_positions'])))
        self.assertEqual(full['joint_names'], canonical)
        self.assertEqual(full['positions'][0], request['workload']['planning']['start_joint_positions'])
        self.assertEqual(full['positions'][-1], request['workload']['planning']['goal_joint_positions'])
        self.assertEqual(full['velocities'][0], [float(i) for i in range(14, 0, -1)])
        self.assertEqual(len(full['accelerations'][0]), 14)
        self.assertTrue(result.details['trajectory']['runtime_joint_order_remapped'])
        self.assertIsNotNone(full['path_length_rad'])
        self.assertGreater(result.actual_execution_ms, 20)

    def test_runtime_name_mismatch_cannot_silently_replace_a_locked_joint(self):
        executor = CuroboExecutor(self.profile('lift'))
        names = [executor.joint_names[0], 'right_joint_1']
        environment = DynamicFakeEnvironment(executor.joint_names, names)
        with patch.object(CuroboExecutor, '_load_runtime', return_value=environment.runtime()):
            with self.assertRaisesRegex(ValueError, 'active joint names differ'):
                executor.initialize()
        self.assertNotIn('warmup', environment.trace)
        self.assertIsNone(executor._motion_gen)

    def test_full_fifty_dof_summary_is_bounded_and_excludes_inline_robot_definition(self):
        executor, environment = self.initialize('whole_body')
        result = self.execute(executor, environment, self.request(executor))
        summary = result.details['trajectory']
        encoded = json.dumps(summary, allow_nan=False)
        self.assertIsInstance(summary['robot_config'], str)
        self.assertNotIn('collision_spheres', encoded)
        self.assertLess(len(encoded.encode('utf-8')), 16384)
        self.assertEqual(summary['dof'], 50)
        self.assertIsNone(summary['path_length_rad'])
        self.assertEqual(executor.last_trajectory['joint_position_units'][:2], ['m', 'm'])
        self.assertEqual(executor.last_trajectory['robot_model_metadata']['robot_name'], 'etri_dualarm_robot')
        received = environment.motion.config['robot']
        self.assertIn('robot_cfg', received)  # v0.7.8 MotionGen accepts and unwraps this container.
        received['robot_cfg']['kinematics']['ee_link'] = 'fake-runtime-mutation'
        self.assertNotEqual(executor.config['robot_config']['robot_cfg']['kinematics']['ee_link'],
                            'fake-runtime-mutation')

    def test_invalid_runtime_row_dimensions_are_failed_queries(self):
        executor, environment = self.initialize('lift')
        environment.bad_row_dimensions = True
        with self.assertRaisesRegex(CuroboPlanningError, 'invalid joint trajectory positions'):
            self.execute(executor, environment, self.request(executor))
        self.assertIsNone(executor.last_trajectory)

    def test_inline_shape_flags_and_metadata_limits_are_checked(self):
        with self.assertRaisesRegex(ValueError, '16 KiB'):
            CuroboExecutor({'model_metadata': {'blob': 'x' * 17000}})
        with self.assertRaisesRegex(ValueError, 'boolean'):
            CuroboExecutor({'self_collision_check': 1})
        with self.assertRaisesRegex(ValueError, 'joint_names'):
            CuroboExecutor({'robot_config': {'robot_cfg': {'kinematics': {}}}})
        self.assertEqual(CuroboExecutor().dof, 7)


if __name__ == '__main__':
    unittest.main()
