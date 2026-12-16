"""URDF planning integration: dynamic dimensions, mixed units and real FK."""

import json
from pathlib import Path
import tempfile
import unittest

from resource_admission_gate.core import AdmissionGate, GateConfig
from resource_admission_gate.executors import TrajectoryCpuExecutor
from resource_admission_gate.trajectory import TrajectoryPlanner, validate_planning_request


URDF = '''<?xml version="1.0"?>
<robot name="planning_fixture">
  <link name="base"/>
  <link name="turn"/>
  <link name="slide"/>
  <link name="tip"/>
  <link name="other"><collision><geometry><sphere radius="0.1"/></geometry></collision></link>
  <joint name="shoulder" type="revolute">
    <parent link="base"/><child link="turn"/><axis xyz="0 0 1"/>
    <limit lower="-1.5" upper="1.5" velocity="2.0" effort="10"/>
  </joint>
  <joint name="extension" type="prismatic">
    <parent link="turn"/><child link="slide"/><origin xyz="1 0 0"/>
    <axis xyz="1 0 0"/><limit lower="0" upper="0.4" velocity="0.3" effort="10"/>
  </joint>
  <joint name="tool_offset" type="fixed">
    <parent link="slide"/><child link="tip"/><origin xyz="0.5 0 0"/>
  </joint>
  <joint name="other_joint" type="revolute">
    <parent link="base"/><child link="other"/><origin xyz="0 2 0"/>
    <axis xyz="0 1 0"/><limit lower="-2" upper="2" velocity="1" effort="10"/>
  </joint>
</robot>
'''


class UrdfTrajectoryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / 'fixture.urdf'
        self.path.write_text(URDF, encoding='utf-8')

    def config(self, full_group=True):
        names = ['shoulder', 'extension', 'other_joint'] if full_group else ['shoulder', 'extension']
        return {
            'robot_model_id': 'urdf_planning_fixture',
            'robot_model': {
                'type': 'urdf', 'urdf_path': str(self.path),
                'active_joint_names': names, 'end_effector_link': 'tip',
                'base_link': 'base',
                'locked_joint_positions': {} if full_group else {'other_joint': 0.3},
                'collision_mesh_policy': 'proxy',
            },
            'joint_lower_limits_rad': [-1.5, 0.0, -2.0][:len(names)],
            'joint_upper_limits_rad': [1.5, 0.4, 2.0][:len(names)],
            'joint_velocity_limits_rad_s': [1.5, 0.2, 0.5][:len(names)],
            'joint_acceleration_limits_rad_s2': [2.0, 0.2, 1.0][:len(names)],
            'shortcut_attempts': 0,
        }

    def test_variable_dimensions_and_mixed_joint_units(self):
        planner = TrajectoryPlanner(self.config())
        start, goal = [0.0, 0.1, 0.2], [0.2, 0.2, -0.1]
        result = planner.plan({'start_joint_positions': start, 'goal_joint_positions': goal})
        self.assertTrue(result['success'], result.get('failure_reason'))
        self.assertEqual(result['dof'], 3)
        self.assertEqual(result['joint_names'], ['shoulder', 'extension', 'other_joint'])
        self.assertEqual(result['joint_types'], ['revolute', 'prismatic', 'revolute'])
        self.assertEqual(result['joint_position_units'], ['rad', 'm', 'rad'])
        self.assertEqual(result['units']['velocities'], ['rad/s', 'm/s', 'rad/s'])
        self.assertFalse(result['robot_model_is_synthetic'])
        self.assertFalse(result['self_collision_checked'])
        self.assertEqual(result['positions'][0], start)
        self.assertEqual(result['positions'][-1], goal)
        self.assertEqual(result['velocities'][0], [0.0] * 3)
        self.assertIsNone(result['path_length_rad'])
        self.assertGreater(result['path_length_joint_space'], 0)
        for row in result['velocities']:
            self.assertTrue(all(abs(value) <= limit for value, limit in zip(
                row, planner.config['joint_velocity_limits_rad_s'])))
        json.dumps(result, allow_nan=False)

    def test_urdf_cartesian_ik_handles_prismatic_and_nonancestor_joints(self):
        planner = TrajectoryPlanner(self.config())
        start = [0.0, 0.1, 0.2]
        target = planner.forward_kinematics([0.2, 0.25, 0.2])['end_effector_position_m']
        # This actual chain reaches beyond the old synthetic arm's 0.97 m.
        self.assertGreater(sum(value * value for value in target), 1.0)
        result = planner.plan({'start_joint_positions': start, 'goal_position_m': target})
        self.assertTrue(result['success'], result.get('failure_reason'))
        self.assertLessEqual(result['goal_error_m'], planner.config['ik_tolerance_m'])
        self.assertAlmostEqual(result['positions'][-1][2], start[2])
        self.assertGreater(result['counters']['ik_iterations'], 0)

    def test_stationary_robot_geometry_still_blocks_active_arm(self):
        planner = TrajectoryPlanner(self.config(full_group=False))
        result = planner.plan({
            'start_joint_positions': [0.0, 0.1],
            'goal_joint_positions': [0.2, 0.2],
            'obstacles': [{'center_m': [0.0, 2.0, 0.0], 'radius_m': 0.05}],
        })
        self.assertFalse(result['success'])
        self.assertEqual(result['failure_reason'], 'start_in_collision')
        self.assertEqual(result['positions'], [])

    def test_request_validation_uses_configured_dimensions_without_fk(self):
        config = self.config()
        normalized = validate_planning_request({
            'start_joint_positions': [0.0, 0.1, 0.2],
            'goal_joint_positions': [0.2, 0.2, 0.0]}, config)
        self.assertEqual(len(normalized['start_joint_positions']), 3)
        with self.assertRaises(ValueError):
            validate_planning_request({'start_joint_positions': [0.0] * 7,
                                       'goal_joint_positions': [0.0] * 7}, config)

    def test_limits_must_be_explicit_and_may_not_exceed_urdf(self):
        config = self.config()
        del config['joint_acceleration_limits_rad_s2']
        with self.assertRaises(ValueError):
            TrajectoryPlanner(config)
        config = self.config()
        config['joint_upper_limits_rad'][0] = 2.0
        with self.assertRaises(ValueError):
            TrajectoryPlanner(config)
        config = self.config()
        config['joint_velocity_limits_rad_s'][1] = 0.5
        with self.assertRaises(ValueError):
            TrajectoryPlanner(config)

    def test_urdf_metadata_and_trajectory_survive_gate_boundary(self):
        executor = TrajectoryCpuExecutor(config=self.config(full_group=False))
        gate = AdmissionGate(executor, GateConfig(decision_mode='bypass'), autostart=False)
        self.addCleanup(gate.shutdown)
        self.assertTrue(gate.snapshot()['executor_ready'], gate.snapshot()['initialization_error'])
        gate.submit({'schema_version': 1, 'job_id': 'urdf-plan', 'kind': 'normal',
                     'producer_id': 'test', 'session_id': 'test', 'submitted_at_unix_ns': 0,
                     'workload': {'type': 'trajectory', 'planning': {
                         'start_joint_positions': [0.0, 0.1],
                         'goal_joint_positions': [0.2, 0.2]}}})
        self.assertTrue(gate.dispatch_once())
        completed = gate.snapshot()['last_completion']
        self.assertIsNotNone(completed, gate.snapshot()['last_failure'])
        summary = completed['details']['trajectory']
        self.assertEqual(summary['dof'], 2)
        self.assertEqual(summary['joint_position_units'], ['rad', 'm'])
        self.assertFalse(summary['robot_model_is_synthetic'])
        self.assertNotIn('positions', summary)
        self.assertGreater(len(executor.last_trajectory['positions']), 1)


if __name__ == '__main__':
    unittest.main()
