import itertools
import json
import math
import unittest
from unittest.mock import patch

from resource_admission_gate.trajectory import (
    TrajectoryPlanner, default_config, validate_config, validate_planning_request)


START = [0.0, -0.4, 0.0, 0.6, 0.0, -0.3, 0.0]
GOAL = [0.6, 0.2, -0.4, -0.6, 0.3, 0.5, -0.2]
DETOUR = {
    'start_joint_positions': [-0.8, -0.5, 0.0, 0.8, 0.0, -0.4, 0.0],
    'goal_joint_positions': [0.8, -0.5, 0.0, 0.8, 0.0, -0.4, 0.0],
    'obstacles': [{'center_m': [0.45, 0.0, 0.03], 'radius_m': 0.08}],
    'seed': 0,
}


class KinematicsTests(unittest.TestCase):
    def test_straight_chain_and_base_rotation(self):
        planner = TrajectoryPlanner()
        reach = sum(planner.config['link_lengths_m'])
        fk = planner.forward_kinematics([0.0] * 7)
        self.assertEqual(len(fk['link_points_m']), 8)
        self.assertAlmostEqual(fk['end_effector_position_m'][0], reach)
        self.assertEqual(fk['end_effector_position_m'][1:], [0.0, 0.0])
        fk = planner.forward_kinematics([math.pi / 2] + [0.0] * 6)
        self.assertAlmostEqual(fk['end_effector_position_m'][0], 0.0, places=12)
        self.assertAlmostEqual(fk['end_effector_position_m'][1], reach, places=12)

    def test_analytic_position_jacobian_matches_finite_difference(self):
        planner = TrajectoryPlanner()
        q = [0.3, -0.5, 0.4, 0.6, -0.3, 0.2, 0.1]
        fk = planner.forward_kinematics(q)
        endpoint = fk['end_effector_position_m']
        epsilon = 1e-6
        for joint in range(7):
            axis = fk['joint_axes_world'][joint]
            displacement = [a - b for a, b in zip(endpoint, fk['joint_origins_m'][joint])]
            analytic = [axis[1]*displacement[2] - axis[2]*displacement[1],
                        axis[2]*displacement[0] - axis[0]*displacement[2],
                        axis[0]*displacement[1] - axis[1]*displacement[0]]
            perturbed = list(q)
            perturbed[joint] += epsilon
            measured = planner.forward_kinematics(perturbed)['end_effector_position_m']
            numerical = [(a - b) / epsilon for a, b in zip(measured, endpoint)]
            for a, b in zip(analytic, numerical):
                self.assertAlmostEqual(a, b, delta=1e-6)


class TrajectoryTests(unittest.TestCase):
    def assert_full_valid_trajectory(self, planner, result, start, goal, obstacles=()):
        self.assertTrue(result['success'], result.get('failure_reason'))
        q, dq, ddq, t = (result[key] for key in
                         ('positions', 'velocities', 'accelerations', 'time_from_start_s'))
        self.assertEqual(q[0], start)
        self.assertEqual(q[-1], goal)
        self.assertEqual(len(q), len(dq))
        self.assertEqual(len(q), len(ddq))
        self.assertEqual(len(q), len(t))
        self.assertEqual(result['output_waypoint_count'], len(q))
        self.assertEqual(t[0], 0.0)
        self.assertEqual(dq[0], [0.0] * 7)
        self.assertEqual(dq[-1], [0.0] * 7)
        self.assertEqual(ddq[0], [0.0] * 7)
        self.assertEqual(ddq[-1], [0.0] * 7)
        self.assertTrue(all(a < b for a, b in zip(t[:-1], t[1:])))
        for row in dq:
            self.assertTrue(all(abs(v) <= limit for v, limit in zip(
                row, planner.config['joint_velocity_limits_rad_s'])))
        for row in ddq:
            self.assertTrue(all(abs(a) <= limit for a, limit in zip(
                row, planner.config['joint_acceleration_limits_rad_s2'])))
        for a, b in zip(q[:-1], q[1:]):
            self.assertLessEqual(max(abs(x-y) for x, y in zip(a, b)),
                                 planner.config['collision_check_step_rad'] * (1 + 1e-10))
            self.assertTrue(planner._edge_valid(a, b, obstacles))
        self.assertGreater(sum(result['phases_ms'].values()), 0.0)
        self.assertTrue(result['robot_model_is_synthetic'])
        self.assertFalse(result['self_collision_checked'])
        json.dumps(result, allow_nan=False)

    def test_full_joint_trajectory_and_real_phase_measurements(self):
        planner = TrajectoryPlanner()
        result = planner.plan({'start_joint_positions': START, 'goal_joint_positions': GOAL})
        self.assert_full_valid_trajectory(planner, result, START, GOAL)
        self.assertTrue(result['counters']['direct_edge_valid'])
        self.assertEqual(result['counters']['rrt_iterations'], 0)
        self.assertGreater(result['path_length_rad'], 0.0)

    def test_cartesian_goal_uses_ik_and_reports_real_error(self):
        planner = TrajectoryPlanner()
        target = planner.forward_kinematics(GOAL)['end_effector_position_m']
        result = planner.plan({'start_joint_positions': START, 'goal_position_m': target, 'seed': 0})
        self.assertTrue(result['success'], result.get('failure_reason'))
        self.assertGreater(result['counters']['ik_iterations'], 0)
        self.assertLessEqual(result['goal_error_m'], planner.config['ik_tolerance_m'])
        final = planner.forward_kinematics(result['positions'][-1])['end_effector_position_m']
        measured_error = math.sqrt(sum((a-b)**2 for a, b in zip(target, final)))
        self.assertAlmostEqual(result['goal_error_m'], measured_error)

    def test_collision_in_direct_edge_requires_rrt_detour(self):
        planner = TrajectoryPlanner()
        self.assertTrue(planner._state_valid(DETOUR['start_joint_positions'], DETOUR['obstacles']))
        self.assertTrue(planner._state_valid(DETOUR['goal_joint_positions'], DETOUR['obstacles']))
        self.assertFalse(planner._edge_valid(DETOUR['start_joint_positions'],
                                             DETOUR['goal_joint_positions'], DETOUR['obstacles']))
        result = planner.plan(DETOUR)
        self.assert_full_valid_trajectory(planner, result, DETOUR['start_joint_positions'],
                                          DETOUR['goal_joint_positions'], DETOUR['obstacles'])
        self.assertFalse(result['counters']['direct_edge_valid'])
        self.assertGreater(result['counters']['rrt_iterations'], 0)
        self.assertGreater(result['raw_path_waypoint_count'], 2)
        self.assertLess(result['path_waypoint_count'], result['raw_path_waypoint_count'])

    def test_seeded_search_returns_same_geometric_trajectory(self):
        planner = TrajectoryPlanner()
        first, second = planner.plan(DETOUR), planner.plan(DETOUR)
        self.assertTrue(first['success'])
        self.assertTrue(second['success'])
        self.assertEqual(first['positions'], second['positions'])
        self.assertEqual(first['time_from_start_s'], second['time_from_start_s'])
        self.assertEqual(first['counters'], second['counters'])

    def test_stationary_goal_returns_complete_zero_duration_trajectory(self):
        planner = TrajectoryPlanner()
        result = planner.plan({'start_joint_positions': START, 'goal_joint_positions': START})
        self.assertTrue(result['success'])
        self.assertEqual(result['positions'], [START])
        self.assertEqual(result['trajectory_duration_s'], 0.0)
        self.assertEqual(result['velocities'], [[0.0]*7])

    def test_small_nonzero_displacement_preserves_exact_goal(self):
        goal = list(START)
        goal[0] = 1e-15
        result = TrajectoryPlanner().plan({'start_joint_positions': START,
                                           'goal_joint_positions': goal})
        self.assertTrue(result['success'])
        self.assertEqual(result['positions'][-1], goal)
        self.assertGreater(result['trajectory_duration_s'], 0.0)

    def test_link_radius_is_included_in_sphere_collision(self):
        planner = TrajectoryPlanner()
        obstacle = [{'center_m': [0.1, 0.03, 0.0], 'radius_m': 0.01}]
        self.assertFalse(planner._state_valid([0.0]*7, obstacle))
        no_radius = TrajectoryPlanner({'link_radius_m': 0.0})
        self.assertTrue(no_radius._state_valid([0.0]*7, obstacle))

    def test_invalid_and_unreachable_goals_fail_without_partial_trajectory(self):
        planner = TrajectoryPlanner()
        cases = [
            ({'start_joint_positions': [4.0]+[0.0]*6, 'goal_joint_positions': GOAL}, 'start_joint_limits'),
            ({'start_joint_positions': START, 'goal_joint_positions': [4.0]+[0.0]*6}, 'goal_joint_limits'),
            ({'start_joint_positions': START, 'goal_position_m': [3.0, 0.0, 0.0]}, 'cartesian_goal_outside_reach'),
            ({'start_joint_positions': [0.0]*7, 'goal_joint_positions': GOAL,
              'obstacles': [{'center_m': [0.1, 0.0, 0.0], 'radius_m': 0.02}]}, 'start_in_collision'),
            ({'start_joint_positions': DETOUR['start_joint_positions'], 'goal_joint_positions': [0.0]*7,
              'obstacles': [{'center_m': [0.5, 0.0, 0.0], 'radius_m': 0.02}]}, 'goal_in_collision'),
        ]
        for request, reason in cases:
            with self.subTest(reason=reason):
                result = planner.plan(request)
                self.assertFalse(result['success'])
                self.assertEqual(result['failure_reason'], reason)
                self.assertEqual(result['positions'], [])
                self.assertEqual(result['output_waypoint_count'], 0)

    def test_exhausted_search_is_explicit_and_bounded(self):
        planner = TrajectoryPlanner({'rrt_max_iterations': 1})
        result = planner.plan(DETOUR)
        self.assertFalse(result['success'])
        self.assertEqual(result['failure_reason'], 'rrt_iteration_limit')
        self.assertEqual(result['counters']['rrt_iterations'], 1)

    def test_blocked_joint_corridor_reports_search_failure(self):
        # Other joints can move only 2 microradians, so the base rotation has
        # no collision-free detour around the sphere. Bounded RRT reports
        # search exhaustion rather than claiming a global infeasibility proof.
        planner = TrajectoryPlanner({
            'joint_lower_limits_rad': [-0.8, -0.500001, -0.000001, 0.799999,
                                       -0.000001, -0.400001, -0.000001],
            'joint_upper_limits_rad': [0.8, -0.499999, 0.000001, 0.800001,
                                       0.000001, -0.399999, 0.000001],
            'rrt_max_iterations': 100,
        })
        result = planner.plan(DETOUR)
        self.assertFalse(result['success'])
        self.assertEqual(result['failure_reason'], 'rrt_iteration_limit')
        self.assertEqual(result['positions'], [])

    def test_waypoint_cap_does_not_export_truncated_trajectory(self):
        planner = TrajectoryPlanner({'max_output_waypoints': 2})
        result = planner.plan({'start_joint_positions': START, 'goal_joint_positions': GOAL})
        self.assertFalse(result['success'])
        self.assertEqual(result['failure_reason'], 'trajectory_waypoint_limit')
        self.assertEqual(result['positions'], [])

    def test_timeout_is_a_compute_budget_not_a_sleep_target(self):
        ticks = itertools.count(0, 1_000_000)
        planner = TrajectoryPlanner({'planning_timeout_s': 0.001})
        with patch('resource_admission_gate.trajectory.time.perf_counter_ns', side_effect=lambda: next(ticks)):
            result = planner.plan({'start_joint_positions': START, 'goal_joint_positions': GOAL})
        self.assertFalse(result['success'])
        self.assertEqual(result['failure_reason'], 'planning_timeout')


class RequestValidationTests(unittest.TestCase):
    def test_defaults_are_independent_and_validation_does_not_plan(self):
        defaults = default_config()
        defaults['link_lengths_m'][0] = 9.0
        self.assertNotEqual(default_config()['link_lengths_m'][0], 9.0)
        with patch.object(TrajectoryPlanner, 'forward_kinematics', side_effect=AssertionError('should not run FK')):
            normalized = validate_planning_request({'start_joint_positions': START,
                                                    'goal_joint_positions': GOAL})
        self.assertEqual(normalized['obstacles'], [])
        self.assertEqual(normalized['seed'], 0)

    def test_invalid_dimensions_goals_obstacles_and_orientation(self):
        base = {'start_joint_positions': START, 'goal_joint_positions': GOAL}
        bad_inputs = [
            dict(base, start_joint_positions=[0.0]*6),
            dict(base, goal_joint_positions=[float('nan')]*7),
            dict(base, goal_position_m=[0.0]*3),
            dict(base, seed=True),
            dict(base, goal_orientation_wxyz=[1.0, 0.0, 0.0, 0.0]),
            dict(base, obstacles=[{'center_m': [0.0]*3, 'radius_m': -1.0}]),
            dict(base, obstacles=[{'center_m': [0.0]*3, 'radius_m': 0.1}] * 129),
        ]
        for request in bad_inputs:
            with self.subTest(request=request):
                with self.assertRaises(ValueError):
                    validate_planning_request(request)

    def test_algorithm_bounds_are_validated(self):
        for config in ({'planning_timeout_s': 0.0}, {'joint_axes': ['z']*6},
                       {'ik_max_iterations': True}, {'link_lengths_m': [float('inf')]*7},
                       {'collision_check_step_rad': 0.0}, {'unknown_knob': 1}):
            with self.subTest(config=config):
                with self.assertRaises(ValueError):
                    validate_config(config)


if __name__ == '__main__':
    unittest.main()
