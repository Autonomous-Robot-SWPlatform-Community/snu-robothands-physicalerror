"""CPU planning with either the legacy synthetic arm or a configured URDF.

The calculations perform FK, damped least-squares IK, collision checking,
RRT-Connect, shortcutting, and limit-constrained quintic interpolation. There
is no sleep or target-runtime loop. URDF models retain their actual joint
transforms and collision primitives; mesh proxies are reported as approximate.
Sampled collision checks are not a physical safety guarantee. Self collision
and dynamics are outside this CPU planner.
"""

from copy import deepcopy
import math
import random
import time


DEFAULT_CONFIG = {
    'robot_model': None,
    'robot_model_id': 'synthetic_serial_7dof_v1',
    'link_lengths_m': [0.18, 0.17, 0.16, 0.14, 0.12, 0.10, 0.08],
    'joint_axes': ['z', 'y', 'x', 'y', 'x', 'y', 'z'],
    'joint_lower_limits_rad': [-math.pi] * 7,
    'joint_upper_limits_rad': [math.pi] * 7,
    'base_position_m': [0.0, 0.0, 0.0],
    'link_radius_m': 0.025,
    'joint_velocity_limits_rad_s': [1.5] * 7,
    'joint_acceleration_limits_rad_s2': [3.0] * 7,
    'collision_check_step_rad': 0.04,
    'trajectory_sample_period_s': 0.02,
    'ik_tolerance_m': 0.002,
    'ik_max_iterations': 180,
    'ik_restarts': 6,
    'ik_damping': 0.05,
    'ik_step_limit_rad': 0.25,
    'rrt_max_iterations': 1500,
    'rrt_max_nodes': 10000,
    'rrt_step_size_rad': 0.25,
    'rrt_goal_bias': 0.15,
    'planning_timeout_s': 3.0,
    'shortcut_attempts': 80,
    'max_output_waypoints': 20000,
    'max_obstacles': 128,
}


def default_config():
    """Return independent mutable defaults, suitable for JSON/YAML storage."""
    return deepcopy(DEFAULT_CONFIG)


def _number(value, name, low=None, high=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(name + ' must be a finite number')
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite or (low is not None and value < low) or (high is not None and value > high):
        raise ValueError(name + ' is outside its finite permitted range')
    return float(value)


def _integer(value, name, low, high):
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ValueError('{} must be an integer in {}..{}'.format(name, low, high))
    return value


def _vector(value, name, length, low=None, high=None):
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ValueError('{} must have {} entries'.format(name, length))
    return [_number(item, name, low, high) for item in value]


def validate_config(config=None):
    settings = default_config()
    if config is not None:
        if not isinstance(config, dict):
            raise ValueError('trajectory planner config must be an object')
        unknown = set(config) - set(settings)
        if unknown:
            raise ValueError('unknown trajectory planner config keys: ' + ', '.join(sorted(unknown)))
        settings.update(deepcopy(config))
    model_id = settings['robot_model_id']
    if not isinstance(model_id, str) or not 1 <= len(model_id) <= 160:
        raise ValueError('robot_model_id must be a nonempty string of at most 160 characters')
    model = settings['robot_model']
    if model is not None:
        if not isinstance(model, dict) or model.get('type') != 'urdf':
            raise ValueError('robot_model must be a type=urdf object or null')
        allowed = {'type', 'urdf_path', 'active_joint_names', 'end_effector_link',
                   'base_link', 'locked_joint_positions', 'mesh_proxy_radius_m',
                   'collision_mesh_policy'}
        if set(model) - allowed:
            raise ValueError('unknown robot_model fields: ' + ', '.join(sorted(set(model) - allowed)))
        for name in ('urdf_path', 'end_effector_link', 'base_link'):
            if not isinstance(model.get(name), str) or not model[name] or len(model[name]) > 4096:
                raise ValueError('robot_model.' + name + ' must be a nonempty string')
        names = model.get('active_joint_names')
        if (not isinstance(names, list) or not 1 <= len(names) <= 128
                or any(not isinstance(name, str) or not name or len(name) > 160 for name in names)
                or len(set(names)) != len(names)):
            raise ValueError('robot_model.active_joint_names must contain 1..128 unique joint names')
        locked = model.get('locked_joint_positions', {})
        if (not isinstance(locked, dict) or len(locked) > 512
                or any(not isinstance(name, str) or not name or len(name) > 160 for name in locked)):
            raise ValueError('robot_model.locked_joint_positions must be a bounded joint-name object')
        model['locked_joint_positions'] = {
            name: _number(value, 'locked_joint_positions', -10000.0, 10000.0)
            for name, value in locked.items()}
        model['mesh_proxy_radius_m'] = _number(model.get('mesh_proxy_radius_m', 0.035),
                                               'mesh_proxy_radius_m', 0.000001, 10.0)
        if model.get('collision_mesh_policy', 'proxy') not in ('proxy', 'strict', 'bounds'):
            raise ValueError('collision_mesh_policy must be proxy, strict, or bounds')
        model['collision_mesh_policy'] = model.get('collision_mesh_policy', 'proxy')
        dof = len(names)
        required = ('joint_lower_limits_rad', 'joint_upper_limits_rad',
                    'joint_velocity_limits_rad_s', 'joint_acceleration_limits_rad_s2')
        if config is None or any(key not in config for key in required):
            raise ValueError('URDF planning requires explicit lower/upper/velocity/acceleration limit vectors')
    else:
        dof = 7
    settings['link_lengths_m'] = _vector(settings['link_lengths_m'], 'link_lengths_m', 7, 0.001, 10.0)
    settings['base_position_m'] = _vector(settings['base_position_m'], 'base_position_m', 3, -10000.0, 10000.0)
    axes = settings['joint_axes']
    if not isinstance(axes, (list, tuple)) or len(axes) != 7 or any(axis not in ('x', 'y', 'z') for axis in axes):
        raise ValueError('joint_axes must contain seven x, y, or z strings')
    settings['joint_axes'] = list(axes)
    lower = _vector(settings['joint_lower_limits_rad'], 'joint_lower_limits_rad', dof, -100.0, 100.0)
    upper = _vector(settings['joint_upper_limits_rad'], 'joint_upper_limits_rad', dof, -100.0, 100.0)
    if any(lo >= hi for lo, hi in zip(lower, upper)):
        raise ValueError('each lower joint limit must be below the upper limit')
    settings['joint_lower_limits_rad'] = lower
    settings['joint_upper_limits_rad'] = upper
    for name in ('joint_velocity_limits_rad_s', 'joint_acceleration_limits_rad_s2'):
        settings[name] = _vector(settings[name], name, dof, 0.00001, 10000.0)
    scalar_bounds = {
        'link_radius_m': (0.0, 1.0), 'collision_check_step_rad': (0.001, 0.5),
        'trajectory_sample_period_s': (0.0001, 1.0), 'ik_tolerance_m': (0.000001, 0.1),
        'ik_damping': (0.000001, 10.0), 'ik_step_limit_rad': (0.001, 1.0),
        'rrt_step_size_rad': (0.001, 2.0), 'rrt_goal_bias': (0.0, 1.0),
        'planning_timeout_s': (0.001, 120.0),
    }
    for name, (lo, hi) in scalar_bounds.items():
        settings[name] = _number(settings[name], name, lo, hi)
    integer_bounds = {
        'ik_max_iterations': (1, 10000), 'ik_restarts': (1, 100),
        'rrt_max_iterations': (1, 100000), 'rrt_max_nodes': (2, 100000),
        'shortcut_attempts': (0, 10000), 'max_output_waypoints': (2, 200000),
        'max_obstacles': (0, 128),
    }
    for name, (lo, hi) in integer_bounds.items():
        settings[name] = _integer(settings[name], name, lo, hi)
    return settings


def validate_planning_request(planning, config=None):
    """Bound and normalize a request without running FK, IK, or planning.

    Orientation is explicitly unsupported by this CPU position-only IK.
    A real robot backend must validate its own orientation/model semantics.
    """
    settings = validate_config(config)
    if not isinstance(planning, dict):
        raise ValueError('planning must be an object')
    if 'goal_orientation_wxyz' in planning:
        raise ValueError('CPU trajectory planner does not support goal orientation')
    known = {'start_joint_positions', 'goal_joint_positions', 'goal_position_m', 'obstacles', 'seed'}
    unknown = set(planning) - known
    if unknown:
        raise ValueError('unknown planning fields: ' + ', '.join(sorted(unknown)))
    dof = len(settings['joint_lower_limits_rad'])
    start = _vector(planning.get('start_joint_positions'), 'start_joint_positions', dof, -100.0, 100.0)
    joint_goal = planning.get('goal_joint_positions')
    cartesian_goal = planning.get('goal_position_m')
    if (joint_goal is None) == (cartesian_goal is None):
        raise ValueError('provide exactly one of goal_joint_positions or goal_position_m')
    result = {'start_joint_positions': start,
              'seed': _integer(planning.get('seed', 0), 'seed', 0, 2**32 - 1)}
    if joint_goal is not None:
        result['goal_joint_positions'] = _vector(joint_goal, 'goal_joint_positions', dof, -100.0, 100.0)
    else:
        result['goal_position_m'] = _vector(cartesian_goal, 'goal_position_m', 3, -10000.0, 10000.0)
    obstacles = planning.get('obstacles', [])
    if not isinstance(obstacles, list) or len(obstacles) > settings['max_obstacles']:
        raise ValueError('obstacles must be a list within max_obstacles')
    result['obstacles'] = []
    for obstacle in obstacles:
        if not isinstance(obstacle, dict) or set(obstacle) != {'center_m', 'radius_m'}:
            raise ValueError('each obstacle must contain center_m and radius_m only')
        result['obstacles'].append({
            'center_m': _vector(obstacle['center_m'], 'center_m', 3, -10000.0, 10000.0),
            'radius_m': _number(obstacle['radius_m'], 'radius_m', 0.000001, 10000.0)})
    return result


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _subtract(a, b):
    return [x - y for x, y in zip(a, b)]


def _norm(value):
    return math.sqrt(_dot(value, value))


def _distance(a, b):
    return _norm(_subtract(a, b))


def _matmul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def _matvec(a, b):
    return [_dot(row, b) for row in a]


def _cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0]]


def _rotation(axis, angle):
    c, s = math.cos(angle), math.sin(angle)
    if axis == 'x':
        return [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]]
    if axis == 'y':
        return [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]
    return [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]


def _solve3(matrix, vector):
    augmented = [list(row) + [value] for row, value in zip(matrix, vector)]
    for col in range(3):
        pivot = max(range(col, 3), key=lambda row: abs(augmented[row][col]))
        if abs(augmented[pivot][col]) < 1e-15:
            return [0.0, 0.0, 0.0]
        augmented[col], augmented[pivot] = augmented[pivot], augmented[col]
        divisor = augmented[col][col]
        for k in range(col, 4):
            augmented[col][k] /= divisor
        for row in range(3):
            if row == col:
                continue
            factor = augmented[row][col]
            for k in range(col, 4):
                augmented[row][k] -= factor * augmented[col][k]
    return [augmented[i][3] for i in range(3)]


def _point_segment_distance_squared(point, a, b):
    delta = _subtract(b, a)
    denominator = _dot(delta, delta)
    fraction = 0.0 if denominator <= 1e-24 else max(0.0, min(1.0, _dot(_subtract(point, a), delta) / denominator))
    nearest = [x + fraction * d for x, d in zip(a, delta)]
    diff = _subtract(point, nearest)
    return _dot(diff, diff)


class _PlanningFailure(Exception):
    pass


class TrajectoryPlanner:
    """Seeded planner; use one instance per serial executor, not concurrently."""

    def __init__(self, config=None):
        self.config = validate_config(config)
        self.robot_model = None
        model_config = self.config['robot_model']
        self.dof = len(self.config['joint_lower_limits_rad'])
        if model_config is not None:
            from .urdf_model import UrdfRobotModel
            self.robot_model = UrdfRobotModel(
                model_config['urdf_path'], model_config['active_joint_names'],
                model_config['end_effector_link'], base_link=model_config['base_link'],
                locked_joint_positions=model_config['locked_joint_positions'],
                mesh_proxy_radius_m=model_config['mesh_proxy_radius_m'],
                collision_mesh_policy=model_config['collision_mesh_policy'])
            if self.robot_model.dof != self.dof:
                raise ValueError('URDF active joints do not match configured planner dimensions')
            self.joint_names = list(self.robot_model.joint_names)
            self.joint_types = list(self.robot_model.joint_types)
            # Overrides may tighten limits, but cannot expand actual bounded
            # URDF limits or claim a higher specified velocity is permitted.
            for index, (lower, upper) in enumerate(self.robot_model.joint_limits):
                if lower is not None and self.config['joint_lower_limits_rad'][index] < lower - 1e-10:
                    raise ValueError('planning lower limit exceeds URDF limit: ' + self.joint_names[index])
                if upper is not None and self.config['joint_upper_limits_rad'][index] > upper + 1e-10:
                    raise ValueError('planning upper limit exceeds URDF limit: ' + self.joint_names[index])
                velocity = self.robot_model.velocity_limits[index]
                if velocity is not None and velocity > 0 and self.config['joint_velocity_limits_rad_s'][index] > velocity + 1e-10:
                    raise ValueError('planning velocity limit exceeds URDF limit: ' + self.joint_names[index])
        else:
            self.joint_names = ['joint_{}'.format(index) for index in range(self.dof)]
            self.joint_types = ['revolute'] * self.dof
        self.joint_position_units = ['m' if kind == 'prismatic' else 'rad' for kind in self.joint_types]
        self.counters = {}
        self._deadline_ns = None

    def validate_planning(self, planning):
        return validate_planning_request(planning, self.config)

    def _count(self, name, increment=1):
        self.counters[name] = self.counters.get(name, 0) + increment

    def _budget(self):
        if self._deadline_ns is not None and time.perf_counter_ns() >= self._deadline_ns:
            raise _PlanningFailure('planning_timeout')

    def forward_kinematics(self, joint_positions):
        q = _vector(joint_positions, 'joint_positions', self.dof, -100.0, 100.0)
        self._count('fk_calls')
        if self.robot_model is not None:
            return self.robot_model.forward_kinematics(q)
        position = list(self.config['base_position_m'])
        rotation = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        points, origins, axes = [list(position)], [], []
        basis = {'x': [1.0, 0.0, 0.0], 'y': [0.0, 1.0, 0.0], 'z': [0.0, 0.0, 1.0]}
        for angle, axis, length in zip(q, self.config['joint_axes'], self.config['link_lengths_m']):
            origins.append(list(position))
            axes.append(_matvec(rotation, basis[axis]))
            rotation = _matmul(rotation, _rotation(axis, angle))
            offset = _matvec(rotation, [length, 0.0, 0.0])
            position = [x + dx for x, dx in zip(position, offset)]
            points.append(list(position))
        return {'link_points_m': points, 'end_effector_position_m': list(position),
                'joint_origins_m': origins, 'joint_axes_world': axes}

    def _within_limits(self, q):
        return len(q) == self.dof and all(lo - 1e-12 <= value <= hi + 1e-12 for value, lo, hi in zip(
            q, self.config['joint_lower_limits_rad'], self.config['joint_upper_limits_rad']))

    def _state_valid(self, q, obstacles):
        self._budget()
        self._count('collision_checks')
        if not self._within_limits(q):
            return False
        if self.robot_model is not None:
            return self.robot_model.collision_valid(q, obstacles)
        if not obstacles:
            return True
        points = self.forward_kinematics(q)['link_points_m']
        radius = self.config['link_radius_m']
        for obstacle in obstacles:
            boundary2 = (obstacle['radius_m'] + radius)**2
            for a, b in zip(points[:-1], points[1:]):
                if _point_segment_distance_squared(obstacle['center_m'], a, b) <= boundary2:
                    return False
        return True

    def _edge_valid(self, a, b, obstacles):
        self._count('edge_checks')
        delta = _subtract(b, a)
        subdivisions = max(1, int(math.ceil(max(abs(x) for x in delta) /
                                             self.config['collision_check_step_rad'])))
        # Endpoints are checked as well; an edge never skips its interior samples.
        for i in range(subdivisions + 1):
            q = [x + (i / subdivisions) * dx for x, dx in zip(a, delta)]
            if not self._state_valid(q, obstacles):
                return False
        return True

    def _ik(self, start, target, obstacles, rng):
        if (self.robot_model is None and _distance(target, self.config['base_position_m']) >
                sum(self.config['link_lengths_m']) + self.config['ik_tolerance_m']):
            raise _PlanningFailure('cartesian_goal_outside_reach')
        lower = self.config['joint_lower_limits_rad']
        upper = self.config['joint_upper_limits_rad']
        damping2 = self.config['ik_damping']**2
        for restart in range(self.config['ik_restarts']):
            self._count('ik_restarts')
            q = list(start) if restart == 0 else [rng.uniform(lo, hi) for lo, hi in zip(lower, upper)]
            for _ in range(self.config['ik_max_iterations']):
                self._budget()
                self._count('ik_iterations')
                fk = self.forward_kinematics(q)
                endpoint = fk['end_effector_position_m']
                error = _subtract(target, endpoint)
                if _norm(error) <= self.config['ik_tolerance_m']:
                    if self._state_valid(q, obstacles):
                        return q
                    break
                columns = fk.get('position_jacobian_columns')
                if columns is None:
                    columns = [_cross(axis, _subtract(endpoint, origin))
                               for axis, origin in zip(fk['joint_axes_world'], fk['joint_origins_m'])]
                jacobian = [[column[row] for column in columns] for row in range(3)]
                normal = [[_dot(jacobian[row], jacobian[col]) + (damping2 if row == col else 0.0)
                           for col in range(3)] for row in range(3)]
                solved = _solve3(normal, error)
                delta = [_dot(column, solved) for column in columns]
                length = _norm(delta)
                if length < 1e-10:
                    # Escape a singular straight-arm seed without a timing loop.
                    delta = [rng.uniform(-0.05, 0.05) for _ in q]
                    length = _norm(delta)
                factor = min(1.0, self.config['ik_step_limit_rad'] / max(length, 1e-15))
                q = [min(hi, max(lo, value + factor * d)) for value, d, lo, hi in zip(q, delta, lower, upper)]
        raise _PlanningFailure('cartesian_inverse_kinematics_failed')

    @staticmethod
    def _tree_path(tree, index):
        path = []
        while index is not None:
            q, index = tree[index]
            path.append(q)
        return list(reversed(path))

    def _extend(self, tree, target, obstacles):
        self._budget()
        if self.counters.get('rrt_nodes', 0) >= self.config['rrt_max_nodes']:
            raise _PlanningFailure('rrt_node_limit')
        index = min(range(len(tree)), key=lambda i: _distance(tree[i][0], target))
        nearest = tree[index][0]
        distance = _distance(nearest, target)
        if distance < 1e-12:
            return 'reached', index
        factor = min(1.0, self.config['rrt_step_size_rad'] / distance)
        candidate = list(target) if factor == 1.0 else [x + factor * (y - x) for x, y in zip(nearest, target)]
        if not self._edge_valid(nearest, candidate, obstacles):
            return 'trapped', index
        tree.append((candidate, index))
        self._count('rrt_nodes')
        return ('reached' if factor == 1.0 else 'advanced'), len(tree) - 1

    def _search(self, start, goal, obstacles, rng):
        if self._edge_valid(start, goal, obstacles):
            self.counters['direct_edge_valid'] = True
            return [list(start), list(goal)]
        self.counters['direct_edge_valid'] = False
        a, b = [(list(start), None)], [(list(goal), None)]
        self.counters['rrt_nodes'] = 2
        a_is_start = True
        lower, upper = self.config['joint_lower_limits_rad'], self.config['joint_upper_limits_rad']
        for _ in range(self.config['rrt_max_iterations']):
            self._budget()
            self._count('rrt_iterations')
            sample = b[0][0] if rng.random() < self.config['rrt_goal_bias'] else [
                rng.uniform(lo, hi) for lo, hi in zip(lower, upper)]
            status, a_index = self._extend(a, sample, obstacles)
            if status != 'trapped':
                while True:
                    status, b_index = self._extend(b, a[a_index][0], obstacles)
                    if status != 'advanced':
                        break
                if status == 'reached':
                    path_a, path_b = self._tree_path(a, a_index), self._tree_path(b, b_index)
                    return (path_a + list(reversed(path_b))[1:] if a_is_start else
                            path_b + list(reversed(path_a))[1:])
            a, b = b, a
            a_is_start = not a_is_start
        raise _PlanningFailure('rrt_iteration_limit')

    def _shortcut(self, path, obstacles, rng):
        path = [list(q) for q in path]
        for _ in range(self.config['shortcut_attempts']):
            self._budget()
            if len(path) <= 2:
                break
            self._count('shortcut_attempts')
            a, b = sorted(rng.sample(range(len(path)), 2))
            if b <= a + 1:
                continue
            if self._edge_valid(path[a], path[b], obstacles):
                path[a + 1:b] = []
                self._count('shortcuts_accepted')
        return path

    def _parameterize(self, path):
        vmax = self.config['joint_velocity_limits_rad_s']
        amax = self.config['joint_acceleration_limits_rad_s2']
        positions, velocities, accelerations, times = [list(path[0])], [[0.0] * self.dof], [[0.0] * self.dof], [0.0]
        accumulated = 0.0
        for a, b in zip(path[:-1], path[1:]):
            self._budget()
            delta = _subtract(b, a)
            if max(abs(x) for x in delta) == 0.0:
                continue
            # Exact peak derivatives of s(u)=10u^3-15u^4+6u^5:
            # max s'=15/8; max |s''|=10/sqrt(3). Each segment stops
            # with zero velocity/acceleration, giving a C2 piecewise curve.
            duration = max(max(1.875 * abs(d) / limit for d, limit in zip(delta, vmax)),
                           max(math.sqrt((10 / math.sqrt(3)) * abs(d) / limit)
                               for d, limit in zip(delta, amax)), 0.001) * 1.001
            samples = max(1, math.ceil(duration / self.config['trajectory_sample_period_s']),
                          math.ceil(1.875 * max(abs(d) for d in delta) /
                                    self.config['collision_check_step_rad']))
            if len(positions) + samples > self.config['max_output_waypoints']:
                raise _PlanningFailure('trajectory_waypoint_limit')
            for index in range(1, samples + 1):
                if index % 32 == 0:
                    self._budget()
                u = index / samples
                scale = 10*u**3 - 15*u**4 + 6*u**5
                dscale = (30*u**2 - 60*u**3 + 30*u**4) / duration
                ddscale = (60*u - 180*u**2 + 120*u**3) / duration**2
                positions.append(list(b) if index == samples else [x + scale*d for x, d in zip(a, delta)])
                velocities.append([dscale*d for d in delta])
                accelerations.append([ddscale*d for d in delta])
                times.append(accumulated + duration*u)
            accumulated += duration
        return positions, velocities, accelerations, times

    def _validate_output(self, data, start, goal, obstacles):
        positions, velocities, accelerations, times = data
        if positions[0] != start or positions[-1] != goal:
            raise _PlanningFailure('trajectory_endpoint_validation_failed')
        vmax = self.config['joint_velocity_limits_rad_s']
        amax = self.config['joint_acceleration_limits_rad_s2']
        for index, (q, dq, ddq) in enumerate(zip(positions, velocities, accelerations)):
            self._budget()
            if not self._state_valid(q, obstacles):
                raise _PlanningFailure('trajectory_collision_validation_failed')
            if any(abs(v) > limit * (1 + 1e-9) for v, limit in zip(dq, vmax)):
                raise _PlanningFailure('trajectory_velocity_validation_failed')
            if any(abs(a) > limit * (1 + 1e-9) for a, limit in zip(ddq, amax)):
                raise _PlanningFailure('trajectory_acceleration_validation_failed')
            if index:
                if times[index] <= times[index - 1]:
                    raise _PlanningFailure('trajectory_time_validation_failed')
                if not self._edge_valid(positions[index - 1], q, obstacles):
                    raise _PlanningFailure('trajectory_edge_validation_failed')

    def plan(self, planning):
        """Compute the full trajectory, returning explicit failure diagnostics.

        Phase timings use a monotonic performance counter. They measure real
        computations on the executing CPU; they do not measure CUDA/cuRobo.
        The calling executor should time this method to include orchestration.
        """
        self.counters = {'fk_calls': 0, 'collision_checks': 0, 'edge_checks': 0,
                         'ik_iterations': 0, 'ik_restarts': 0, 'rrt_iterations': 0,
                         'rrt_nodes': 0, 'shortcut_attempts': 0, 'shortcuts_accepted': 0}
        self._deadline_ns = time.perf_counter_ns() + int(self.config['planning_timeout_s'] * 1e9)
        phases = {name: 0.0 for name in ('ik', 'search', 'smoothing', 'time_parameterization', 'validation')}
        is_urdf = self.robot_model is not None
        model_metadata = deepcopy(self.robot_model.metadata) if is_urdf else {}
        result = {'success': False,
                  'planner_id': 'urdf_rrt_connect_quintic' if is_urdf else 'synthetic_rrt_connect_quintic',
                  'robot_model_id': self.config['robot_model_id'], 'compute_backend': 'cpu_python',
                  'robot_model_is_synthetic': not is_urdf,
                  'robot_model_metadata': model_metadata,
                  'dof': self.dof, 'joint_names': list(self.joint_names),
                  'joint_types': list(self.joint_types),
                  'joint_position_units': list(self.joint_position_units),
                  'units': {'positions': list(self.joint_position_units),
                            'velocities': [unit + '/s' for unit in self.joint_position_units],
                            'accelerations': [unit + '/s^2' for unit in self.joint_position_units],
                            'time_from_start_s': 's'},
                  'collision_model': ('urdf_primitives_meshes_and_reported_proxies_vs_environment_spheres'
                                      if is_urdf else 'sampled_rounded_links_vs_environment_spheres'),
                  'collision_model_is_approximate': (model_metadata.get('collision_model_is_approximate', True)
                                                      if is_urdf else True),
                  'self_collision_checked': False, 'phases_ms': phases,
                  'positions': [], 'velocities': [], 'accelerations': [], 'time_from_start_s': [],
                  'goal_error_m': None, 'trajectory_duration_s': None,
                  'path_length_rad': None, 'path_length_joint_space': None,
                  'path_length_metric': 'euclidean_in_configured_joint_coordinates',
                  'output_waypoint_count': 0}
        phase = 'validation'
        began = time.perf_counter_ns()

        def begin(name):
            nonlocal phase, began
            phases[phase] += (time.perf_counter_ns() - began) / 1e6
            phase, began = name, time.perf_counter_ns()

        try:
            request = self.validate_planning(planning)
            start, obstacles = request['start_joint_positions'], request['obstacles']
            rng = random.Random(request['seed'])
            if not self._within_limits(start):
                raise _PlanningFailure('start_joint_limits')
            if not self._state_valid(start, obstacles):
                raise _PlanningFailure('start_in_collision')
            begin('ik')
            if 'goal_joint_positions' in request:
                goal = request['goal_joint_positions']
            else:
                goal = self._ik(start, request['goal_position_m'], obstacles, rng)
            begin('validation')
            if not self._within_limits(goal):
                raise _PlanningFailure('goal_joint_limits')
            if not self._state_valid(goal, obstacles):
                raise _PlanningFailure('goal_in_collision')
            result['resolved_goal_joint_positions'] = list(goal)
            target = request.get('goal_position_m')
            endpoint = self.forward_kinematics(goal)['end_effector_position_m']
            result['resolved_goal_position_m'] = endpoint
            result['goal_error_m'] = _distance(endpoint, target) if target is not None else 0.0
            begin('search')
            path = self._search(start, goal, obstacles, rng)
            result['raw_path_waypoint_count'] = len(path)
            begin('smoothing')
            path = self._shortcut(path, obstacles, rng)
            result['path_waypoint_count'] = len(path)
            result['path_length_joint_space'] = sum(_distance(a, b) for a, b in zip(path[:-1], path[1:]))
            if all(unit == 'rad' for unit in self.joint_position_units):
                result['path_length_rad'] = result['path_length_joint_space']
            begin('time_parameterization')
            trajectory = self._parameterize(path)
            begin('validation')
            self._validate_output(trajectory, start, goal, obstacles)
            result.update(success=True, positions=trajectory[0], velocities=trajectory[1],
                          accelerations=trajectory[2], time_from_start_s=trajectory[3],
                          output_waypoint_count=len(trajectory[0]), trajectory_duration_s=trajectory[3][-1])
        except (ValueError, _PlanningFailure) as error:
            result['failure_reason'] = str(error)
        finally:
            phases[phase] += (time.perf_counter_ns() - began) / 1e6
            result['counters'] = dict(self.counters)
            self._deadline_ns = None
        return result
