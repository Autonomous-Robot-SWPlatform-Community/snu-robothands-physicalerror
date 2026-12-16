"""ROS-independent URDF kinematics and environment-sphere collision queries.

Actual URDF transforms and primitive dimensions are preserved. Missing or
unsupported collision meshes require an explicit ``proxy`` policy; their
rounded skeleton approximation is reported separately from exact primitives.
The ``bounds`` policy instead encloses every finite scaled OBJ vertex in a
mesh-frame AABB, transformed by the URDF collision origin. It requires the mesh
file, tolerates open surfaces, and reports conservative geometry approximation.
The model does not check self collision, attached objects, or dynamics.
"""

from collections import Counter
from copy import deepcopy
from functools import lru_cache
import math
from pathlib import Path
import xml.etree.ElementTree as ET


def _number(value, name, low=None):
    if isinstance(value, bool):
        raise ValueError(name + ' must be finite')
    try:
        value = float(value)
    except (ValueError, TypeError, OverflowError):
        raise ValueError(name + ' must be finite') from None
    if not math.isfinite(value) or (low is not None and value < low):
        raise ValueError(name + ' is outside its finite permitted range')
    return value


def _vector(value, name, length=3):
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ValueError('{} must contain {} values'.format(name, length))
    return [_number(item, name) for item in value]


def _attribute_vector(node, name, default):
    raw = default if node is None else node.get(name, default)
    return _vector(raw.split(), name)


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _add(a, b):
    return [x + y for x, y in zip(a, b)]


def _sub(a, b):
    return [x - y for x, y in zip(a, b)]


def _scale(a, factor):
    return [x * factor for x in a]


def _cross(a, b):
    return [a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]]


def _matvec(matrix, vector):
    return [_dot(row, vector) for row in matrix]


def _transpose(matrix):
    return [list(row) for row in zip(*matrix)]


def _matmul(a, b):
    return [[sum(a[i][k]*b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def _identity():
    return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def _rotation(axis, angle):
    x, y, z = axis
    c, s, d = math.cos(angle), math.sin(angle), 1 - math.cos(angle)
    return [[c+x*x*d, x*y*d-z*s, x*z*d+y*s],
            [y*x*d+z*s, c+y*y*d, y*z*d-x*s],
            [z*x*d-y*s, z*y*d+x*s, c+z*z*d]]


def _origin(node):
    xyz = _attribute_vector(node, 'xyz', '0 0 0')
    roll, pitch, yaw = _attribute_vector(node, 'rpy', '0 0 0')
    rotation = _matmul(_matmul(_rotation([0, 0, 1], yaw), _rotation([0, 1, 0], pitch)),
                      _rotation([1, 0, 0], roll))
    return rotation, xyz


def _segment_distance2(point, a, b):
    delta = _sub(b, a)
    denominator = _dot(delta, delta)
    u = 0.0 if denominator <= 1e-24 else max(0.0, min(1.0, _dot(_sub(point, a), delta) / denominator))
    residual = _sub(point, _add(a, _scale(delta, u)))
    return _dot(residual, residual)


def _triangle_distance2(point, a, b, c):
    """Closest point on a triangle, including edge/vertex Voronoi regions."""
    ab, ac, ap = _sub(b, a), _sub(c, a), _sub(point, a)
    d1, d2 = _dot(ab, ap), _dot(ac, ap)
    if d1 <= 0 and d2 <= 0:
        return _dot(ap, ap)
    bp = _sub(point, b)
    d3, d4 = _dot(ab, bp), _dot(ac, bp)
    if d3 >= 0 and d4 <= d3:
        return _dot(bp, bp)
    vc = d1*d4 - d3*d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        return _segment_distance2(point, a, b)
    cp = _sub(point, c)
    d5, d6 = _dot(ab, cp), _dot(ac, cp)
    if d6 >= 0 and d5 <= d6:
        return _dot(cp, cp)
    vb = d5*d2 - d1*d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        return _segment_distance2(point, a, c)
    va = d3*d6 - d5*d4
    if va <= 0 and d4-d3 >= 0 and d5-d6 >= 0:
        return _segment_distance2(point, b, c)
    denominator = va + vb + vc
    if abs(denominator) < 1e-24:
        return min(_segment_distance2(point, a, b), _segment_distance2(point, b, c),
                   _segment_distance2(point, c, a))
    nearest = _add(a, _add(_scale(ab, vb / denominator), _scale(ac, vc / denominator)))
    residual = _sub(point, nearest)
    return _dot(residual, residual)


def _ray_triangle_distance(origin, direction, a, b, c):
    edge1, edge2 = _sub(b, a), _sub(c, a)
    h = _cross(direction, edge2)
    determinant = _dot(edge1, h)
    if abs(determinant) < 1e-12:
        return None
    inv = 1.0 / determinant
    s = _sub(origin, a)
    u = inv * _dot(s, h)
    if u < -1e-10 or u > 1 + 1e-10:
        return None
    q = _cross(s, edge1)
    v = inv * _dot(direction, q)
    if v < -1e-10 or u + v > 1 + 1e-10:
        return None
    distance = inv * _dot(edge2, q)
    return distance if distance > 1e-10 else None


def _load_obj(path, scale):
    """Read a bounded, closed OBJ triangle surface; no executable asset code."""
    if path.suffix.lower() != '.obj':
        raise ValueError('only OBJ collision meshes are supported without external dependencies')
    if path.stat().st_size > 30 * 1024 * 1024:
        raise ValueError('collision OBJ exceeds the 30 MiB parser limit')
    vertices, triangles = [], []
    with path.open(encoding='utf-8-sig') as stream:
        for line in stream:
            fields = line.split('#', 1)[0].split()
            if not fields:
                continue
            if fields[0] == 'v':
                if len(fields) < 4 or len(vertices) >= 200000:
                    raise ValueError('invalid or excessive OBJ vertices')
                v = [_number(x, 'OBJ vertex') for x in fields[1:4]]
                if len(fields) == 5:
                    w = _number(fields[4], 'OBJ homogeneous vertex')
                    if w == 0:
                        raise ValueError('OBJ homogeneous vertex has zero weight')
                    v = _scale(v, 1.0 / w)
                vertices.append([x*s for x, s in zip(v, scale)])
            elif fields[0] == 'f':
                if len(fields) < 4 or len(fields) > 66:
                    raise ValueError('OBJ face must contain 3..64 vertices')
                face = []
                for token in fields[1:]:
                    try:
                        index = int(token.split('/')[0])
                    except ValueError:
                        raise ValueError('invalid OBJ face index') from None
                    index = index - 1 if index > 0 else len(vertices) + index
                    if index < 0 or index >= len(vertices):
                        raise ValueError('OBJ face index is outside vertex data')
                    face.append(index)
                # Triangulate planar convex polygons; reject concave surfaces
                # rather than silently changing their occupied region.
                if len(face) > 3:
                    normal = _cross(_sub(vertices[face[1]], vertices[face[0]]),
                                    _sub(vertices[face[2]], vertices[face[0]]))
                    signs = []
                    norm = math.sqrt(_dot(normal, normal))
                    if norm < 1e-12:
                        raise ValueError('degenerate OBJ polygon')
                    for i in range(len(face)):
                        a, b, c = (vertices[face[k % len(face)]] for k in (i, i+1, i+2))
                        if abs(_dot(_sub(a, vertices[face[0]]), normal)) > 1e-7 * norm:
                            raise ValueError('nonplanar OBJ polygon')
                        signs.append(_dot(_cross(_sub(b, a), _sub(c, b)), normal))
                    if min(signs) < -1e-12 and max(signs) > 1e-12:
                        raise ValueError('concave OBJ polygon requires explicit triangulation')
                triangles.extend((face[0], face[i], face[i+1]) for i in range(1, len(face)-1))
                if len(triangles) > 300000:
                    raise ValueError('collision OBJ exceeds the triangle count limit')
    if not vertices or not triangles:
        raise ValueError('collision OBJ has no triangle geometry')
    edges = Counter(tuple(sorted((a, b))) for triangle in triangles
                    for a, b in zip(triangle, (triangle[1], triangle[2], triangle[0])))
    if any(count != 2 for count in edges.values()):
        raise ValueError('collision OBJ is not closed by triangle-edge multiplicity')
    bounds = ([min(v[i] for v in vertices) for i in range(3)],
              [max(v[i] for v in vertices) for i in range(3)])
    return {'triangles': [(vertices[a], vertices[b], vertices[c]) for a, b, c in triangles],
            'bounds': bounds}


@lru_cache(maxsize=256)
def _cached_obj_vertex_bounds(resolved_path, modified_ns, file_size, scale):
    """Immutable cache keyed by source identity and scale, shared by model loads.

    Faces are deliberately not parsed or triangulated. The enclosure therefore
    covers declared mesh vertices and their polygon/triangle convex combinations,
    without making any closed-surface, interior, or original-CAD fidelity claim.
    """
    path = Path(resolved_path)
    if path.suffix.lower() != '.obj':
        raise ValueError('bounds collision mesh policy requires an OBJ mesh')
    if file_size > 256 * 1024 * 1024:
        raise ValueError('collision OBJ exceeds the 256 MiB vertex-bounds parser limit')
    lower, upper, count = [math.inf] * 3, [-math.inf] * 3, 0
    with path.open(encoding='utf-8-sig') as stream:
        for line in stream:
            stripped = line.lstrip()
            # Ignore even very large face records without tokenizing them.
            if len(stripped) < 2 or stripped[0] != 'v' or not stripped[1].isspace():
                continue
            fields = stripped.split('#', 1)[0].split()
            if len(fields) < 4 or count >= 2000000:
                raise ValueError('invalid or excessive OBJ vertices for bounds policy')
            vertex = [_number(value, 'OBJ vertex') for value in fields[1:4]]
            if len(fields) == 5:
                weight = _number(fields[4], 'OBJ homogeneous vertex')
                if weight == 0:
                    raise ValueError('OBJ homogeneous vertex has zero weight')
                vertex = [_number(value / weight, 'OBJ homogeneous vertex') for value in vertex]
            vertex = [_number(value * factor, 'scaled OBJ vertex') for value, factor in zip(vertex, scale)]
            for axis, value in enumerate(vertex):
                lower[axis] = min(lower[axis], value)
                upper[axis] = max(upper[axis], value)
            count += 1
    if count == 0:
        raise ValueError('collision OBJ has no vertex geometry for bounds policy')
    after = path.stat()
    if (after.st_mtime_ns, after.st_size) != (modified_ns, file_size):
        raise ValueError('collision OBJ changed while computing vertex bounds')
    return tuple(lower), tuple(upper), count


def _load_obj_vertex_bounds(path, scale):
    path = path.resolve()
    stat = path.stat()
    lower, upper, count = _cached_obj_vertex_bounds(
        str(path), stat.st_mtime_ns, stat.st_size, tuple(scale))
    center = [_number(lo * 0.5 + hi * 0.5, 'mesh bounds center') for lo, hi in zip(lower, upper)]
    half_size = [_number(hi * 0.5 - lo * 0.5, 'mesh bounds half size') for lo, hi in zip(lower, upper)]
    # Roundoff in centering and rigid transforms should not shrink the enclosure.
    padding = [max(1e-12, abs(mid) * 1e-14, half * 1e-14) for mid, half in zip(center, half_size)]
    half_size = [_number(half + extra, 'padded mesh bounds half size') for half, extra in zip(half_size, padding)]
    return {'lower': list(lower), 'upper': list(upper), 'center': center,
            'half_size': half_size, 'numerical_padding_m': padding, 'vertex_count': count,
            'resolved_path': str(path), 'modified_ns': stat.st_mtime_ns, 'size_bytes': stat.st_size}


def _mesh_sphere_collision(mesh, center, radius):
    lower, upper = mesh['bounds']
    residual = [max(lo-x, 0.0, x-hi) for x, lo, hi in zip(center, lower, upper)]
    if _dot(residual, residual) > radius * radius:
        return False
    radius2 = radius * radius
    triangles = mesh['triangles']
    if any(_triangle_distance2(center, *triangle) <= radius2 for triangle in triangles):
        return True
    # A sphere fully inside a closed mesh need not touch the triangle surface.
    direction = [1.0, 0.17320508075688773, 0.31783724519578227]
    hits = sorted(distance for triangle in triangles
                  for distance in [_ray_triangle_distance(center, direction, *triangle)]
                  if distance is not None)
    unique = []
    for distance in hits:
        if not unique or abs(distance - unique[-1]) > 1e-8 * max(1.0, abs(distance)):
            unique.append(distance)
    return len(unique) % 2 == 1


class UrdfRobotModel:
    """A named-joint model with all nonplanned movable joints explicitly locked."""

    def __init__(self, path, active_joint_names, end_effector_link,
                 base_link='etri_dualarm_robot', locked_joint_positions=None,
                 mesh_proxy_radius_m=0.035, collision_mesh_policy='proxy'):
        self.path = Path(path).expanduser().resolve()
        if self.path.stat().st_size > 10 * 1024 * 1024:
            raise ValueError('URDF exceeds the 10 MiB parser limit')
        self.mesh_proxy_radius_m = _number(mesh_proxy_radius_m, 'mesh_proxy_radius_m', 0.000001)
        if self.mesh_proxy_radius_m > 10.0:
            raise ValueError('mesh_proxy_radius_m exceeds 10 m')
        if collision_mesh_policy not in ('proxy', 'strict', 'bounds'):
            raise ValueError('collision_mesh_policy must be proxy, strict, or bounds')
        self.collision_mesh_policy = collision_mesh_policy
        document = ET.parse(self.path).getroot()
        if document.tag != 'robot':
            raise ValueError('expected a URDF robot element')
        links = document.findall('link')
        names = [link.get('name') for link in links]
        if not names or len(names) > 1000 or any(not isinstance(name, str) or not name for name in names):
            raise ValueError('URDF must have 1..1000 named links')
        if len(set(names)) != len(names):
            raise ValueError('URDF has duplicate link names')
        self._links = {link.get('name'): link for link in links}
        self._by_child, self._by_joint, self._children = {}, {}, {name: [] for name in names}
        raw_joints = []
        for element in document.findall('joint'):
            name, kind = element.get('name'), element.get('type')
            if not name or name in self._by_joint:
                raise ValueError('URDF has missing or duplicate joint names')
            if kind not in ('fixed', 'revolute', 'continuous', 'prismatic'):
                raise ValueError('unsupported URDF joint type: ' + str(kind))
            if element.find('mimic') is not None:
                raise ValueError('mimic joints require an explicit coupled-coordinate model')
            parent_element, child_element = element.find('parent'), element.find('child')
            if parent_element is None or child_element is None:
                raise ValueError('URDF joint requires parent and child')
            parent, child = parent_element.get('link'), child_element.get('link')
            if parent not in self._links or child not in self._links or child in self._by_child:
                raise ValueError('URDF joint has unknown links or multiple parents')
            axis = _attribute_vector(element.find('axis'), 'xyz', '1 0 0')
            norm = math.sqrt(_dot(axis, axis))
            if norm <= 1e-12:
                raise ValueError('URDF joint has a zero axis')
            axis = _scale(axis, 1.0 / norm)
            limits = element.find('limit')
            lower = upper = velocity = None
            if kind in ('revolute', 'prismatic'):
                if limits is None or 'lower' not in limits.attrib or 'upper' not in limits.attrib:
                    raise ValueError('bounded URDF joint is missing position limits: ' + name)
                lower, upper = _number(limits.get('lower'), name), _number(limits.get('upper'), name)
                if lower > upper:
                    raise ValueError('invalid lower/upper URDF limits: ' + name)
            if limits is not None and limits.get('velocity') is not None:
                velocity = _number(limits.get('velocity'), 'URDF velocity', 0.0)
                if velocity == 0:
                    raise ValueError('URDF movable velocity must be positive')
            rotation, position = _origin(element.find('origin'))
            joint = {'name': name, 'kind': kind, 'parent': parent, 'child': child,
                     'origin_rotation': rotation, 'origin_position': position, 'axis': axis,
                     'lower': lower, 'upper': upper, 'velocity': velocity}
            raw_joints.append(joint)
            self._by_joint[name] = joint
            self._by_child[child] = joint
            self._children[parent].append(joint)
        roots = set(names) - set(self._by_child)
        if len(roots) != 1:
            raise ValueError('URDF must form a tree with exactly one root')
        self.root_link = roots.pop()
        self._joints = []
        ready, seen = [self.root_link], {self.root_link}
        while ready:
            parent = ready.pop(0)
            for joint in self._children[parent]:
                if joint['child'] in seen:
                    raise ValueError('URDF contains a cycle')
                self._joints.append(joint)
                seen.add(joint['child'])
                ready.append(joint['child'])
        if seen != set(names):
            raise ValueError('URDF contains disconnected or cyclic links')
        if end_effector_link not in self._links or base_link not in self._links:
            raise ValueError('end_effector_link and base_link must name URDF links')
        self.end_effector_link, self.base_link = end_effector_link, base_link
        if (not isinstance(active_joint_names, (list, tuple)) or not active_joint_names
                or len(active_joint_names) > 128
                or any(not isinstance(name, str) or not name for name in active_joint_names)
                or len(set(active_joint_names)) != len(active_joint_names)):
            raise ValueError('active_joint_names must contain 1..128 unique joint names')
        for name in active_joint_names:
            if name not in self._by_joint or self._by_joint[name]['kind'] == 'fixed':
                raise ValueError('active joint is unknown or fixed: ' + str(name))
        self.joint_names = list(active_joint_names)
        self.dof = len(self.joint_names)
        self.joint_types = [self._by_joint[name]['kind'] for name in self.joint_names]
        self.joint_limits = [(self._by_joint[name]['lower'], self._by_joint[name]['upper'])
                             for name in self.joint_names]
        self.velocity_limits = [self._by_joint[name]['velocity'] for name in self.joint_names]
        movable = {name for name, joint in self._by_joint.items() if joint['kind'] != 'fixed'}
        if locked_joint_positions is None:
            locked_joint_positions = {}
        if not isinstance(locked_joint_positions, dict):
            raise ValueError('locked_joint_positions must be an object keyed by joint name')
        expected = movable - set(self.joint_names)
        if set(locked_joint_positions) != expected:
            missing, extra = expected - set(locked_joint_positions), set(locked_joint_positions) - expected
            raise ValueError('supply exactly all inactive movable joint locks; missing={}, extra={}'.format(
                sorted(missing), sorted(extra)))
        self.locked_joint_positions = {name: _number(value, name)
                                       for name, value in locked_joint_positions.items()}
        for name, value in self.locked_joint_positions.items():
            joint = self._by_joint[name]
            if ((joint['lower'] is not None and value < joint['lower'] - 1e-10)
                    or (joint['upper'] is not None and value > joint['upper'] + 1e-10)):
                raise ValueError('locked joint violates URDF limits: ' + name)
        self._ee_ancestors = self._ancestor_joints(self.end_effector_link)
        self._base_ancestors = self._ancestor_joints(self.base_link)
        self._ee_chain = [self.end_effector_link]
        while self._ee_chain[-1] in self._by_child:
            self._ee_chain.append(self._by_child[self._ee_chain[-1]]['parent'])
        self._ee_chain.reverse()
        self._shapes = []
        primitive_counts, missing_meshes, unsupported_meshes, proxies = Counter(), [], [], []
        enclosing_bounds = []
        exact_meshes = 0
        for link_name, link in self._links.items():
            for collision in link.findall('collision'):
                geometry = collision.find('geometry')
                if geometry is None or len(geometry) != 1:
                    raise ValueError('collision geometry must contain exactly one shape')
                element = geometry[0]
                kind = element.tag
                rotation, position = _origin(collision.find('origin'))
                shape = {'link': link_name, 'kind': kind, 'rotation': rotation, 'position': position}
                if kind == 'sphere':
                    shape['radius'] = _number(element.get('radius'), 'sphere radius', 0.000001)
                elif kind == 'box':
                    size = _attribute_vector(element, 'size', '')
                    if any(value <= 0 for value in size):
                        raise ValueError('collision box sizes must be positive')
                    shape['half_size'] = _scale(size, 0.5)
                elif kind == 'cylinder':
                    shape['radius'] = _number(element.get('radius'), 'cylinder radius', 0.000001)
                    shape['half_length'] = _number(element.get('length'), 'cylinder length', 0.000001) / 2
                elif kind == 'mesh':
                    reference = element.get('filename')
                    if not isinstance(reference, str) or not reference:
                        raise ValueError('collision mesh is missing filename')
                    scale = _attribute_vector(element, 'scale', '1 1 1')
                    if any(abs(value) < 1e-12 for value in scale):
                        raise ValueError('collision mesh scale must be nonzero')
                    mesh_path = self._mesh_path(reference)
                    reason = None
                    if mesh_path is None or not mesh_path.is_file():
                        missing_meshes.append(reference)
                        reason = 'missing_mesh'
                    else:
                        try:
                            if collision_mesh_policy == 'bounds':
                                bounds = _load_obj_vertex_bounds(mesh_path, scale)
                                shape['kind'] = 'box'
                                shape['half_size'] = bounds['half_size']
                                shape['position'] = _add(position, _matvec(rotation, bounds['center']))
                                enclosing_bounds.append({'link': link_name, 'reference': reference,
                                                         'scale': list(scale), **bounds})
                            else:
                                shape['mesh'] = _load_obj(mesh_path, scale)
                                exact_meshes += 1
                        except (ValueError, OSError, UnicodeError) as error:
                            unsupported_meshes.append({'reference': reference, 'reason': str(error)})
                            reason = 'unsupported_mesh'
                    if reason:
                        if collision_mesh_policy in ('strict', 'bounds'):
                            raise ValueError('{} collision mesh policy refuses {}: {}'.format(
                                collision_mesh_policy, reason, reference))
                        shape['kind'] = 'skeleton_proxy'
                        proxies.append({'link': link_name, 'reference': reference, 'reason': reason})
                else:
                    raise ValueError('unsupported collision shape: ' + str(kind))
                if kind != 'mesh':
                    primitive_counts[kind] += 1
                self._shapes.append(shape)
        self.collision_report = {
            'collision_geometry_count': len(self._shapes),
            'exact_primitive_geometry_count': sum(primitive_counts.values()),
            'primitive_geometry_counts': dict(primitive_counts),
            'exact_obj_mesh_geometry_count': exact_meshes,
            'mesh_enclosing_bounds_count': len(enclosing_bounds),
            'mesh_enclosing_bounds': enclosing_bounds,
            'mesh_enclosing_bounds_method': 'scaled_OBJ_vertex_AABB_transformed_by_URDF_collision_origin',
            'mesh_enclosing_bounds_coverage': 'declared_OBJ_vertices_and_linear_faces_only_not_original_CAD_or_physical_geometry',
            'missing_mesh_references': sorted(set(missing_meshes)),
            'unsupported_mesh_references': unsupported_meshes,
            'mesh_proxy_geometry_count': len(proxies), 'mesh_proxies': proxies,
            'collision_geometry_approximate': bool(proxies or enclosing_bounds),
            'collision_model_is_approximate': bool(proxies or enclosing_bounds),
            'collision_geometry_complete': not proxies,
            'missing_collision_geometry_count': len(missing_meshes),
            'collision_geometry_completeness_scope': 'declared_urdf_collision_elements_only',
            'collision_query_scope': 'all_declared_robot_shapes_including_locked_links_vs_environment_spheres',
            'links_without_declared_collision_geometry': [name for name, link in self._links.items()
                                                           if link.find('collision') is None],
            'collision_mesh_policy': collision_mesh_policy,
            'mesh_proxy_radius_m': self.mesh_proxy_radius_m,
            'mesh_proxy_method': 'rounded_link_origin_to_declared_child_joint_origin_segments',
            'self_collision_checked': False,
            'environment_geometry': 'spheres_only',
            'joint_path_collision_method': 'sampled_by_outer_planner',
        }
        self.metadata = {
            'robot_name': document.get('name', self.path.stem), 'kinematics_source': 'urdf',
            'robot_model_is_synthetic': False, 'urdf_path': str(self.path),
            'root_link': self.root_link, 'base_link': self.base_link,
            'end_effector_link': self.end_effector_link, 'active_dof': self.dof,
            'joint_count': len(self._joints), 'movable_joint_count': len(movable),
            'fixed_joint_count': len(self._joints) - len(movable), 'link_count': len(self._links),
            'active_joint_names': list(self.joint_names),
            'locked_joint_positions': dict(self.locked_joint_positions),
            'joint_types': list(self.joint_types),
            'joint_velocity_missing': [name for name, velocity in zip(self.joint_names, self.velocity_limits)
                                       if velocity is None],
            'joint_acceleration_limits_source': 'not_defined_by_urdf_requires_experiment_configuration',
        }
        self.metadata.update(deepcopy(self.collision_report))

    def _mesh_path(self, reference):
        if reference.startswith('package://'):
            suffix = reference[len('package://'):].split('/', 1)
            if len(suffix) != 2:
                return None
            # Explicit local layout only. No ROS package lookup or downloads.
            candidate = self.path.parent / suffix[1]
            return candidate.resolve()
        if '://' in reference:
            return None
        path = Path(reference)
        return path.resolve() if path.is_absolute() else (self.path.parent / path).resolve()

    def _ancestor_joints(self, link):
        names = set()
        while link in self._by_child:
            joint = self._by_child[link]
            names.add(joint['name'])
            link = joint['parent']
        return names

    def _values(self, q):
        q = _vector(q, 'joint_positions', self.dof)
        values = dict(self.locked_joint_positions)
        values.update(zip(self.joint_names, q))
        return q, values

    def _compute(self, q):
        _, values = self._values(q)
        transforms = {self.root_link: (_identity(), [0.0, 0.0, 0.0])}
        axes, origins = {}, {}
        for joint in self._joints:
            parent_rotation, parent_position = transforms[joint['parent']]
            before_rotation = _matmul(parent_rotation, joint['origin_rotation'])
            before_position = _add(parent_position, _matvec(parent_rotation, joint['origin_position']))
            axes[joint['name']] = _matvec(before_rotation, joint['axis'])
            origins[joint['name']] = list(before_position)
            rotation, position = before_rotation, before_position
            if joint['kind'] == 'prismatic':
                position = _add(position, _scale(axes[joint['name']], values[joint['name']]))
            elif joint['kind'] in ('revolute', 'continuous'):
                rotation = _matmul(rotation, _rotation(joint['axis'], values[joint['name']]))
            transforms[joint['child']] = rotation, position
        return transforms, axes, origins

    def transforms(self, q):
        world, _, _ = self._compute(q)
        base_rotation, base_position = world[self.base_link]
        inverse = _transpose(base_rotation)
        return {link: {'rotation_matrix': _matmul(inverse, rotation),
                       'position_m': _matvec(inverse, _sub(position, base_position))}
                for link, (rotation, position) in world.items()}

    def forward_kinematics(self, q):
        world, axes, origins = self._compute(q)
        base_rotation, base_position = world[self.base_link]
        inverse = _transpose(base_rotation)
        ee_position = world[self.end_effector_link][1]
        separation = _sub(ee_position, base_position)
        columns = []
        for name, kind in zip(self.joint_names, self.joint_types):
            axis, origin = axes[name], origins[name]
            velocity = [0.0, 0.0, 0.0]
            base_velocity = [0.0, 0.0, 0.0]
            base_angular = [0.0, 0.0, 0.0]
            if name in self._ee_ancestors:
                velocity = list(axis) if kind == 'prismatic' else _cross(axis, _sub(ee_position, origin))
            if name in self._base_ancestors:
                base_velocity = list(axis) if kind == 'prismatic' else _cross(axis, _sub(base_position, origin))
                if kind != 'prismatic':
                    base_angular = axis
            columns.append(_matvec(inverse, _sub(_sub(velocity, base_velocity),
                                                _cross(base_angular, separation))))
        return {
            'end_effector_position_m': _matvec(inverse, separation),
            'link_names': list(self._ee_chain),
            'link_points_m': [_matvec(inverse, _sub(world[link][1], base_position)) for link in self._ee_chain],
            'joint_axes_world': [_matvec(inverse, axes[name]) for name in self.joint_names],
            'joint_origins_m': [_matvec(inverse, _sub(origins[name], base_position)) for name in self.joint_names],
            'joint_types': list(self.joint_types),
            'position_jacobian_columns': columns,
        }

    def jacobian(self, q):
        return [list(row) for row in zip(*self.forward_kinematics(q)['position_jacobian_columns'])]

    position_jacobian = jacobian

    def collision_valid(self, q, obstacles):
        q, _ = self._values(q)
        for value, (lower, upper) in zip(q, self.joint_limits):
            if (lower is not None and value < lower - 1e-10) or (upper is not None and value > upper + 1e-10):
                return False
        if not isinstance(obstacles, (list, tuple)) or len(obstacles) > 128:
            raise ValueError('obstacles must contain at most 128 spheres')
        spheres = []
        for obstacle in obstacles:
            if not isinstance(obstacle, dict):
                raise ValueError('obstacle must be an object')
            spheres.append((_vector(obstacle.get('center_m'), 'obstacle center_m'),
                            _number(obstacle.get('radius_m'), 'obstacle radius_m', 0.0)))
        if not spheres:
            return True
        transforms = self.transforms(q)
        for shape in self._shapes:
            link = transforms[shape['link']]
            link_rotation, link_position = link['rotation_matrix'], link['position_m']
            if shape['kind'] == 'skeleton_proxy':
                endpoints = [_add(link_position, _matvec(link_rotation, joint['origin_position']))
                             for joint in self._children[shape['link']]]
                endpoints.append(_add(link_position, _matvec(link_rotation, shape['position'])))
                if not endpoints:
                    endpoints = [link_position]
                for center, radius in spheres:
                    if any(_segment_distance2(center, link_position, endpoint)
                           <= (radius + self.mesh_proxy_radius_m)**2 for endpoint in endpoints):
                        return False
                continue
            rotation = _matmul(link_rotation, shape['rotation'])
            position = _add(link_position, _matvec(link_rotation, shape['position']))
            inverse = _transpose(rotation)
            for center, radius in spheres:
                local = _matvec(inverse, _sub(center, position))
                if shape['kind'] == 'sphere':
                    if _dot(local, local) <= (shape['radius'] + radius)**2:
                        return False
                elif shape['kind'] == 'box':
                    residual = [max(abs(x)-half, 0.0) for x, half in zip(local, shape['half_size'])]
                    if _dot(residual, residual) <= radius*radius:
                        return False
                elif shape['kind'] == 'cylinder':
                    radial = max(math.hypot(local[0], local[1]) - shape['radius'], 0.0)
                    axial = max(abs(local[2]) - shape['half_length'], 0.0)
                    if radial*radial + axial*axial <= radius*radius:
                        return False
                elif _mesh_sphere_collision(shape['mesh'], local, radius):
                    return False
        return True
