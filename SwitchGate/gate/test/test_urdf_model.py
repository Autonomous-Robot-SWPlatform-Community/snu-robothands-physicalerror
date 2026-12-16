from pathlib import Path
import math
import tempfile
import unittest

from resource_admission_gate.urdf_model import UrdfRobotModel


KINEMATICS = '''<robot name="mixed">
<link name="base"/><link name="arm"/><link name="carriage"/><link name="tcp"/><link name="other"/>
<joint name="shoulder" type="revolute"><parent link="base"/><child link="arm"/>
<origin xyz=".4 -.2 .7" rpy=".2 -.1 .3"/><axis xyz="0 0 2"/>
<limit lower="-2" upper="2" velocity="2"/></joint>
<joint name="extension" type="prismatic"><parent link="arm"/><child link="carriage"/>
<origin xyz=".3 0 .1" rpy=".1 .2 -.4"/><axis xyz="1 1 0"/>
<limit lower="0" upper=".5" velocity=".2"/></joint>
<joint name="tool" type="fixed"><parent link="carriage"/><child link="tcp"/>
<origin xyz=".4 .2 .1" rpy=".1 .2 .3"/></joint>
<joint name="branch" type="continuous"><parent link="base"/><child link="other"/>
<origin xyz="0 1 0" rpy=".2 .1 0"/><axis xyz="0 1 0"/></joint>
</robot>'''


def geometry_robot(geometry, origin='', stationary_geometry=''):
    return '''<robot name="geometry"><link name="base">{stationary}</link>
<link name="body"><collision>{origin}<geometry>{geometry}</geometry></collision></link>
<link name="tip"/><joint name="j" type="continuous"><parent link="base"/>
<child link="body"/><axis xyz="0 0 1"/></joint>
<joint name="tip_fixed" type="fixed"><parent link="body"/><child link="tip"/>
<origin xyz="1 0 0"/></joint></robot>'''.format(
        stationary=stationary_geometry, origin=origin, geometry=geometry)


class UrdfFixture(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)

    def model(self, xml=KINEMATICS, names=('shoulder', 'extension'), end='tcp',
              base='base', locked=None, policy='proxy'):
        path = self.directory / 'robot.urdf'
        path.write_text(xml, encoding='utf-8')
        if locked is None:
            locked = {'branch': 0.3} if xml == KINEMATICS and 'branch' not in names else {}
        return UrdfRobotModel(path, list(names), end, base, locked,
                              collision_mesh_policy=policy)


class KinematicModelTests(UrdfFixture):
    def test_mixed_named_joints_limits_and_full_tree(self):
        model = self.model()
        self.assertEqual(model.dof, 2)
        self.assertEqual(model.joint_types, ['revolute', 'prismatic'])
        self.assertEqual(model.joint_limits, [(-2.0, 2.0), (0.0, 0.5)])
        self.assertEqual(model.velocity_limits, [2.0, 0.2])
        transforms = model.transforms([0.2, 0.1])
        self.assertEqual(set(transforms), {'base', 'arm', 'carriage', 'tcp', 'other'})
        self.assertEqual(transforms['base']['position_m'], [0.0, 0.0, 0.0])
        self.assertFalse(model.metadata['robot_model_is_synthetic'])
        self.assertEqual(model.metadata['movable_joint_count'], 3)
        self.assertFalse(model.metadata['self_collision_checked'])

    def assert_numeric_jacobian(self, model, q):
        fk = model.forward_kinematics(q)
        analytic = model.jacobian(q)
        self.assertEqual(len(analytic), 3)
        self.assertEqual(len(analytic[0]), model.dof)
        epsilon = 1e-6
        for joint in range(model.dof):
            moved = list(q)
            moved[joint] += epsilon
            endpoint = model.forward_kinematics(moved)['end_effector_position_m']
            for axis in range(3):
                numerical = (endpoint[axis] - fk['end_effector_position_m'][axis]) / epsilon
                self.assertAlmostEqual(analytic[axis][joint], numerical, delta=2e-6)

    def test_arbitrary_rpy_axes_fixed_tool_and_prismatic_jacobian(self):
        model = self.model(names=('extension', 'branch', 'shoulder'), locked={})
        self.assert_numeric_jacobian(model, [0.15, -0.2, 0.4])
        columns = model.forward_kinematics([0.15, -0.2, 0.4])['position_jacobian_columns']
        self.assertEqual(columns[1], [0.0, 0.0, 0.0])
        self.assertAlmostEqual(sum(value*value for value in columns[0]), 1.0)
        self.assertEqual(model.joint_limits[1], (None, None))
        self.assertIsNone(model.velocity_limits[1])

    def test_moving_base_cancels_ancestor_joint_motion(self):
        model = self.model(names=('shoulder', 'extension', 'branch'), base='arm', locked={})
        self.assert_numeric_jacobian(model, [0.3, 0.2, 0.1])
        column = model.forward_kinematics([0.3, 0.2, 0.1])['position_jacobian_columns'][0]
        self.assertLess(max(abs(value) for value in column), 1e-12)

    def test_base_on_another_branch_uses_relative_frame_derivative(self):
        model = self.model(names=('shoulder', 'extension', 'branch'), base='other', locked={})
        self.assert_numeric_jacobian(model, [0.3, 0.2, 0.1])
        column = model.forward_kinematics([0.3, 0.2, 0.1])['position_jacobian_columns'][2]
        self.assertGreater(sum(value*value for value in column), 0.01)

    def test_all_inactive_movable_states_must_be_explicit(self):
        with self.assertRaisesRegex(ValueError, 'inactive movable joint locks'):
            self.model(locked={})
        with self.assertRaisesRegex(ValueError, 'violates URDF limits'):
            self.model(names=('shoulder',), locked={'extension': 0.8, 'branch': 0.0})
        with self.assertRaises(ValueError):
            self.model(names=('shoulder', 'shoulder'), locked={'branch': 0.0, 'extension': 0.0})

    def test_invalid_joint_value_is_not_collision_free(self):
        model = self.model()
        self.assertFalse(model.collision_valid([0.0, 0.6], []))
        with self.assertRaises(ValueError):
            model.forward_kinematics([float('nan'), 0.0])


class CollisionGeometryTests(UrdfFixture):
    def geometry_model(self, geometry, origin='', stationary='', policy='proxy'):
        return self.model(geometry_robot(geometry, origin, stationary), names=('j',),
                          end='tip', locked={}, policy=policy)

    def valid(self, model, center, radius=0.03, q=0.0):
        return model.collision_valid([q], [{'center_m': center, 'radius_m': radius}])

    def test_sphere_geometry_and_declared_origin(self):
        model = self.geometry_model('<sphere radius=".2"/>', '<origin xyz="1 0 0"/>')
        self.assertFalse(self.valid(model, [1.0, 0.0, 0.22]))
        self.assertTrue(self.valid(model, [1.0, 0.0, 0.24]))
        self.assertFalse(self.valid(model, [0.0, 1.0, 0.0], q=math.pi/2))
        self.assertEqual(model.metadata['primitive_geometry_counts'], {'sphere': 1})
        self.assertFalse(model.metadata['collision_model_is_approximate'])

    def test_oriented_box_uses_its_rotation_not_axis_aligned_bounds(self):
        model = self.geometry_model('<box size="2 .2 .2"/>',
                                    '<origin xyz="1 0 0" rpy="0 0 .7853981633974483"/>')
        diagonal = 0.7 / math.sqrt(2)
        self.assertFalse(self.valid(model, [1+diagonal, diagonal, 0.0], 0.01))
        self.assertTrue(self.valid(model, [1+diagonal, -diagonal, 0.0], 0.01))

    def test_finite_cylinder_corner_distance_and_inside_volume(self):
        model = self.geometry_model('<cylinder radius=".2" length="1"/>')
        self.assertFalse(self.valid(model, [0.22, 0.0, 0.52]))
        self.assertTrue(self.valid(model, [0.23, 0.0, 0.53]))
        self.assertFalse(self.valid(model, [0.0, 0.0, 0.0], 0.001))

    def test_locked_stationary_links_are_collision_checked(self):
        stationary = '<collision><geometry><sphere radius=".2"/></geometry></collision>'
        model = self.geometry_model('<sphere radius=".05"/>', '<origin xyz="1 0 0"/>', stationary)
        self.assertFalse(self.valid(model, [0.0, 0.0, 0.0], 0.01))
        self.assertEqual(model.metadata['exact_primitive_geometry_count'], 2)

    def test_missing_mesh_proxy_and_strict_refusal_are_explicit(self):
        geometry = '<mesh filename="meshes/missing.obj"/>'
        model = self.geometry_model(geometry)
        self.assertTrue(model.metadata['collision_model_is_approximate'])
        self.assertFalse(model.metadata['collision_geometry_complete'])
        self.assertEqual(model.metadata['mesh_proxy_geometry_count'], 1)
        self.assertEqual(model.metadata['missing_mesh_references'], ['meshes/missing.obj'])
        self.assertFalse(self.valid(model, [0.5, 0.0, 0.0], 0.01))
        self.assertTrue(self.valid(model, [0.5, 0.0, 0.1], 0.01))
        with self.assertRaisesRegex(ValueError, 'strict collision mesh policy'):
            self.geometry_model(geometry, policy='strict')

    def test_closed_obj_mesh_surface_and_interior_are_checked(self):
        mesh = self.directory / 'tetra.obj'
        mesh.write_text('v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\n'
                        'f 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n', encoding='utf-8')
        model = self.geometry_model('<mesh filename="tetra.obj"/>', policy='strict')
        self.assertFalse(self.valid(model, [0.1, 0.1, 0.1], 0.01))  # Fully inside.
        self.assertTrue(self.valid(model, [0.8, 0.8, 0.8], 0.01))   # Inside AABB, outside tetrahedron.
        self.assertFalse(self.valid(model, [0.3, 0.3, 0.42], 0.03))
        self.assertEqual(model.metadata['exact_obj_mesh_geometry_count'], 1)
        self.assertTrue(model.metadata['collision_geometry_complete'])

    def test_open_obj_is_not_silently_used_as_solid_geometry(self):
        (self.directory / 'open.obj').write_text('v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n', encoding='utf-8')
        model = self.geometry_model('<mesh filename="open.obj"/>')
        self.assertEqual(model.metadata['mesh_proxy_geometry_count'], 1)
        self.assertEqual(len(model.metadata['unsupported_mesh_references']), 1)
        with self.assertRaises(ValueError):
            self.geometry_model('<mesh filename="open.obj"/>', policy='strict')


class ActualEtriAssetTests(unittest.TestCase):
    def test_vendored_model_full_50_dof_fk_and_geometry_provenance(self):
        import xml.etree.ElementTree as ET
        path = Path(__file__).resolve().parents[1] / 'config' / 'etri' / 'etri_dualarm_robot.urdf'
        if not path.is_file():
            self.skipTest('etri_dualarm_robot.urdf is not in this repository: get it from ETRI-Dual-Hand-Arm-Robot (urdf/etri_dualarm_robot.urdf) and put it in gate/config/etri/ (see SwitchGate/README.md)')
        joints = [joint for joint in ET.parse(path).getroot().findall('joint') if joint.get('type') != 'fixed']
        names = [joint.get('name') for joint in joints]
        values = {name: 0.0 for name in names}
        for side, angles in [('left', [1.5698, -1.5708, 1.5708, -1.5676, -0.0074, 0.0006, -0.0007]),
                             ('right', [0.68, 0.7034, -0.727, 1.1941, -2.6621, -1.4274, 1.5844])]:
            for index, angle in enumerate(angles, 1):
                values[side+'_joint_'+str(index)] = angle
            values[side+'_hand_joint_12'] = 0.263
        values.update(ewellix_lift_top_joint=0.2994, ewellix_lift_top2_joint=0.15,
                      pan_joint=0.0, tilt_joint=1.0558)
        model = UrdfRobotModel(path, names, 'right_tool_frame')
        q = [values[name] for name in names]
        self.assertEqual(model.dof, 50)
        self.assertEqual(model.metadata['link_count'], 82)
        self.assertEqual(model.metadata['joint_count'], 81)
        self.assertEqual(model.metadata['exact_primitive_geometry_count'], 44)
        self.assertEqual(model.metadata['collision_geometry_count'], 70)
        self.assertEqual(model.metadata['mesh_proxy_geometry_count'] +
                         model.metadata['exact_obj_mesh_geometry_count'], 26)
        self.assertEqual(len(model.transforms(q)), 82)
        self.assertTrue(model.collision_valid(q, []))
        endpoint = model.forward_kinematics(q)['end_effector_position_m']
        reference = [0.5087562725947324, -0.4214542891689704, 1.0205804820409619]
        for actual, expected in zip(endpoint, reference):
            self.assertAlmostEqual(actual, expected, places=11)
        jacobian = model.jacobian(q)
        self.assertEqual((len(jacobian), len(jacobian[0])), (3, 50))
        for name, column in zip(names, zip(*jacobian)):
            if name.startswith('left_') or '_hand_' in name or name in ('pan_joint', 'tilt_joint'):
                self.assertEqual(list(column), [0.0, 0.0, 0.0])


if __name__ == '__main__':
    unittest.main()
