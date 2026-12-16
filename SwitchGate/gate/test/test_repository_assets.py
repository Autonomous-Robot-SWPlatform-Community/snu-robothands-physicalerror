import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from resource_admission_gate.repository_assets import audit_repository, discover_repository_root


REFERENCE = '''<robot name="current"><link name="base"/><link name="tip">
<visual><geometry><mesh filename="meshes/current.obj"/></geometry></visual></link>
<joint name="j" type="revolute"><parent link="base"/><child link="tip"/>
<axis xyz="0 0 1"/><limit lower="-1" upper="1" velocity="1"/></joint></robot>'''


class RepositoryAuditTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.outer = self.directory / 'extracted'
        self.repository = self.outer / 'inner'
        self.repository.mkdir(parents=True)
        (self.repository / 'teleop').mkdir()
        (self.repository / 'ckpt').mkdir()
        (self.repository / 'README.md').write_text('Fixture repository', encoding='utf-8')
        (self.repository / 'ckpt' / 'README.md').write_text('ACT checkpoint documentation only', encoding='utf-8')
        self.reference = self.directory / 'reference.urdf'
        self.reference.write_text(REFERENCE, encoding='utf-8')
        self.write('launch.sh', 'SCENE_USD="$SCRIPT_DIR/teleop/assets/isaacsim/usd/scene.usd"\n')
        self.write('teleop/assets/isaacsim/usd/scene.usd', b'PXR-USDC\0\x08fixture')

    def write(self, name, contents):
        path = self.repository / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(contents, bytes):
            path.write_bytes(contents)
        else:
            path.write_text(contents, encoding='utf-8')
        return path

    def test_nested_root_discovery_and_portable_path_namespaces(self):
        self.assertEqual(discover_repository_root(self.outer), self.repository.resolve())
        self.assertEqual(discover_repository_root(self.repository), self.repository.resolve())
        result = audit_repository(self.outer, self.reference)
        self.assertFalse(Path(result['repository_workspace_relative_path']).is_absolute())
        for source in result['source_files']:
            self.assertFalse(Path(source['workspace_relative_path']).is_absolute())
            self.assertFalse(Path(source['repository_relative_path']).is_absolute())
        self.assertEqual(result['remote_reference_status'], 'local_extracted_repository_inspected')
        self.assertFalse(result['remote_commit_verified'])
        json.dumps(result, allow_nan=False)

    def test_actual_file_hashes_and_usdc_headers_do_not_claim_geometry_export(self):
        result = audit_repository(self.repository, self.reference)
        readme = next(item for item in result['source_files'] if item['repository_relative_path'] == 'README.md')
        self.assertEqual(readme['sha256'], hashlib.sha256(b'Fixture repository').hexdigest())
        usd = result['usd_assets'][0]
        self.assertEqual(usd['format'], 'binary_usdc')
        self.assertFalse(usd['embedded_kinematics_or_meshes_extracted'])
        self.assertEqual(result['selected_scene_repository_relative_path'],
                         'teleop/assets/isaacsim/usd/scene.usd')
        self.assertTrue(result['selected_scene_exists'])
        self.assertFalse(result['reference_urdf_identity_with_selected_usd_verified'])

    def test_basename_candidates_are_not_identity_without_original_mesh_hash(self):
        self.write('old_assets/current.obj', 'v 1 2 3\n')
        result = audit_repository(self.repository, self.reference)
        self.assertEqual(result['mesh_reference_count'], 1)
        self.assertEqual(result['mesh_basename_match_count'], 1)
        self.assertEqual(result['mesh_sha256_match_count'], 0)
        self.assertFalse(result['all_reference_meshes_resolved_by_hash'])
        self.assertEqual(result['mesh_mapping'][0]['identity_status'],
                         'basename_candidate_only_reference_file_absent')
        (self.directory / 'meshes').mkdir()
        (self.directory / 'meshes' / 'current.obj').write_text('v 1 2 3\n', encoding='utf-8')
        verified = audit_repository(self.repository, self.reference)
        self.assertEqual(verified['mesh_sha256_match_count'], 1)
        self.assertTrue(verified['all_reference_meshes_resolved_by_hash'])

    def test_reference_urdf_identity_is_verified_only_by_hash(self):
        self.write('teleop/prototype.urdf', REFERENCE.replace('name="current"', 'name="prototype"'))
        result = audit_repository(self.repository, self.reference)
        self.assertEqual(result['reference_urdf_identical_repository_paths'], [])
        self.write('teleop/exported_current.urdf', REFERENCE)
        verified = audit_repository(self.repository, self.reference)
        self.assertEqual(verified['reference_urdf_identical_repository_paths'], ['teleop/exported_current.urdf'])

    def test_source_code_and_checkpoint_data_are_never_executed_or_deserialized(self):
        self.write('act-plus-plus/evaluation.py', 'raise RuntimeError("must never execute source")\n')
        self.write('ckpt/task/config.pkl', b'not a pickle')
        self.write('ckpt/task/policy_best.ckpt', b'not a checkpoint')
        from resource_admission_gate import repository_assets
        original_hash = repository_assets._sha256

        def no_checkpoint_hash(path):
            self.assertNotIn(path.suffix.lower(), ('.pkl', '.ckpt'))
            return original_hash(path)

        with patch.object(repository_assets, '_sha256', side_effect=no_checkpoint_hash):
            result = audit_repository(self.repository, self.reference)
        self.assertEqual(result['checkpoint_task_count'], 1)
        self.assertEqual(result['checkpoint_weight_file_count'], 1)
        self.assertFalse(result['checkpoint_weight_files'][0]['content_read_or_deserialized'])
        self.assertFalse(result['source_execution_performed'])
        self.assertFalse(result['checkpoint_deserialization_performed'])

    def test_limit_provenance_and_restricted_ik_arithmetic_are_source_facts(self):
        self.write('teleop/etri_arm_retargeting/etri/arms/gen3/7dof/config/joint_limits.yaml',
                   'joint_names:\n  - $(arg prefix)joint_1\nmaximum_velocities:\n  - .8727\n'
                   'maximum_accelerations:\n  - 1.0\n')
        self.write('teleop/etri_arm_retargeting/kinova_arm_ik_solver/kinova_gen3_dual_arm_ik.py',
                   'raise RuntimeError("not executed")\njoint_min=np.array([-2*np.pi, -2.41])\n'
                   'joint_max=np.array([2*np.pi, 2.41])\n')
        self.write('teleop/ros2_pkgs/etri_kinova_pos_sender/etri_kinova_pos_sender/right_arm_pos_sender.py',
                   'self.max_velocity = 50.0  # deg/s\n')
        result = audit_repository(self.repository, self.reference)
        limits = result['source_joint_limit_configurations'][0]
        self.assertEqual(limits['settings']['maximum_velocities'], [0.8727])
        self.assertIn('not_hardware_verified', limits['scope'])
        self.assertAlmostEqual(result['source_ik_clip_bounds_rad']['settings']['joint_min'][0],
                               -6.283185307179586)
        clamp = result['source_arm_pd_velocity_clamps'][0]
        self.assertAlmostEqual(clamp['max_velocity_rad_s'], 0.8726646259971648)


class SuppliedRepositoryAuditTests(unittest.TestCase):
    def test_extracted_repository_reports_actual_missing_assets_and_model_mismatch(self):
        workspace = Path(__file__).resolve().parents[3]
        source = workspace / 'etri-robot-hands-main'
        if not source.is_dir():
            self.skipTest('optional user-supplied extracted repository is not present')
        reference = Path(__file__).resolve().parents[1] / 'config' / 'etri' / 'etri_dualarm_robot.urdf'
        if not reference.is_file():
            self.skipTest('etri_dualarm_robot.urdf is not in this repository: get it from ETRI-Dual-Hand-Arm-Robot (urdf/etri_dualarm_robot.urdf) and put it in gate/config/etri/ (see SwitchGate/README.md)')
        result = audit_repository(source, reference)
        self.assertEqual(result['reference_urdf']['movable_joint_count'], 50)
        self.assertEqual(result['reference_urdf_identical_repository_paths'], [])
        self.assertEqual(result['mesh_reference_count'], 94)
        self.assertEqual(result['mesh_basename_match_count'], 0)
        self.assertEqual(result['checkpoint_task_count'], 0)
        self.assertEqual(result['checkpoint_weight_file_count'], 0)
        self.assertEqual(result['selected_scene_repository_relative_path'],
                         'teleop/assets/isaacsim/usd/etri_dualarm_ros2_ctr.usd')
        self.assertTrue(result['selected_scene_exists'])
        self.assertTrue(any(item.get('movable_joint_count') == 49
                            for item in result['repository_urdf_inventory']))
        self.assertEqual(len(result['source_arm_pd_velocity_clamps']), 2)
        self.assertEqual(result['source_joint_limit_configurations'][0]['settings']['maximum_velocities'],
                         [0.8727] * 7)


if __name__ == '__main__':
    unittest.main()
