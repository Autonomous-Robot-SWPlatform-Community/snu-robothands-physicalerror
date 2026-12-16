"""Conservative bounds over real OBJ vertices, independent of watertightness."""

import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from resource_admission_gate.urdf_model import UrdfRobotModel, _cached_obj_vertex_bounds


class MeshBoundsTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.vertices = [[2.0, 3.0, -1.0], [6.0, 7.0, 2.0], [2.0, 7.0, 2.0]]
        self.mesh = self.directory / "open.obj"
        self.mesh.write_text("v 2 3 -1\nv 6 7 2\nv 2 7 2\nf 1 2 3\n", encoding="utf-8")
        self.urdf = self.directory / "robot.urdf"
        self.write_urdf()

    def write_urdf(self, scale="-2 3 .5", reference="open.obj"):
        self.urdf.write_text('''<robot name="bounds_fixture">
<link name="base"/><link name="tool"><collision>
<origin xyz="1 2 3" rpy="0 0 1.5707963267948966"/>
<geometry><mesh filename="''' + reference + '''" scale="''' + scale + '''"/></geometry>
</collision></link>
<joint name="joint" type="revolute"><parent link="base"/><child link="tool"/>
<origin xyz="3 0 0"/><axis xyz="0 0 1"/><limit lower="-3.14" upper="3.14" velocity="1"/></joint>
</robot>''', encoding="utf-8")

    def model(self, policy="bounds"):
        return UrdfRobotModel(self.urdf, ["joint"], "tool", base_link="base",
                              collision_mesh_policy=policy)

    @staticmethod
    def world_vertex(vertex, q):
        # Independently compose mesh scale, collision yaw+translation, joint yaw,
        # and joint origin. This catches accidental origin/center frame mixing.
        scaled = [-2 * vertex[0], 3 * vertex[1], .5 * vertex[2]]
        collision = [1 - scaled[1], 2 + scaled[0], 3 + scaled[2]]
        return [3 + math.cos(q)*collision[0] - math.sin(q)*collision[1],
                math.sin(q)*collision[0] + math.cos(q)*collision[1], collision[2]]

    def test_off_center_rotated_negative_scaled_bounds_cover_all_declared_vertices(self):
        model = self.model()
        report = model.collision_report
        self.assertEqual(1, report["mesh_enclosing_bounds_count"])
        self.assertEqual(0, report["mesh_proxy_geometry_count"])
        self.assertEqual(0, report["missing_collision_geometry_count"])
        self.assertTrue(report["collision_geometry_complete"])
        self.assertTrue(report["collision_model_is_approximate"])
        self.assertEqual([-12.0, 9.0, -.5], report["mesh_enclosing_bounds"][0]["lower"])
        self.assertEqual([-4.0, 21.0, 1.0], report["mesh_enclosing_bounds"][0]["upper"])
        for q in (0.0, .4, -1.2):
            for vertex in self.vertices:
                self.assertFalse(model.collision_valid([q], [{
                    "center_m": self.world_vertex(vertex, q), "radius_m": 1e-8}]))
        self.assertTrue(model.collision_valid([0.0], [{"center_m": [100, 100, 100], "radius_m": .1}]))

    def test_bounds_never_assumes_a_mesh_hole_or_open_surface_is_free(self):
        model = self.model()
        center = [sum(values) / len(values) for values in zip(*self.vertices)]
        # Convex combination of all declared vertices remains within enclosure,
        # regardless of face winding, missing closure, or polygon topology.
        self.assertFalse(model.collision_valid([.3], [{
            "center_m": self.world_vertex(center, .3), "radius_m": .001}]))
        with self.assertRaisesRegex(ValueError, "strict.*unsupported_mesh"):
            self.model("strict")

    def test_missing_mesh_is_rejected_in_bounds_and_proxy_remains_explicit(self):
        self.write_urdf(reference="missing.obj")
        with self.assertRaisesRegex(ValueError, "bounds.*missing_mesh"):
            self.model()
        proxy = self.model("proxy")
        self.assertEqual(1, proxy.collision_report["mesh_proxy_geometry_count"])
        self.assertEqual(0, proxy.collision_report["mesh_enclosing_bounds_count"])

    def test_vertex_stream_does_not_parse_or_triangulate_faces(self):
        self.mesh.write_text("v 2 3 -1\nv 6 7 2\nv 2 7 2\nf deliberately invalid huge face tokens\n", encoding="utf-8")
        model = self.model()
        self.assertEqual(3, model.collision_report["mesh_enclosing_bounds"][0]["vertex_count"])
        self.assertEqual(0, model.collision_report["exact_obj_mesh_geometry_count"])

    def test_cross_model_cache_uses_metadata_and_scale_and_returns_independent_reports(self):
        _cached_obj_vertex_bounds.cache_clear()
        first = self.model()
        before = _cached_obj_vertex_bounds.cache_info()
        with patch.object(Path, "open", side_effect=AssertionError("cache hit should not read OBJ")):
            second = self.model()
        after = _cached_obj_vertex_bounds.cache_info()
        self.assertGreater(after.hits, before.hits)
        first.collision_report["mesh_enclosing_bounds"][0]["lower"][0] = 999
        self.assertEqual(-12.0, second.collision_report["mesh_enclosing_bounds"][0]["lower"][0])
        self.write_urdf(scale="1 1 1")
        changed_scale = self.model()
        self.assertEqual([2.0, 3.0, -1.0], changed_scale.collision_report["mesh_enclosing_bounds"][0]["lower"])
        self.mesh.write_text(self.mesh.read_text(encoding="utf-8") + "v -20 0 0\n", encoding="utf-8")
        changed_file = self.model()
        self.assertEqual(-20.0, changed_file.collision_report["mesh_enclosing_bounds"][0]["lower"][0])

    def test_nonfinite_vertices_and_empty_geometry_are_rejected(self):
        self.mesh.write_text("v nan 0 0\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "bounds.*unsupported_mesh"):
            self.model()
        self.mesh.write_text("# no declared vertices\nf 1 2 3\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "bounds.*unsupported_mesh"):
            self.model()


if __name__ == "__main__":
    unittest.main()
