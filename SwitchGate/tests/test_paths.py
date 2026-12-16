"""common/paths.py (경로 설정 읽기) 테스트"""
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

SG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(SG, 'common'))
import paths  # noqa: E402


class PathConfig(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cfg = os.path.join(self.tmp.name, 'paths.yaml')
        with open(self.cfg, 'w', encoding='utf-8') as f:
            f.write('# 주석 줄\n'
                    'results_dir: /data/experiments   # 줄 끝 주석\n'
                    'log_dir: "~/sg_logs"\n'
                    'scene_dir: $SG_TEST_BASE/scene\n'
                    '\n')
        self.env = mock.patch.dict(os.environ, {'SWITCHGATE_PATHS': self.cfg, 'SG_TEST_BASE': '/base'})
        self.env.start()
        for k in [k for k in os.environ if k.startswith('SG_') and k != 'SG_TEST_BASE']:
            del os.environ[k]

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def test_reads_value_and_strips_comment(self):
        self.assertEqual(paths.get('results_dir'), '/data/experiments')

    def test_expands_tilde_and_env_vars(self):
        self.assertEqual(paths.get('log_dir'), os.path.join(os.path.expanduser('~'), 'sg_logs'))
        self.assertEqual(paths.get('scene_dir'), '/base/scene')

    def test_env_var_overrides_file(self):
        os.environ['SG_RESULTS_DIR'] = '/override'
        self.assertEqual(paths.get('results_dir'), '/override')

    def test_default_used_when_missing(self):
        self.assertEqual(paths.get('se_v_params', default='/d.json'), '/d.json')

    def test_missing_key_raises_with_hint(self):
        with self.assertRaises(KeyError) as e:
            paths.get('scene_usd')
        self.assertIn('SG_SCENE_USD', e.exception.args[0])

    def test_missing_file_is_empty(self):
        self.assertEqual(paths.load(os.path.join(self.tmp.name, 'none.yaml')), {})

    def test_bad_line_raises(self):
        bad = os.path.join(self.tmp.name, 'bad.yaml')
        with open(bad, 'w', encoding='utf-8') as f:
            f.write('no colon here\n')
        with self.assertRaises(ValueError):
            paths.load(bad)

    def test_cli(self):
        cli = os.path.join(SG, 'common', 'paths.py')
        ok = subprocess.run([sys.executable, cli, 'results_dir'], capture_output=True, text=True)
        self.assertEqual((ok.returncode, ok.stdout.strip()), (0, '/data/experiments'))
        bad = subprocess.run([sys.executable, cli, 'scene_usd'], capture_output=True, text=True)
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn('scene_usd', bad.stderr)

    def test_example_has_all_keys_used_in_code(self):
        keys = paths.load(os.path.join(SG, 'config', 'paths.example.yaml'))
        for k in ['isaac_sim_dir', 'gate_ws', 'act_repo', 'act_ckpt_dir', 'act_dataset_dir', 'scene_usd', 'scene_dir',
                  'scene_src_usd', 'open_usd_script', 'results_dir', 'log_dir', 'se_v_params']:
            self.assertIn(k, keys)


if __name__ == '__main__':
    unittest.main()
