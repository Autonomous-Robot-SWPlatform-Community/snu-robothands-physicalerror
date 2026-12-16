"""runner/gen_sets.py 가 원래 gen.py·gen2.py 결과(sets_v1.tsv, sets_v2.tsv)와 같고, sets/T1_T31.yaml 과 맞는지"""
import os
import subprocess
import sys
import unittest

import yaml

SG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GEN = os.path.join(SG, 'runner', 'gen_sets.py')
FIX = os.path.join(SG, 'tests', 'fixtures')
sys.path.insert(0, os.path.join(SG, 'runner'))
import sets as setfile  # noqa: E402


def gen(*args):
    return subprocess.run([sys.executable, GEN, *args], capture_output=True, text=True, check=True).stdout


class GenSets(unittest.TestCase):
    def test_tsv_equal_original(self):
        for v in ('v1', 'v2'):
            with self.subTest(v=v):
                self.assertEqual(gen(v, '--tsv'), open(os.path.join(FIX, f'sets_{v}.tsv'), encoding='utf-8').read())

    def test_yaml_builds_T1_T31(self):
        v1 = yaml.safe_load(gen('v1'))['sets']
        v2 = yaml.safe_load(gen('v2'))['sets']
        have = setfile.jobs('T1_T31.yaml')
        want = {'T1': have['T1']}
        want.update({k: v1[k]['jobs'] for k in ['T2', 'T3', 'T4', 'T5', 'T6']})
        want.update({k: v['jobs'] for k, v in v2.items()})
        self.assertEqual(list(have.items()), list(want.items()))


if __name__ == '__main__':
    unittest.main()
