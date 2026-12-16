"""sets/*.yaml 이 원래 실험 폴더 d2ws.py 의 SETS·collect.py 의 SETS_DESC 와 같은지 (값과 순서)"""
import json
import os
import sys
import unittest

SG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(SG, 'runner'))
import sets as setfile  # noqa: E402

ORIG = json.load(open(os.path.join(SG, 'tests', 'fixtures', 'original_sets.json'), encoding='utf-8'))


class SetsMatchOriginal(unittest.TestCase):
    def test_jobs_equal_original_sets_in_order(self):
        for name, o in ORIG.items():
            with self.subTest(name=name):
                got = setfile.jobs(f'{name}.yaml')
                self.assertEqual(list(got.items()), list(o['SETS'].items()))

    def test_desc_equal_original_sets_desc(self):
        for name, o in ORIG.items():
            with self.subTest(name=name):
                self.assertEqual(setfile.desc(f'{name}.yaml'), o['SETS_DESC'])

    def test_names(self):
        for name in ORIG:
            self.assertEqual(setfile.name(f'{name}.yaml'), name)


if __name__ == '__main__':
    unittest.main()
