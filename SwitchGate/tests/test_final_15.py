"""sets/final_15.yaml (최종 그림용 15세트 선택) 이 세트 파일과 맞는지"""
import os
import sys
import unittest

import yaml

SG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(SG, 'runner'))
import sets as setfile  # noqa: E402

SEL = yaml.safe_load(open(os.path.join(SG, 'sets', 'final_15.yaml'), encoding='utf-8'))


class Final15(unittest.TestCase):
    def test_fifteen_sets_exist_in_set_files(self):
        names = []
        for src in SEL['sources']:
            have = setfile.jobs(src['sets_file'])
            for s in src['sets']:
                self.assertIn(s, have)
                names.append(s)
        self.assertEqual(len(names), 15)
        self.assertEqual(len(set(names)), 15)

    def test_every_set_has_kind(self):
        for src in SEL['sources']:
            for s in src['sets']:
                self.assertIn(s, SEL['kind'])


if __name__ == '__main__':
    unittest.main()
