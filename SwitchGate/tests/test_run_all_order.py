"""runner/run_all.sh --dry-run 의 세트 순서가 원래 run_all.sh + run_all_v2.sh 와 같은지 (실험은 돌리지 않음)"""
import os
import subprocess
import unittest

SG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN_ALL = os.path.join(SG, 'runner', 'run_all.sh')


def dry(*args):
    out = subprocess.run(['bash', RUN_ALL, 'T1_T31.yaml', *args, '--dry-run'], capture_output=True, text=True, check=True).stdout
    return [line.split('--set ')[1].split()[0] for line in out.splitlines() if line.startswith('python3 ')]


class RunAllOrder(unittest.TestCase):
    def test_order_equal_original_scripts(self):
        want = [x for x in open(os.path.join(SG, 'tests', 'fixtures', 'run_order.txt'), encoding='utf-8').read().split()
                if not x.startswith('#') and x.startswith('T')]
        self.assertEqual(len(want), 30)
        self.assertEqual(dry('--from', 'T2'), want)

    def test_from_to(self):
        self.assertEqual(dry('--from', 'T13', '--to', 'T15'), ['T13', 'T14', 'T15'])

    def test_unknown_from_fails(self):
        r = subprocess.run(['bash', RUN_ALL, 'T1_T31.yaml', '--from', 'T99', '--dry-run'], capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)


if __name__ == '__main__':
    unittest.main()
